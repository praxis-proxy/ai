// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Opt-in per-turn telemetry. Only validated model names and fixed codes
//! become metric labels. Identity fields are restricted to structured events.

mod export;
mod usage;

use std::{
    collections::HashMap,
    sync::Arc,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Result, ensure};
use metrics::{counter, gauge, histogram};
use serde::{Deserialize, Serialize};
use tracing::{Span, field};
use uuid::Uuid;

use self::{export::Sink, usage::Price};
pub use self::{export::UsageExporter, usage::Usage};

/// Saturate timestamps outside the event schema's range.
fn unix_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .try_into()
        .unwrap_or(u64::MAX)
}

/// Operator-defined dimensions for a verified principal.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Attribution {
    /// Configured tenant name.
    pub tenant: Option<String>,
    /// Configured application name.
    pub application: Option<String>,
    /// Configured agent name.
    pub agent: Option<String>,
}

/// One event per received application message, including local rejections.
/// The outcome describes the upstream result or a bounded local error code.
/// The requested quota charge is never evidence of successful settlement.
#[derive(Debug, Serialize)]
pub struct UsageEvent {
    /// Serialization contract version.
    pub schema_version: u8,
    /// Exporter deduplication ID, generated independently of the client’s durable retry key.
    pub event_id: Uuid,
    /// Original retry UUID, present only for durable admissions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub operation_id: Option<Uuid>,
    /// Identifier in the selected ledger's audit trail.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub receipt_id: Option<i64>,
    /// Last confirmed lifecycle phase. Later reconciliation can change the balance.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accounting_state: Option<&'static str>,
    /// Random identifier shared by turns on one connection.
    pub session_id: Uuid,
    /// Turn start time in Unix milliseconds.
    pub started_unix_ms: u64,
    /// Verified principal when identity export is enabled.
    pub subject: Option<String>,
    /// Operator-supplied labels for the verified subject.
    pub attribution: Option<Attribution>,
    /// Allowlisted model, absent for unvalidated input.
    pub model: Option<String>,
    /// Whether the turn passed admission.
    pub admitted: bool,
    /// Provider outcome or bounded rejection or interruption code.
    pub outcome: &'static str,
    /// Elapsed microseconds until the turn ended.
    pub duration_us: u64,
    /// Microseconds to the first nonempty text delta.
    pub first_delta_us: Option<u64>,
    /// Correlated provider counts, excluding fallback charges.
    pub usage: Usage,
    /// Estimated charge in billionths of a US dollar, when calculable.
    pub estimated_cost_usd_nanos: Option<u64>,
    /// True only for PPE quotas. A durable ledger can enforce budgets when this is false.
    pub quota_enabled: bool,
    /// Requested PPE debit including any fallback. Absent for local limits and ledger reservations.
    pub quota_charge_requested: Option<u32>,
}

/// Independent opt-in destinations for sanitized turn telemetry.
#[derive(Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent YAML switches for metrics, spans and subject disclosure"
)]
pub(crate) struct MeterConfig {
    /// Enable metering, disabled by default.
    enabled: bool,
    /// Record metrics when enabled, defaults to true.
    prometheus: bool,
    /// Publish a tracing span for each turn.
    traces: bool,
    /// Private JSON Lines filename. On reload an existing file gets a new UUID-suffixed sibling.
    jsonl: Option<String>,
    /// Maximum waiting events per sink, defaults to 1024.
    queue_capacity: usize,
    /// Include the verified subject in structured exports.
    include_subject: bool,
    /// Operator-provided labels, keyed by verified subject.
    attribution: HashMap<String, Attribution>,
    /// Optional per-token rates by model.
    prices_usd_nanos: HashMap<String, Price>,
}

impl Default for MeterConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            prometheus: true,
            traces: false,
            jsonl: None,
            queue_capacity: 1024,
            include_subject: false,
            attribution: HashMap::new(),
            prices_usd_nanos: HashMap::new(),
        }
    }
}

impl MeterConfig {
    /// A custom sink may be the only destination for an embedded server.
    pub(super) fn validate_outputs(&self, has_exporter: bool) -> Result<()> {
        ensure!(
            !self.enabled || self.prometheus || self.traces || self.jsonl.is_some() || has_exporter,
            "metering requires an output"
        );
        Ok(())
    }

    /// Check output paths, queue bounds and all attribution keys.
    pub(crate) fn validate(&self, subjects: &[String], models: &[String]) -> Result<()> {
        ensure!(
            (1..=16384).contains(&self.queue_capacity),
            "invalid metering queue capacity"
        );
        if let Some(name) = &self.jsonl {
            ensure!(
                name.len() <= 128
                    && !name.starts_with('.')
                    && name.ends_with(".jsonl")
                    && name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')),
                "metering.jsonl requires a simple .jsonl filename in the run directory"
            );
        }
        self.validate_dimensions(subjects, models)
    }

    /// Never use arbitrary identity or model names as metric labels.
    fn validate_dimensions(&self, subjects: &[String], models: &[String]) -> Result<()> {
        for (subject, labels) in &self.attribution {
            ensure!(subjects.contains(subject), "unknown metering subject");
            for label in [&labels.tenant, &labels.application, &labels.agent]
                .into_iter()
                .flatten()
            {
                ensure!(
                    !label.trim().is_empty() && label.len() <= 128 && !label.chars().any(char::is_control),
                    "invalid metering attribution"
                );
            }
        }
        ensure!(
            self.prices_usd_nanos.keys().all(|model| models.contains(model)),
            "unknown metering model"
        );
        Ok(())
    }
}

/// Filter-wide telemetry shared across active sockets.
pub(crate) struct Meter {
    /// Validated destinations and dimensions.
    config: MeterConfig,
    /// Independent queues for file and custom exports.
    sinks: Vec<Sink>,
    /// Fallback PPE charge when quota is active.
    fallback: Option<u32>,
}

impl Meter {
    /// Prepare configured outputs once, before accepting a session.
    pub(crate) fn new(
        config: MeterConfig,
        fallback: Option<u32>,
        exporter: Option<Arc<dyn UsageExporter>>,
    ) -> Result<Self> {
        config.validate_outputs(exporter.is_some())?;
        let mut sinks = Vec::new();
        if config.enabled {
            if let Some(name) = config.jsonl.as_deref() {
                // Telemetry is optional. A read-only output directory must
                // never disable the policy or block an otherwise valid upgrade.
                match Sink::file(&config, name) {
                    Ok(sink) => sinks.push(sink),
                    Err(_) => export::dropped(config.prometheus, "jsonl", "open"),
                }
            }
            if let Some(exporter) = exporter {
                match Sink::new(&config, "custom", move |event| exporter.export(event)) {
                    Ok(sink) => sinks.push(sink),
                    Err(_) => export::dropped(config.prometheus, "custom", "open"),
                }
            }
        }
        Ok(Self {
            config,
            sinks,
            fallback,
        })
    }

    /// Check both the master switch and metrics setting.
    fn prometheus(&self) -> bool {
        self.config.enabled && self.config.prometheus
    }

    /// Start connection timing and update the active-session gauge.
    pub(crate) fn session<'a>(&'a self, subject: &'a str) -> Session<'a> {
        if self.prometheus() {
            gauge!("praxis_ws_active_sessions").increment(1.0);
            counter!("praxis_ws_sessions_total").increment(1);
        }
        Session {
            meter: self,
            id: (!self.sinks.is_empty()).then(Uuid::new_v4),
            subject,
            started: Instant::now(),
        }
    }
}

/// Usage state scoped to an authenticated socket.
pub(crate) struct Session<'a> {
    /// Shared telemetry policy.
    meter: &'a Meter,
    /// Allocate a correlation ID only when exporting events.
    id: Option<Uuid>,
    /// Authenticated identity used for attribution.
    subject: &'a str,
    /// Monotonic connection start.
    started: Instant,
}

impl Session<'_> {
    /// Count application traffic by direction.
    pub(crate) fn message(&self, direction: &'static str, bytes: usize) {
        if self.meter.prometheus() {
            counter!("praxis_ws_messages_total", "direction" => direction).increment(1);
            counter!("praxis_ws_message_bytes_total", "direction" => direction).increment(bytes as u64);
        }
    }

    /// Capture timing and tracing state for one command.
    pub(crate) fn turn<'s>(&'s self, model: Option<&'s str>) -> Turn<'s> {
        let config = &self.meter.config;
        let span = if config.enabled && config.traces {
            tracing::info_span!(
                "praxis.ws.turn",
                gen_ai.request.model = model,
                gen_ai.usage.input_tokens = field::Empty,
                gen_ai.usage.output_tokens = field::Empty,
                ws.total_tokens = field::Empty,
                ws.outcome = field::Empty,
                ws.first_delta_us = field::Empty,
            )
        } else {
            Span::none()
        };
        Turn {
            session: self,
            model,
            start: Instant::now(),
            timestamp: self.id.map(|_| unix_millis()),
            span,
            admitted: false,
            outcome: "cancelled",
            first_delta_us: None,
            usage: Usage::default(),
            charge: None,
            dispatched: false,
            operation_id: None,
            receipt_id: None,
            accounting_state: None,
        }
    }

    /// Record local rejections without unvalidated labels.
    pub(crate) fn reject(&self, code: &'static str) {
        // Unvalidated input must never supply a model label.
        self.turn(None).outcome = code;
    }
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        if self.meter.prometheus() {
            gauge!("praxis_ws_active_sessions").decrement(1.0);
            histogram!("praxis_ws_session_duration_seconds").record(self.started.elapsed().as_secs_f64());
        }
    }
}

/// Emit one result when the operation leaves scope.
pub(crate) struct Turn<'a> {
    /// Parent connection measurements.
    session: &'a Session<'a>,
    /// Validated model identifier if known.
    model: Option<&'a str>,
    /// Start time for monotonic latency measurements.
    start: Instant,
    /// Wall time used only in structured exports.
    timestamp: Option<u64>,
    /// Optional tracing span.
    span: Span,
    /// Whether the turn passed admission.
    pub admitted: bool,
    /// Provider outcome or bounded rejection or interruption code.
    pub outcome: &'static str,
    /// Latency to the first nonempty text fragment.
    first_delta_us: Option<u64>,
    /// Correlated provider counts only.
    usage: Usage,
    /// Requested PPE charge, independent of provider metrics.
    charge: Option<u32>,
    /// Scoped client retry key.
    pub(crate) operation_id: Option<Uuid>,
    /// Correlation key for ledger adjustments.
    pub(crate) receipt_id: Option<i64>,
    /// Last observed phase for durable admissions.
    pub(crate) accounting_state: Option<&'static str>,
    /// Whether an upstream write was attempted.
    pub(crate) dispatched: bool,
}

impl Turn<'_> {
    /// Leave local and PPE events unchanged.
    pub(crate) fn ledger_state(&mut self, state: &'static str) {
        if self.receipt_id.is_some() {
            self.accounting_state = Some(state);
        }
    }

    /// Construct the record only if one or more sinks are configured.
    fn export(&self, elapsed: std::time::Duration, cost: Option<u64>) {
        let meter = self.session.meter;
        let (Some(session_id), Some(started_unix_ms)) = (self.session.id, self.timestamp) else {
            return;
        };
        let event = Arc::new(UsageEvent {
            schema_version: 1,
            event_id: Uuid::new_v4(),
            operation_id: self.operation_id,
            receipt_id: self.receipt_id,
            accounting_state: self.accounting_state,
            session_id,
            started_unix_ms,
            subject: meter.config.include_subject.then(|| self.session.subject.to_owned()),
            attribution: meter.config.attribution.get(self.session.subject).cloned(),
            model: self.model.map(str::to_owned),
            admitted: self.admitted,
            outcome: self.outcome,
            duration_us: elapsed.as_micros().try_into().unwrap_or(u64::MAX),
            first_delta_us: self.first_delta_us,
            usage: self.usage,
            estimated_cost_usd_nanos: cost,
            quota_enabled: meter.fallback.is_some(),
            quota_charge_requested: self.charge,
        });
        for sink in &meter.sinks {
            sink.submit(Arc::clone(&event));
        }
    }

    /// Record the first text latency once.
    pub(crate) fn first_delta(&mut self) {
        if self.first_delta_us.is_none() {
            self.first_delta_us = Some(self.start.elapsed().as_micros().try_into().unwrap_or(u64::MAX));
        }
    }

    /// Capture provider usage in every mode and compute a requested charge only for PPE.
    pub(crate) fn account(&mut self, outcome: &'static str, usage: Usage) {
        self.outcome = outcome;
        self.usage = usage;
        self.dispatched = true;
        // PPE also applies the fallback when the reported total is zero.
        // Preserve the provider's actual zero in the usage record.
        self.charge = self
            .session
            .meter
            .fallback
            .map(|fallback| usage.total_tokens.filter(|&n| n > 0).unwrap_or(fallback));
    }

    /// Expose bounded prometheus dimensions without user IDs.
    fn metrics(&self, elapsed: f64, cost: Option<u64>) {
        let model = self.model.unwrap_or("").to_owned();
        let decision = if self.admitted { "admitted" } else { "denied" };
        counter!("praxis_ws_turns_total", "model" => model.clone(), "decision" => decision,
            "outcome" => self.outcome)
        .increment(1);
        if !self.admitted {
            return;
        }
        histogram!("praxis_ws_turn_duration_seconds", "model" => model.clone()).record(elapsed);
        if let Some(us) = self.first_delta_us {
            histogram!("praxis_ws_time_to_first_delta_seconds", "model" => model.clone())
                .record(std::time::Duration::from_micros(us).as_secs_f64());
        }
        self.usage_metrics(model, cost);
    }

    /// Keep provider usage and requested debits in distinct metric families.
    fn usage_metrics(&self, model: String, cost: Option<u64>) {
        for (kind, count) in [
            ("input", self.usage.input_tokens),
            ("output", self.usage.output_tokens),
            ("cached", self.usage.cached_tokens),
            ("reasoning", self.usage.reasoning_tokens),
            ("total", self.usage.total_tokens),
        ] {
            if let Some(count) = count {
                counter!("praxis_ws_tokens_total", "model" => model.clone(), "kind" => kind).increment(count.into());
            }
        }
        if self.dispatched && self.usage.total_tokens.is_none() {
            counter!("praxis_ws_missing_usage_total", "model" => model.clone()).increment(1);
        }
        if let Some(cost) = cost {
            counter!("praxis_ws_estimated_cost_usd_nanos_total", "model" => model.clone()).increment(cost);
        }
        if let Some(charge) = self.charge {
            let source = if self.usage.total_tokens.is_some_and(|n| n > 0) {
                "provider"
            } else {
                "fallback"
            };
            counter!("praxis_ws_quota_tokens_requested_total", "model" => model, "source" => source)
                .increment(charge.into());
        }
    }
}

// One exit point even on timeout, disconnect, or task cancellation. Never
// wait for a collector or perform file I/O on the proxy's request path.
impl Drop for Turn<'_> {
    fn drop(&mut self) {
        let meter = self.session.meter;
        if !meter.config.enabled {
            return;
        }
        let elapsed = self.start.elapsed();
        let cost = self
            .model
            .and_then(|model| meter.config.prices_usd_nanos.get(model))
            .and_then(|price| price.estimate(self.usage));
        if meter.prometheus() {
            self.metrics(elapsed.as_secs_f64(), cost);
        }
        if !self.span.is_disabled() {
            self.span.record("ws.outcome", self.outcome);
            self.span.record("gen_ai.usage.input_tokens", self.usage.input_tokens);
            self.span.record("gen_ai.usage.output_tokens", self.usage.output_tokens);
            self.span.record("ws.total_tokens", self.usage.total_tokens);
            self.span.record("ws.first_delta_us", self.first_delta_us);
        }
        self.export(elapsed, cost);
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
mod tests {
    use std::{sync::mpsc, time::Duration};

    use anyhow::bail;
    use serde_json::{Value, json};

    use super::*;

    struct TestSink(mpsc::Sender<Value>);

    impl UsageExporter for TestSink {
        fn export(&self, event: &UsageEvent) -> Result<()> {
            self.0.send(serde_json::to_value(event)?)?;
            // A failed delivery must not stop future deliveries or change policy decisions.
            bail!("test backend unavailable")
        }
    }

    #[test]
    fn rejects_invalid_settings_and_untrusted_dimensions() -> Result<()> {
        for raw in [
            json!({"jsonl": "../escape.jsonl"}),
            json!({"jsonl": "/tmp/test.jsonl"}),
            json!({"jsonl": "credentials.env"}),
            json!({"queue_capacity": 0}),
            json!({"queue_capacity": 16385}),
            json!({"attribution": {"stranger": {"agent": "bot"}}}),
            json!({"attribution": {"user": {"tenant": ""}}}),
            json!({"prices_usd_nanos": {"other": {"input": 1000, "output": 2000}}}),
        ] {
            let config: MeterConfig = serde_json::from_value(raw)?;
            assert!(config.validate(&["user".to_owned()], &["model".to_owned()]).is_err());
        }
        assert!(serde_json::from_value::<MeterConfig>(json!({"unknown":true})).is_err());
        let config = MeterConfig {
            enabled: true,
            prometheus: false,
            ..Default::default()
        };
        assert!(Meter::new(config, None, None).is_err());
        Ok(())
    }

    #[test]
    fn reload_uses_a_private_sibling_without_overwriting_history() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("events.jsonl");
        std::fs::write(&path, "history")?;
        let config = MeterConfig::default();
        let _sink = Sink::file(&config, &path.to_string_lossy())?;
        assert_eq!(std::fs::read_to_string(&path)?, "history");
        assert_eq!(directory.path().read_dir()?.count(), 2);
        assert!(
            Sink::file(
                &config,
                &directory.path().join("missing/events.jsonl").to_string_lossy()
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn durable_events_identify_the_audit_record_without_subject_export() -> Result<()> {
        let (tx, rx) = mpsc::channel();
        let config = MeterConfig {
            enabled: true,
            ..Default::default()
        };
        let meter = Meter::new(config, None, Some(Arc::new(TestSink(tx))))?;
        let session = meter.session("private");
        let operation = Uuid::new_v4();
        {
            let mut turn = session.turn(Some("model"));
            turn.admitted = true;
            turn.operation_id = Some(operation);
            turn.receipt_id = Some(42);
            turn.ledger_state("settled");
            turn.account("completed", Usage::default());
        }
        let event = rx.recv_timeout(Duration::from_secs(2))?;
        assert_eq!(event["operation_id"], operation.to_string());
        assert_eq!(event["receipt_id"], 42);
        assert_eq!(event["accounting_state"], "settled");
        assert!(event["subject"].is_null());
        Ok(())
    }

    #[test]
    fn disabled_by_default_even_with_an_exporter() -> Result<()> {
        let (tx, rx) = mpsc::channel();
        let meter = Meter::new(MeterConfig::default(), Some(12), Some(Arc::new(TestSink(tx))))?;
        meter.session("private").reject("invalid_inference_request");
        assert!(meter.sinks.is_empty());
        assert!(rx.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn full_queue_drops_new_events_without_blocking_the_handler() -> Result<()> {
        let (observed, events) = mpsc::channel();
        let (release, worker) = mpsc::channel();
        let timeout = Duration::from_secs(2);
        let config = MeterConfig {
            enabled: true,
            prometheus: false,
            queue_capacity: 1,
            ..Default::default()
        };
        let sink = Sink::new(&config, "test", move |event| {
            observed.send(event.outcome)?;
            if event.outcome == "first" {
                worker.recv_timeout(timeout)?;
            }
            Ok(())
        })?;
        let meter = Meter {
            config,
            sinks: vec![sink],
            fallback: None,
        };
        let session = meter.session("user");
        session.reject("first");
        assert_eq!(events.recv_timeout(timeout)?, "first");
        session.reject("queued");
        session.reject("dropped");
        release.send(())?;
        assert_eq!(events.recv_timeout(timeout)?, "queued");
        session.reject("recovered");
        assert_eq!(events.recv_timeout(timeout)?, "recovered");
        Ok(())
    }

    #[test]
    fn custom_exporter_separates_zero_and_fallback_and_recovers_from_errors() -> Result<()> {
        let (tx, rx) = mpsc::channel();
        let config = MeterConfig {
            enabled: true,
            prometheus: false,
            ..Default::default()
        };
        let meter = Meter::new(config, Some(17), Some(Arc::new(TestSink(tx))))?;
        let session = meter.session("private");
        {
            let mut turn = session.turn(Some("trusted-model"));
            turn.admitted = true;
            turn.account(
                "completed",
                Usage {
                    total_tokens: Some(0),
                    ..Default::default()
                },
            );
        }
        session.reject("invalid_inference_request");
        let first = rx.recv_timeout(Duration::from_secs(2))?;
        let second = rx.recv_timeout(Duration::from_secs(2))?;
        assert!(first["subject"].is_null());
        assert_eq!(first["usage"]["total_tokens"], 0);
        assert_eq!(first["quota_charge_requested"], 17);
        assert!(second["quota_charge_requested"].is_null());
        assert_eq!(first["session_id"], second["session_id"]);
        assert_ne!(first["event_id"], second["event_id"]);
        Ok(())
    }
}
