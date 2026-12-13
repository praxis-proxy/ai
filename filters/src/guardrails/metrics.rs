// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Prometheus metrics for AI guardrail provider callouts.
//!
//! Labels use a closed vocabulary (`provider`, `phase`, `result`) so the
//! series count stays bounded by configuration, never by request content.

use std::{future::Future, sync::Once, time::Instant};

use metrics::{Unit, counter, describe_counter, describe_gauge, describe_histogram, gauge, histogram};
use praxis_filter::FilterError;

use super::providers::GuardPhase;

/// HTTP attempts dispatched to a guardrail provider.
pub(crate) const ATTEMPTS_TOTAL: &str = "praxis_ai_guardrail_callout_attempts_total";

/// Terminal outcomes of a guardrail provider callout.
pub(crate) const RESULTS_TOTAL: &str = "praxis_ai_guardrail_callout_results_total";

/// Wall time of a single guardrail provider callout.
pub(crate) const DURATION_SECONDS: &str = "praxis_ai_guardrail_callout_duration_seconds";

/// Callouts currently awaiting a provider response.
pub(crate) const IN_FLIGHT: &str = "praxis_ai_guardrail_callouts_in_flight";

/// Only `NeMo` is registered today; keep the label closed for future providers.
pub(crate) const PROVIDER_NEMO: &str = "nemo";

/// Guards one-time metric descriptions and zero-initialized attempt counters.
static SEEDED: Once = Once::new();

/// Describe series and seed attempt counters at zero for known phases.
///
/// Must run after the process Prometheus recorder is installed. Filter
/// construction happens earlier during `build_server_state`, so the server
/// calls [`seed_guardrail_callout_metrics`] after admin/metrics setup. The
/// observe helpers also call this as a late-init fallback for tests.
pub(crate) fn ensure_described() {
    SEEDED.call_once(|| {
        describe_counter!(ATTEMPTS_TOTAL, "HTTP attempts dispatched to an AI guardrail provider");
        describe_counter!(RESULTS_TOTAL, "Terminal outcomes of AI guardrail provider callouts");
        describe_histogram!(
            DURATION_SECONDS,
            Unit::Seconds,
            "Wall time of a single AI guardrail provider callout"
        );
        describe_gauge!(
            IN_FLIGHT,
            "AI guardrail provider callouts currently awaiting a response"
        );
        for phase in [GuardPhase::Request, GuardPhase::Response] {
            counter!(ATTEMPTS_TOTAL, "provider" => PROVIDER_NEMO, "phase" => phase.label()).absolute(0);
        }
    });
}

/// Seed guardrail callout metrics once the Prometheus recorder is installed.
pub fn seed_guardrail_callout_metrics() {
    ensure_described();
}

/// Tracks one in-flight callout and releases the gauge on every exit path.
struct InFlightGuard {
    /// Phase label for the gauge.
    phase: &'static str,
}

impl InFlightGuard {
    /// Increment the in-flight gauge for `phase` until this guard drops.
    fn enter(phase: GuardPhase) -> Self {
        let phase = phase.label();
        gauge!(IN_FLIGHT, "provider" => PROVIDER_NEMO, "phase" => phase).increment(1.0);
        Self { phase }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        gauge!(IN_FLIGHT, "provider" => PROVIDER_NEMO, "phase" => self.phase).decrement(1.0);
    }
}

/// Records duration and a `cancellation` result when the callout future is dropped.
struct CompletionGuard {
    /// Phase label for duration / result series.
    phase: &'static str,
    /// Wall-clock start of the attempt.
    started: Instant,
    /// Set when the normal path already recorded duration and any error result.
    finished: bool,
}

impl CompletionGuard {
    /// Suppress the cancellation path; the caller already recorded duration.
    fn mark_finished(&mut self) {
        self.finished = true;
    }
}

impl Drop for CompletionGuard {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        histogram!(DURATION_SECONDS, "provider" => PROVIDER_NEMO, "phase" => self.phase)
            .record(self.started.elapsed().as_secs_f64());
        counter!(
            RESULTS_TOTAL,
            "provider" => PROVIDER_NEMO,
            "phase" => self.phase,
            "result" => "cancellation"
        )
        .increment(1);
    }
}

/// Observe duration, in-flight, and error results around one `NeMo` dispatch.
///
/// Attempt counters are recorded separately via [`record_nemo_attempts`] from
/// Core's `dial_attempts` so outbound rejection before dial counts zero and
/// address fallback counts each dial.
pub(crate) async fn observe_nemo_callout<T, F>(phase: GuardPhase, call: F) -> Result<T, FilterError>
where
    F: Future<Output = Result<T, FilterError>>,
{
    ensure_described();
    let phase_label = phase.label();
    let _in_flight = InFlightGuard::enter(phase);
    let started = Instant::now();
    let mut completion = CompletionGuard {
        phase: phase_label,
        started,
        finished: false,
    };
    let outcome = call.await;
    histogram!(DURATION_SECONDS, "provider" => PROVIDER_NEMO, "phase" => phase_label)
        .record(started.elapsed().as_secs_f64());
    if let Err(error) = &outcome {
        counter!(
            RESULTS_TOTAL,
            "provider" => PROVIDER_NEMO,
            "phase" => phase_label,
            "result" => classify_error(error)
        )
        .increment(1);
    }
    completion.mark_finished();
    outcome
}

/// Record Core dial attempts for a `NeMo` callout.
///
/// `count` comes from [`praxis_filter::ClassifiedCallout::dial_attempts`]. A
/// zero count (outbound rejection before dial) leaves the series unchanged.
pub(crate) fn record_nemo_attempts(phase: GuardPhase, count: u32) {
    if count == 0 {
        return;
    }
    ensure_described();
    counter!(ATTEMPTS_TOTAL, "provider" => PROVIDER_NEMO, "phase" => phase.label()).increment(u64::from(count));
}

/// Record the terminal `NeMo` verdict for a completed HTTP attempt.
pub(crate) fn record_nemo_verdict(phase: GuardPhase, result: CalloutResult) {
    ensure_described();
    counter!(
        RESULTS_TOTAL,
        "provider" => PROVIDER_NEMO,
        "phase" => phase.label(),
        "result" => result.label()
    )
    .increment(1);
}

/// Closed vocabulary of successful callout results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CalloutResult {
    /// Provider returned `passed`.
    Passed,
    /// Provider returned `blocked`.
    Blocked,
    /// Provider returned `modified`.
    Modified,
}

impl CalloutResult {
    /// Closed `result` label for this verdict.
    fn label(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Blocked => "blocked",
            Self::Modified => "modified",
        }
    }
}

/// Map a provider failure onto a closed `result` label.
///
/// Response-validation failures (`unknown status`, parse errors) are checked
/// before deadline/timeout substrings so a provider JSON status of `"timeout"`
/// cannot be counted as a genuine callout timeout. Synthetic transport
/// failures from `run_classified` use distinct `callout … failure` messages;
/// real provider HTTP statuses stay `http_error` regardless of code.
fn classify_error(error: &FilterError) -> &'static str {
    let message = error.to_string().to_ascii_lowercase();
    if message.contains("failed to parse")
        || message.contains("unknown status")
        || message.contains("streaming nemo responses are not supported")
        || message.contains("unsupported provider response mode")
        || message.contains("provider response exceeded size limit")
    {
        "invalid_response"
    } else if message.contains("callout timeout failure") || message.contains("deadline exceeded") {
        "timeout"
    } else if message.contains("callout transport failure") {
        "transport_error"
    } else if message.contains("provider returned http status") {
        "http_error"
    } else if message.contains("cancel") {
        "cancellation"
    } else {
        "transport_error"
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    reason = "tests"
)]
mod tests {
    use metrics::{Counter, SharedString, Unit};
    use metrics_util::{
        CompositeKey,
        debugging::{DebugValue, DebuggingRecorder},
    };

    use super::*;

    type Snapshot = Vec<(CompositeKey, Option<Unit>, Option<SharedString>, DebugValue)>;

    fn take_snapshot(snapshotter: &metrics_util::debugging::Snapshotter) -> Snapshot {
        // DebuggingRecorder snapshots clear cumulative values; take once per test.
        snapshotter.snapshot().into_vec()
    }

    fn counter_value(snapshot: &Snapshot, name: &str, labels: &[(&str, &str)]) -> u64 {
        let matches: Vec<_> = snapshot
            .iter()
            .filter(|(key, ..)| {
                key.key().name() == name
                    && labels.iter().all(|(want_key, want_value)| {
                        key.key()
                            .labels()
                            .any(|label| label.key() == *want_key && label.value() == *want_value)
                    })
            })
            .collect();
        assert_eq!(matches.len(), 1, "expected one series for {name} {labels:?}");
        match &matches[0].3 {
            DebugValue::Counter(value) => *value,
            other => panic!("expected counter, got {other:?}"),
        }
    }

    fn gauge_value(snapshot: &Snapshot, name: &str, labels: &[(&str, &str)]) -> f64 {
        let matches: Vec<_> = snapshot
            .iter()
            .filter(|(key, ..)| {
                key.key().name() == name
                    && labels.iter().all(|(want_key, want_value)| {
                        key.key()
                            .labels()
                            .any(|label| label.key() == *want_key && label.value() == *want_value)
                    })
            })
            .collect();
        assert_eq!(matches.len(), 1, "expected one series for {name} {labels:?}");
        match &matches[0].3 {
            DebugValue::Gauge(value) => value.into_inner(),
            other => panic!("expected gauge, got {other:?}"),
        }
    }

    #[test]
    fn observe_records_attempt_result_duration_and_releases_in_flight() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let ok: Result<(), FilterError> = observe_nemo_callout(GuardPhase::Request, async {
                    record_nemo_attempts(GuardPhase::Request, 1);
                    record_nemo_verdict(GuardPhase::Request, CalloutResult::Passed);
                    Ok(())
                })
                .await;
                ok.unwrap();
            });
        });

        let snapshot = take_snapshot(&snapshotter);
        assert_eq!(
            counter_value(&snapshot, ATTEMPTS_TOTAL, &[("provider", "nemo"), ("phase", "request")]),
            1
        );
        assert_eq!(
            counter_value(
                &snapshot,
                RESULTS_TOTAL,
                &[("provider", "nemo"), ("phase", "request"), ("result", "passed")]
            ),
            1
        );
        assert_eq!(
            gauge_value(&snapshot, IN_FLIGHT, &[("provider", "nemo"), ("phase", "request")]),
            0.0
        );
        assert_eq!(
            snapshot
                .iter()
                .filter(|(key, ..)| key.key().name() == DURATION_SECONDS)
                .count(),
            1,
            "duration histogram recorded"
        );
    }

    #[test]
    fn observe_maps_timeout_errors_and_still_releases_in_flight() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let err: Result<(), FilterError> = observe_nemo_callout(GuardPhase::Response, async {
                    Err("ai_guardrails (nemo): overall evaluation deadline exceeded".into())
                })
                .await;
                assert!(err.is_err());
            });
        });

        let snapshot = take_snapshot(&snapshotter);
        assert_eq!(
            counter_value(
                &snapshot,
                RESULTS_TOTAL,
                &[("provider", "nemo"), ("phase", "response"), ("result", "timeout")]
            ),
            1
        );
        assert_eq!(
            gauge_value(&snapshot, IN_FLIGHT, &[("provider", "nemo"), ("phase", "response")]),
            0.0
        );
    }

    #[test]
    fn observe_maps_synthetic_transport_and_real_http_separately() {
        assert_eq!(
            classify_error(&"ai_guardrails (nemo): callout timeout failure (status 504)".into()),
            "timeout"
        );
        assert_eq!(
            classify_error(&"ai_guardrails (nemo): callout transport failure (status 502)".into()),
            "transport_error"
        );
        assert_eq!(
            classify_error(&"ai_guardrails (nemo): callout transport failure (status 503)".into()),
            "transport_error"
        );
        assert_eq!(
            classify_error(&"ai_guardrails (nemo): provider returned HTTP status code 504".into()),
            "http_error"
        );
        assert_eq!(
            classify_error(&"ai_guardrails (nemo): provider returned HTTP status code 503".into()),
            "http_error"
        );
        assert_eq!(
            classify_error(&"ai_guardrails (nemo): unknown status 'timeout'".into()),
            "invalid_response"
        );
    }

    #[test]
    fn attempt_counters_initialize_at_zero_for_both_phases() {
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        metrics::with_local_recorder(&recorder, || {
            ensure_described();
            // Force the absolute(0) series into the debugging recorder snapshot.
            // Skipping NeMo (unselected / disabled phases, empty targets) never
            // calls record_nemo_attempts, so counters stay at the seed value.
            let _request: Counter = counter!(ATTEMPTS_TOTAL, "provider" => PROVIDER_NEMO, "phase" => "request");
            let _response: Counter = counter!(ATTEMPTS_TOTAL, "provider" => PROVIDER_NEMO, "phase" => "response");
        });
        let snapshot = take_snapshot(&snapshotter);
        assert_eq!(
            counter_value(&snapshot, ATTEMPTS_TOTAL, &[("provider", "nemo"), ("phase", "request")]),
            0
        );
        assert_eq!(
            counter_value(
                &snapshot,
                ATTEMPTS_TOTAL,
                &[("provider", "nemo"), ("phase", "response")]
            ),
            0
        );
    }

    #[test]
    fn record_nemo_attempts_zero_leaves_seed_unchanged() {
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        metrics::with_local_recorder(&recorder, || {
            ensure_described();
            let _request: Counter = counter!(ATTEMPTS_TOTAL, "provider" => PROVIDER_NEMO, "phase" => "request");
            record_nemo_attempts(GuardPhase::Request, 0);
            record_nemo_attempts(GuardPhase::Request, 2);
        });
        let snapshot = take_snapshot(&snapshotter);
        assert_eq!(
            counter_value(&snapshot, ATTEMPTS_TOTAL, &[("provider", "nemo"), ("phase", "request")]),
            2,
            "zero dials must not bump; address fallback records each dial"
        );
    }

    #[test]
    fn classify_error_uses_closed_vocabulary() {
        assert_eq!(
            classify_error(&"ai_guardrails (nemo): failed to parse response: eof".into()),
            "invalid_response"
        );
        assert_eq!(
            classify_error(&"filtered_subrequest: connection reset".into()),
            "transport_error"
        );
    }
}
