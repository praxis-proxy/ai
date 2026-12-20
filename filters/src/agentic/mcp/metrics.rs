// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! MCP protocol metrics emitted by the `mcp` filter.
//!
//! These provide per-tool and per-method observability for MCP traffic
//! routed through Praxis, closing the gap with competing gateways (Kong,
//! Portkey) that ship MCP-specific Prometheus metrics out of the box.
//!
//! # Label cardinality
//!
//! Every label value is drawn from either:
//! - A closed vocabulary (`method` from [`McpMethod`](super::envelope::McpMethod), `transport_status` from HTTP status
//!   classification, `error_code` from JSON-RPC error codes), or
//! - Bounded configuration (`tool` from request payloads with first-come admission capped at [`MAX_TOOL_LABELS`],
//!   `cluster` from proxy config).
//!
//! Tool names are additionally capped at [`MAX_TOOL_LABELS`] distinct
//! values per process lifetime — values arriving after the cap are labeled
//! `"other"`, matching the cardinality-bounding pattern in
//! [`llm_metrics`](crate::llm_metrics).
//!
//! # Metric rationale
//!
//! - `praxis_mcp_requests_total{method, protocol_version}`: request volumes by MCP method — capacity planning, method
//!   mix visibility.
//! - `praxis_mcp_tool_calls_total{tool, cluster, transport_status}`: per-tool call counts with HTTP transport outcome —
//!   error rate alerting, usage ranking. Note: reflects HTTP status, not JSON-RPC application-level success.
//! - `praxis_mcp_tool_call_duration_seconds{tool, cluster}`: time from request processing to response headers per tool
//!   — latency SLOs, slow-tool detection.
//! - `praxis_mcp_filter_rejections_total{method, reason}`: requests rejected by the MCP filter itself —
//!   misconfiguration, attacks.

use std::{
    collections::HashSet,
    sync::{Arc, Mutex, Once, OnceLock},
};

use arc_swap::ArcSwap;
use metrics::{Unit, counter, describe_histogram, histogram};

// -----------------------------------------------------------------------------
// Metric names
// -----------------------------------------------------------------------------

/// MCP requests by method and protocol version, cumulative.
pub const METRIC_MCP_REQUESTS_TOTAL: &str = "praxis_mcp_requests_total";

/// Tool call invocations by tool name, upstream cluster, and HTTP transport outcome.
///
/// The `transport_status` label reflects the HTTP status code returned by
/// the upstream MCP server (`"ok"` for 2xx/3xx, `"error"` for 4xx/5xx).
/// It does **not** indicate JSON-RPC application-level success: a tool
/// that returns a JSON-RPC `{"error": ...}` inside an HTTP 200 is recorded
/// as `transport_status="ok"`. Detecting application-level errors requires
/// response body parsing, which is out of scope for this transport-level
/// metric.
pub const METRIC_MCP_TOOL_CALLS_TOTAL: &str = "praxis_mcp_tool_calls_total";

/// Time from request processing to response headers for tool calls (seconds).
/// The default Praxis recorder exports these observations as a Prometheus summary.
pub const METRIC_MCP_TOOL_CALL_DURATION: &str = "praxis_mcp_tool_call_duration_seconds";

/// Requests rejected by the MCP filter (invalid params, header mismatch, etc.).
pub const METRIC_MCP_FILTER_REJECTIONS_TOTAL: &str = "praxis_mcp_filter_rejections_total";

// -----------------------------------------------------------------------------
// Per-instance filter state for cross-phase metrics
// -----------------------------------------------------------------------------

/// Per-request metrics state stored in `filter_state` during the request
/// phase and retrieved in the response phase.
///
/// Using `filter_state` (keyed by `current_filter_id`) instead of shared
/// `filter_metadata` ensures that two MCP filter instances in the same
/// pipeline do not overwrite each other's timing or tool name.
pub(crate) struct McpMetricsState {
    /// Monotonic start time for duration measurement.
    ///
    /// Uses [`std::time::Instant`] instead of wall-clock time so that
    /// system-clock adjustments never produce negative or inflated
    /// duration values.
    pub start: std::time::Instant,
    /// Tool name extracted from the JSON-RPC `params.name` field.
    pub tool_name: String,
}

// -----------------------------------------------------------------------------
// Tool-name label bounding
// -----------------------------------------------------------------------------

/// Upper bound on distinct `tool` label values admitted per process.
///
/// Tool names are user-supplied strings extracted from JSON-RPC
/// `params.name`. A misconfigured or malicious client could send
/// arbitrary tool names, so this cap keeps the Prometheus registry
/// bounded regardless of what appears in the request payload.
/// The MCP Gateway design targets ~100 tools per tenant; 512 leaves
/// generous headroom.
pub(crate) const MAX_TOOL_LABELS: usize = 512;

/// Maximum length of a tool name label value. Names longer than this are
/// truncated to prevent unbounded label storage.
const MAX_TOOL_NAME_LEN: usize = 64;

/// Label for tool values that arrive once [`MAX_TOOL_LABELS`] distinct
/// values have been admitted.
const OTHER_TOOL_LABEL: &str = "other";

/// Guards the one-time histogram descriptions.
static DESCRIBED: Once = Once::new();

/// Describe histogram units once.
fn ensure_described() {
    DESCRIBED.call_once(|| {
        describe_histogram!(
            METRIC_MCP_TOOL_CALL_DURATION,
            Unit::Seconds,
            "time from request processing to response headers for MCP tool calls"
        );
    });
}

/// Bounded first-come tool-name admission.
///
/// Wraps a lock-free snapshot set with a serialized slow path so that
/// at most `cap` distinct tool names are admitted per instance. Values
/// arriving after the cap are mapped to [`OTHER_TOOL_LABEL`].
///
/// Production uses the single shared [`TOOL_ADMISSION`] instance.
/// Tests create isolated instances with small caps to avoid
/// order-dependent pollution of the process-wide set.
pub(crate) struct ToolAdmission {
    /// Lock-free snapshot of admitted names.
    tools: ArcSwap<HashSet<String>>,
    /// Serializes first-time admissions.
    lock: Mutex<()>,
    /// Maximum distinct names before overflow.
    cap: usize,
}

impl ToolAdmission {
    /// Create a new admission set with the given capacity.
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            tools: ArcSwap::from_pointee(HashSet::new()),
            lock: Mutex::new(()),
            cap,
        }
    }

    /// Admit `tool` against this instance's bound.
    ///
    /// Fast path (already-admitted) is a lock-free snapshot load.
    /// First-time admissions serialize on the internal lock.
    pub(crate) fn admit<'a>(&self, tool: &'a str) -> &'a str {
        // Fast path: lock-free membership check.
        {
            let snapshot = self.tools.load();
            if snapshot.contains(tool) {
                return tool;
            }
        }

        // Slow path: first-time admission.
        let _lock = self.lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let snapshot = self.tools.load_full();
        let current: &HashSet<String> = &snapshot;
        if current.contains(tool) {
            return tool;
        }
        if current.len() >= self.cap {
            return OTHER_TOOL_LABEL;
        }
        let mut updated = current.clone();
        updated.insert(tool.to_owned());
        self.tools.store(Arc::new(updated));
        tool
    }
}

/// Process-wide tool-name admission set for production use.
static TOOL_ADMISSION: OnceLock<ToolAdmission> = OnceLock::new();

/// Get or initialize the shared production admission instance.
fn shared_admission() -> &'static ToolAdmission {
    TOOL_ADMISSION.get_or_init(|| ToolAdmission::new(MAX_TOOL_LABELS))
}

/// Resolve a tool label, applying control-char rejection, length truncation,
/// and cardinality bound using the shared production admission set.
fn tool_label(tool: &str) -> String {
    tool_label_with(tool, shared_admission())
}

/// Resolve a tool label against a caller-supplied [`ToolAdmission`] instance.
///
/// Separated from [`tool_label`] so that tests can pass isolated instances
/// without polluting or depending on the process-wide set.
fn tool_label_with(tool: &str, admission: &ToolAdmission) -> String {
    if tool.is_empty() || tool.chars().any(char::is_control) {
        return "unknown".to_owned();
    }
    // Truncate to MAX_TOOL_NAME_LEN characters, respecting UTF-8 boundaries.
    let truncated = if tool.len() > MAX_TOOL_NAME_LEN {
        let byte_idx = tool
            .char_indices()
            .nth(MAX_TOOL_NAME_LEN)
            .map_or(tool.len(), |(idx, _)| idx);
        // `byte_idx` is from `char_indices()` so it is always a char boundary.
        tool.get(..byte_idx).unwrap_or(tool)
    } else {
        tool
    };
    admission.admit(truncated).to_owned()
}

// -----------------------------------------------------------------------------
// Recording helpers
// -----------------------------------------------------------------------------

/// Recognized MCP methods. Anything else is mapped to `"other"`.
const KNOWN_METHODS: &[&str] = &[
    "completion/complete",
    "initialize",
    "logging/setLevel",
    "notifications/cancelled",
    "notifications/initialized",
    "notifications/progress",
    "notifications/prompts/list_changed",
    "notifications/resources/list_changed",
    "notifications/tools/list_changed",
    "ping",
    "prompts/get",
    "prompts/list",
    "resources/list",
    "resources/read",
    "server/discover",
    "tools/call",
    "tools/list",
];

/// Map an MCP method to a bounded label value.
fn sanitize_method(method: &str) -> &'static str {
    KNOWN_METHODS.iter().find(|&&m| m == method).copied().unwrap_or("other")
}

/// Recognized MCP specification versions. When a new spec is published,
/// add one entry here — no regex or pattern matching needed.
const KNOWN_PROTOCOL_VERSIONS: &[&str] = &["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"];

/// Map a protocol version to a bounded label value.
/// Accepts recognized version strings; everything else becomes `"unknown"`.
fn sanitize_protocol_version(pv: &str) -> &'static str {
    KNOWN_PROTOCOL_VERSIONS
        .iter()
        .find(|&&v| v == pv)
        .copied()
        .unwrap_or("unknown")
}

/// Record one MCP request by method and protocol version.
///
/// Called from `on_request_body` after successful JSON-RPC extraction.
/// `method` is mapped to a closed set via [`sanitize_method`];
/// `protocol_version` is validated via [`sanitize_protocol_version`].
pub fn record_mcp_request(method: &str, protocol_version: &str) {
    let method = sanitize_method(method);
    let protocol_version = sanitize_protocol_version(protocol_version);
    counter!(
        METRIC_MCP_REQUESTS_TOTAL,
        "method" => method,
        "protocol_version" => protocol_version
    )
    .increment(1);
}

/// Record a completed tool call with its transport outcome and upstream duration.
///
/// Called from the response phase. `transport_status` is `"ok"` or
/// `"error"` derived from the HTTP status code (>= 400 → error).
/// This reflects **transport-level** success only; a JSON-RPC
/// application error inside an HTTP 200 is recorded as `"ok"`.
/// `duration_seconds` is wall-clock time from request processing to
/// response headers.
pub fn record_tool_call_completed(tool: &str, cluster: &str, transport_status: &str, duration_seconds: f64) {
    ensure_described();
    let tool = tool_label(tool);
    let cluster = cluster.to_owned();

    counter!(
        METRIC_MCP_TOOL_CALLS_TOTAL,
        "tool" => tool.clone(),
        "cluster" => cluster.clone(),
        "transport_status" => transport_status.to_owned()
    )
    .increment(1);

    histogram!(
        METRIC_MCP_TOOL_CALL_DURATION,
        "tool" => tool,
        "cluster" => cluster
    )
    .record(duration_seconds);
}

/// Recognized rejection reasons. Anything else is mapped to `"other"`.
const KNOWN_REJECTION_REASONS: &[&str] = &[
    "invalid_params",
    "header_mismatch",
    "missing_header",
    "body_too_large",
    "invalid_jsonrpc",
];

/// Record a filter-level rejection (invalid params, header mismatch, etc.).
///
/// Called when the MCP filter returns a `FilterAction::Reject`. Both
/// `method` and `reason` are mapped to closed sets to prevent cardinality
/// explosion.
pub fn record_filter_rejection(method: &str, reason: &str) {
    let method = sanitize_method(method);
    let reason: &'static str = KNOWN_REJECTION_REASONS
        .iter()
        .find(|&&r| r == reason)
        .copied()
        .unwrap_or("other");
    counter!(
        METRIC_MCP_FILTER_REJECTIONS_TOTAL,
        "method" => method,
        "reason" => reason
    )
    .increment(1);
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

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
mod tests {
    use metrics_util::debugging::DebuggingRecorder;

    use super::*;

    #[test]
    fn record_mcp_request_emits_labeled_counter() {
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();

        metrics::with_local_recorder(&recorder, || {
            record_mcp_request("tools/call", "2024-11-05");
            record_mcp_request("tools/call", "2024-11-05");
            record_mcp_request("tools/list", "2025-03-26");
        });

        let snap = snapshotter.snapshot().into_vec();
        let total = |method: &str, pv: &str| -> u64 {
            snap.iter()
                .filter(|(k, ..)| {
                    k.key().name() == METRIC_MCP_REQUESTS_TOTAL
                        && k.key().labels().any(|l| l.key() == "method" && l.value() == method)
                        && k.key()
                            .labels()
                            .any(|l| l.key() == "protocol_version" && l.value() == pv)
                })
                .filter_map(|(_, _, _, v)| match v {
                    metrics_util::debugging::DebugValue::Counter(c) => Some(*c),
                    _ => None,
                })
                .sum()
        };

        assert_eq!(total("tools/call", "2024-11-05"), 2);
        assert_eq!(total("tools/list", "2025-03-26"), 1);
    }

    #[test]
    fn record_tool_call_completed_emits_counter_and_histogram() {
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();

        metrics::with_local_recorder(&recorder, || {
            record_tool_call_completed("weather_lookup", "mcp-weather", "ok", 0.042);
            record_tool_call_completed("weather_lookup", "mcp-weather", "error", 1.5);
        });

        let snap = snapshotter.snapshot().into_vec();

        // Counter check
        let counter_total = |status: &str| -> u64 {
            snap.iter()
                .filter(|(k, ..)| {
                    k.key().name() == METRIC_MCP_TOOL_CALLS_TOTAL
                        && k.key()
                            .labels()
                            .any(|l| l.key() == "tool" && l.value() == "weather_lookup")
                        && k.key()
                            .labels()
                            .any(|l| l.key() == "transport_status" && l.value() == status)
                })
                .filter_map(|(_, _, _, v)| match v {
                    metrics_util::debugging::DebugValue::Counter(c) => Some(*c),
                    _ => None,
                })
                .sum()
        };
        assert_eq!(counter_total("ok"), 1);
        assert_eq!(counter_total("error"), 1);

        // Histogram check — two samples recorded
        let histogram_count: usize = snap
            .iter()
            .filter(|(k, ..)| k.key().name() == METRIC_MCP_TOOL_CALL_DURATION)
            .filter_map(|(_, _, _, v)| match v {
                metrics_util::debugging::DebugValue::Histogram(h) => Some(h.len()),
                _ => None,
            })
            .sum();
        assert_eq!(histogram_count, 2);
    }

    #[test]
    fn record_filter_rejection_emits_labeled_counter() {
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();

        metrics::with_local_recorder(&recorder, || {
            record_filter_rejection("tools/call", "invalid_params");
            record_filter_rejection("tools/call", "header_mismatch");
        });

        let snap = snapshotter.snapshot().into_vec();
        let present = |reason: &str| -> bool {
            snap.iter().any(|(k, ..)| {
                k.key().name() == METRIC_MCP_FILTER_REJECTIONS_TOTAL
                    && k.key().labels().any(|l| l.key() == "reason" && l.value() == reason)
            })
        };
        assert!(present("invalid_params"));
        assert!(present("header_mismatch"));
    }

    #[test]
    fn tool_label_bounds_cardinality() {
        let admission = ToolAdmission::new(4);

        // Empty tool names map to "unknown"
        assert_eq!(tool_label_with("", &admission), "unknown");

        // Normal tool names pass through
        assert_eq!(tool_label_with("weather", &admission), "weather");
        assert_eq!(tool_label_with("calculator", &admission), "calculator");
    }

    #[test]
    fn tool_label_truncates_long_names() {
        let admission = ToolAdmission::new(4);
        let long_name = "a".repeat(100);
        let label = tool_label_with(&long_name, &admission);
        assert!(
            label.len() <= MAX_TOOL_NAME_LEN,
            "label length {} exceeds MAX_TOOL_NAME_LEN {MAX_TOOL_NAME_LEN}",
            label.len()
        );
        assert_eq!(label, "a".repeat(MAX_TOOL_NAME_LEN));
    }

    #[test]
    fn sanitize_method_rejects_unknown() {
        assert_eq!(sanitize_method("tools/call"), "tools/call");
        assert_eq!(sanitize_method("tools/list"), "tools/list");
        assert_eq!(sanitize_method("initialize"), "initialize");
        assert_eq!(
            sanitize_method("notifications/initialized"),
            "notifications/initialized"
        );
        assert_eq!(sanitize_method("logging/setLevel"), "logging/setLevel");
        assert_eq!(sanitize_method("server/discover"), "server/discover");
        assert_eq!(
            sanitize_method("notifications/prompts/list_changed"),
            "notifications/prompts/list_changed"
        );
        assert_eq!(
            sanitize_method("notifications/resources/list_changed"),
            "notifications/resources/list_changed"
        );
        assert_eq!(
            sanitize_method("notifications/tools/list_changed"),
            "notifications/tools/list_changed"
        );
        assert_eq!(sanitize_method("evil_method"), "other");
        assert_eq!(sanitize_method(""), "other");
        // "initialized" (without namespace) is NOT in the known set
        assert_eq!(sanitize_method("initialized"), "other");
    }

    #[test]
    fn sanitize_protocol_version_allowlist() {
        assert_eq!(sanitize_protocol_version("2024-11-05"), "2024-11-05");
        assert_eq!(sanitize_protocol_version("2025-03-26"), "2025-03-26");
        assert_eq!(sanitize_protocol_version("2025-06-18"), "2025-06-18");
        assert_eq!(sanitize_protocol_version("unknown"), "unknown");
        assert_eq!(sanitize_protocol_version("evil"), "unknown");
        assert_eq!(sanitize_protocol_version(""), "unknown");
        assert_eq!(sanitize_protocol_version("99999-99-99"), "unknown");
        assert_eq!(sanitize_protocol_version("2025-11-25"), "2025-11-25");
        assert_eq!(sanitize_protocol_version("2099-01-01"), "unknown");
    }

    #[test]
    fn tool_label_overflow_returns_other() {
        let admission = ToolAdmission::new(4);

        // Fill the admission set to capacity.
        assert_eq!(tool_label_with("tool_a", &admission), "tool_a");
        assert_eq!(tool_label_with("tool_b", &admission), "tool_b");
        assert_eq!(tool_label_with("tool_c", &admission), "tool_c");
        assert_eq!(tool_label_with("tool_d", &admission), "tool_d");

        // Now at capacity. New names must overflow.
        assert_eq!(tool_label_with("tool_e", &admission), OTHER_TOOL_LABEL);
        assert_eq!(tool_label_with("tool_f", &admission), OTHER_TOOL_LABEL);

        // Already-admitted names still pass through.
        assert_eq!(tool_label_with("tool_a", &admission), "tool_a");
    }

    #[test]
    fn tool_label_admits_concurrent_values() {
        use std::sync::Barrier;

        const THREADS: usize = 4;
        const PER_THREAD: usize = 8;

        // Isolated instance with cap of 4 — threads will race to fill it.
        let admission = Arc::new(ToolAdmission::new(4));
        let barrier = Arc::new(Barrier::new(THREADS + 1));
        let mut handles = Vec::new();

        for t in 0..THREADS {
            let barrier = Arc::clone(&barrier);
            let admission = Arc::clone(&admission);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for i in 0..PER_THREAD {
                    let name = format!("concurrent_t{t}_m{i}");
                    let label = tool_label_with(&name, &admission);
                    // Must be either the original name or "other" (if cap hit)
                    assert!(label == name || label == OTHER_TOOL_LABEL, "unexpected label: {label}");
                }
            }));
        }
        barrier.wait();
        for h in handles {
            h.join().unwrap();
        }
    }
}
