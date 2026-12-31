// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Structured audit logging for MCP tool calls.
//!
//! Each MCP request emits one or two structured log events at `INFO` level
//! with a `log_type = "mcp_audit"` structured field. The dedicated tracing
//! target `praxis_ai::mcp_audit` lets log collectors (`OpenShift` Logging /
//! Vector, Loki, Fluentd) route and store audit events independently of
//! general proxy diagnostic logs.
//!
//! # Two-phase audit model
//!
//! Because filter-level rejections happen before routing, and tool-call
//! outcomes arrive in the response phase, audit recording is split:
//!
//! 1. **Request phase** — [`emit_rejected`] fires immediately for filter-level rejections (`outcome: "rejected"`).
//!    [`emit_non_tool`] fires for non-tool methods (`tools/list`, `initialize`, `ping`) that have no response-phase
//!    follow-up. For `tools/call` requests that pass validation, an [`AuditState`] is stored via `filter_state` for the
//!    response phase.
//!
//! 2. **Response phase** — [`emit_completed`] fires after the upstream responds to a `tools/call`, recording outcome,
//!    HTTP status, latency, and cluster identity in a single complete record.
//!
//! 3. **Request completion** — a `tools/call` whose upstream response never reached this filter (connection failure, or
//!    a later filter that denied the response) is settled with `mcp_gateway_status`, the status the client received, in
//!    place of `mcp_upstream_status` and `mcp_duration_ms`.
//!
//! Only the classifier filter emits these events. The static catalog broker (`servers:` configuration) has its own
//! dispatch and response path, and emits neither audit events nor tool-call metrics.
//!
//! # Session correlation
//!
//! An MCP session ID is issued by the server, and holding one is enough to join the session, so it is never logged.
//! `mcp_session_fingerprint` is a keyed hash that correlates records from one filter instance. The key is random, so
//! fingerprints change on restart or config reload and differ between replicas.
//!
//! # Cross-phase state
//!
//! Uses [`AuditState`] stored via `ctx.insert_filter_state()` /
//! `ctx.get_filter_state::<AuditState>()` — the same typed per-filter-
//! instance mechanism used by the metrics module's `McpMetricsState`.
//! This avoids key collisions between audit and metrics metadata.
//!
//! # JSON output — rejected call (request phase)
//!
//! ```json
//! {
//!   "timestamp": "2026-11-12T14:32:07.001Z",
//!   "level": "INFO",
//!   "target": "praxis_ai::mcp_audit",
//!   "fields": {
//!     "message":             "mcp.call.rejected",
//!     "log_type":            "mcp_audit",
//!     "mcp_method":          "tools/call",
//!     "mcp_name":            "query_database",
//!     "mcp_session_fingerprint":"9f86d081884c7d659a2feaa0c55ad015",
//!     "mcp_protocol_version":"2026-11-05",
//!     "mcp_outcome":         "rejected",
//!     "mcp_rejection_reason":"invalid_params",
//!     "tenant":              "acme-corp"
//!   }
//! }
//! ```
//!
//! # JSON output — completed tool call (response phase)
//!
//! ```json
//! {
//!   "timestamp": "2026-11-12T14:32:07.044Z",
//!   "level": "INFO",
//!   "target": "praxis_ai::mcp_audit",
//!   "fields": {
//!     "message":             "mcp.call.completed",
//!     "log_type":            "mcp_audit",
//!     "mcp_method":          "tools/call",
//!     "mcp_name":            "query_database",
//!     "mcp_session_fingerprint":"9f86d081884c7d659a2feaa0c55ad015",
//!     "mcp_protocol_version":"2026-11-05",
//!     "mcp_outcome":         "ok",
//!     "mcp_upstream_status": 200,
//!     "mcp_duration_ms":     42,
//!     "mcp_cluster":         "analytics-mcp",
//!     "tenant":              "acme-corp"
//!   }
//! }
//! ```

use praxis_ai_apis::hash::{HmacSha256, SHA256_LEN, hex, private_random_bytes};
use praxis_filter::FilterError;
use tracing::info;
use zeroize::Zeroizing;

use super::envelope::McpEnvelope;

// -----------------------------------------------------------------------------
// Session fingerprint
// -----------------------------------------------------------------------------

/// Bytes of the HMAC tag kept in a session fingerprint.
const FINGERPRINT_LEN: usize = 16;

/// Derives loggable fingerprints from MCP session IDs.
pub(crate) struct SessionFingerprinter {
    /// HMAC key, zeroed on drop.
    key: Zeroizing<[u8; SHA256_LEN]>,
}

impl SessionFingerprinter {
    /// Draw a fresh key.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if OpenSSL's generator cannot supply the key.
    pub(crate) fn new() -> Result<Self, FilterError> {
        let mut key = Zeroizing::new([0; SHA256_LEN]);
        private_random_bytes(key.as_mut()).map_err(|e| format!("mcp: session fingerprint key: {e}"))?;
        Ok(Self { key })
    }

    /// Fingerprint `session_id`, or `None` if it is absent or cannot be hashed.
    pub(crate) fn fingerprint(&self, session_id: Option<&str>) -> Option<String> {
        let tag = HmacSha256::mac(self.key.as_ref(), session_id?.as_bytes()).ok()?;
        tag.get(..FINGERPRINT_LEN).map(hex)
    }
}

// -----------------------------------------------------------------------------
// Per-request audit state for cross-phase carry-over
// -----------------------------------------------------------------------------

/// Per-request audit state stored in `filter_state` during the request
/// phase and retrieved in the response phase.
///
/// Using `filter_state` (keyed by `current_filter_id`) instead of string-
/// based metadata ensures audit keys never collide with the metrics module's
/// `McpMetricsState` or other filter metadata.
pub(crate) struct AuditState {
    /// Monotonic start time for latency measurement.
    ///
    /// Uses [`std::time::Instant`] so system-clock adjustments never produce
    /// negative or inflated duration values.
    pub start: std::time::Instant,
    /// Tool name from `params.name`, bounded by [`bound_tool_name`]. Empty
    /// when `on_invalid: continue` accepted a call without one.
    pub tool_name: String,
    /// Fingerprint of the `Mcp-Session-Id` header, if present.
    pub session_fingerprint: Option<String>,
    /// MCP protocol version from the body, if present.
    pub protocol_version: Option<String>,
    /// Tenant identifier from [`StateOwner`](praxis_ai_apis::StateOwner),
    /// populated by the `state_owner` filter after authentication.
    /// Omitted when no `state_owner` filter is configured.
    pub tenant: Option<String>,
}

/// How an accepted `tools/call` ended.
#[derive(Clone, Copy)]
pub(crate) enum CallEnd {
    /// The upstream answered with this status.
    Upstream(u16),
    /// The filter saw no upstream response; the client received this status,
    /// or `0` if none was written.
    Gateway(u16),
}

impl CallEnd {
    /// Whether the call failed at the HTTP level.
    pub(crate) fn is_error(self) -> bool {
        let (Self::Upstream(status) | Self::Gateway(status)) = self;
        status == 0 || status >= 400
    }
}

// -----------------------------------------------------------------------------
// Field-length bounds (AGENTS.md § Key Patterns: "bounded classification
// fields").  Caps prevent body-sized INFO records when an MCP request
// carries a large `params.name` or unusual header values.
// -----------------------------------------------------------------------------

/// Maximum byte length for the `mcp_name` audit field.
///
/// Tool names are typically short identifiers. 128 bytes is generous for
/// any realistic name while preventing a 60 KiB `params.name` from
/// inflating audit records.
const MAX_AUDIT_NAME_LEN: usize = 128;

/// Maximum byte length for `mcp_protocol_version`.
const MAX_AUDIT_FIELD_LEN: usize = 128;

/// Maximum bytes of a tool name held until the response.
///
/// Holds the 64 characters a metric label keeps even when each takes four
/// bytes, so the bound never merges labels that would otherwise differ.
const MAX_STORED_NAME_LEN: usize = 256;

/// Bound a tool name for storage in [`AuditState`].
pub(crate) fn bound_tool_name(mut name: String) -> String {
    if name.len() > MAX_STORED_NAME_LEN {
        name.truncate(name.floor_char_boundary(MAX_STORED_NAME_LEN));
        name.shrink_to_fit();
    }
    name
}

/// Truncate `s` to at most `max_len` bytes at a UTF-8 character boundary.
/// Returns `None` if the input is `None`.
fn truncate(s: Option<&str>, max_len: usize) -> Option<&str> {
    s.map(|v| v.split_at(v.floor_char_boundary(max_len)).0)
}

// -----------------------------------------------------------------------------
// Outcome vocabulary (closed set — log collectors can filter on these)
// -----------------------------------------------------------------------------

/// Request rejected by the filter before reaching any upstream.
const OUTCOME_REJECTED: &str = "rejected";

/// Non-tool MCP request (tools/list, initialize, ping …) passed the filter.
const OUTCOME_INITIATED: &str = "initiated";

/// tools/call ended with a status below 400.
const OUTCOME_OK: &str = "ok";

/// tools/call ended with a 4xx/5xx status code, or with none.
const OUTCOME_ERROR: &str = "error";

// -----------------------------------------------------------------------------
// Request-phase: rejection
// -----------------------------------------------------------------------------

/// Emit an audit event for an MCP request **rejected** at the filter layer.
///
/// `rejection_reason` is a closed vocabulary: `"invalid_params"`,
/// `"header_mismatch"`, `"missing_header"`.
///
/// Resource URIs may carry credentials, so `mcp_name` is omitted for
/// methods whose name is a URI.
pub(crate) fn emit_rejected(
    mcp: &McpEnvelope,
    session_fingerprint: Option<&str>,
    tenant: Option<&str>,
    rejection_reason: &str,
) {
    let name = if mcp.method.requires_uri() {
        None
    } else {
        mcp.name.as_deref()
    };
    info!(
        target: "praxis_ai::mcp_audit",
        log_type             = "mcp_audit",
        mcp_method           = super::metrics::sanitize_method(mcp.method.as_str()),
        mcp_name             = truncate(name, MAX_AUDIT_NAME_LEN),
        mcp_session_fingerprint = session_fingerprint,
        mcp_protocol_version = truncate(mcp.protocol_version.as_deref(), MAX_AUDIT_FIELD_LEN),
        mcp_outcome          = OUTCOME_REJECTED,
        mcp_rejection_reason = rejection_reason,
        tenant               = tenant,
        "mcp.call.rejected",
    );
}

// -----------------------------------------------------------------------------
// Request-phase: non-tool methods (complete event emitted at request time)
// -----------------------------------------------------------------------------

/// Emit an audit event for a **non-`tools/call`** MCP request that passed
/// all filter checks.
///
/// Methods such as `tools/list`, `initialize`, `resources/list`, `ping`,
/// and `prompts/list` do not invoke an upstream tool and have no response-
/// phase follow-up. The entire audit record is emitted here.
pub(crate) fn emit_non_tool(
    method: &str,
    session_fingerprint: Option<&str>,
    protocol_version: Option<&str>,
    tenant: Option<&str>,
) {
    info!(
        target: "praxis_ai::mcp_audit",
        log_type             = "mcp_audit",
        mcp_method           = super::metrics::sanitize_method(method),
        mcp_session_fingerprint = session_fingerprint,
        mcp_protocol_version = truncate(protocol_version, MAX_AUDIT_FIELD_LEN),
        mcp_outcome          = OUTCOME_INITIATED,
        tenant               = tenant,
        "mcp.call.initiated",
    );
}

// -----------------------------------------------------------------------------
// Response-phase: completed tool call
// -----------------------------------------------------------------------------

/// Emit the terminal audit event for an accepted `tools/call`.
///
/// Upstream status and latency are recorded only when an upstream response
/// was observed.
pub(crate) fn emit_completed(state: &AuditState, cluster: &str, end: CallEnd) {
    let (upstream_status, gateway_status) = match end {
        CallEnd::Upstream(status) => (Some(status), None),
        CallEnd::Gateway(status) => (None, Some(status)),
    };
    // Compute latency in milliseconds without u128→u64 truncation cast
    // (cast_possible_truncation is deny). `as_secs()` returns u64;
    // `subsec_millis()` returns u32 — both fit u64 natively.
    let duration_ms = upstream_status.map(|_| {
        let elapsed = state.start.elapsed();
        elapsed
            .as_secs()
            .saturating_mul(1000)
            .saturating_add(u64::from(elapsed.subsec_millis()))
    });

    info!(
        target: "praxis_ai::mcp_audit",
        log_type             = "mcp_audit",
        mcp_method           = "tools/call",
        mcp_name             = truncate(Some(state.tool_name.as_str()), MAX_AUDIT_NAME_LEN),
        mcp_session_fingerprint = state.session_fingerprint.as_deref(),
        mcp_protocol_version = truncate(state.protocol_version.as_deref(), MAX_AUDIT_FIELD_LEN),
        mcp_outcome          = if end.is_error() { OUTCOME_ERROR } else { OUTCOME_OK },
        mcp_upstream_status  = upstream_status,
        mcp_gateway_status   = gateway_status,
        mcp_duration_ms      = duration_ms,
        mcp_cluster          = cluster,
        tenant               = state.tenant.as_deref(),
        "mcp.call.completed",
    );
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
    reason = "tests"
)]
pub(super) mod tests {
    use std::{
        sync::{Arc, Mutex},
        time::Instant,
    };

    use tracing_subscriber::layer::SubscriberExt as _;

    use super::{super::envelope::McpMethod, *};

    // Minimal tracing layer that captures event targets for assertion.
    struct CapturingLayer {
        events: Arc<Mutex<Vec<String>>>,
    }

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for CapturingLayer {
        fn on_event(&self, event: &tracing::Event<'_>, _ctx: tracing_subscriber::layer::Context<'_, S>) {
            self.events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(event.metadata().target().to_owned());
        }
    }

    /// Run `f` under a thread-local scoped subscriber that captures event
    /// targets.  Unlike `try_init()`, `set_default()` installs a per-thread
    /// subscriber that does not conflict with other tests running in
    /// parallel, so every test reliably captures its own events.
    fn with_captured_events<F: FnOnce()>(f: F) -> Vec<String> {
        let targets = Arc::new(Mutex::new(Vec::<String>::new()));
        let layer = CapturingLayer {
            events: Arc::clone(&targets),
        };
        let subscriber = tracing_subscriber::registry().with(layer);
        let guard = tracing::subscriber::set_default(subscriber);
        f();
        drop(guard);
        Arc::try_unwrap(targets)
            .expect("only one reference remains")
            .into_inner()
            .unwrap()
    }

    // ── Field-level capture (for content-leak regression tests) ──────

    /// Tracing layer that captures the full textual representation of every
    /// event's fields.  Used by `capture_log_output` to verify that
    /// sensitive content (e.g. resource URIs with credentials) never reaches
    /// the audit log output.
    struct FieldCapture(Arc<Mutex<String>>);

    struct FieldWriter<'a>(&'a mut String);

    impl tracing::field::Visit for FieldWriter<'_> {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            use std::fmt::Write as _;
            write!(self.0, " {}={value:?}", field.name()).expect("writing to a String cannot fail");
        }
    }

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for FieldCapture {
        fn on_event(&self, event: &tracing::Event<'_>, _ctx: tracing_subscriber::layer::Context<'_, S>) {
            let mut line = event.metadata().target().to_owned();
            event.record(&mut FieldWriter(&mut line));
            let mut out = self.0.lock().expect("field capture lock");
            out.push_str(&line);
            out.push('\n');
        }
    }

    /// Captures the target and every field of each tracing event emitted on
    /// this thread, from [`LogCapture::start`] until [`LogCapture::finish`].
    pub(in crate::agentic::mcp) struct LogCapture {
        output: Arc<Mutex<String>>,
        _guard: tracing::subscriber::DefaultGuard,
    }

    impl LogCapture {
        pub(in crate::agentic::mcp) fn start() -> Self {
            let output = Arc::new(Mutex::new(String::new()));
            let subscriber = tracing_subscriber::registry().with(FieldCapture(Arc::clone(&output)));
            Self {
                output,
                _guard: tracing::subscriber::set_default(subscriber),
            }
        }

        pub(in crate::agentic::mcp) fn finish(self) -> String {
            self.output.lock().expect("field capture lock").clone()
        }
    }

    fn capture_log_output<F: FnOnce()>(f: F) -> String {
        let capture = LogCapture::start();
        f();
        capture.finish()
    }

    #[test]
    fn session_fingerprint_is_stable_and_keyed() {
        let (one, other) = (
            SessionFingerprinter::new().unwrap(),
            SessionFingerprinter::new().unwrap(),
        );
        let first = one.fingerprint(Some("sess_abc")).unwrap();
        assert_eq!(first.len(), FINGERPRINT_LEN * 2, "fingerprint is fixed-length hex");
        assert_eq!(
            Some(&first),
            one.fingerprint(Some("sess_abc")).as_ref(),
            "same session correlates"
        );
        assert_ne!(
            Some(&first),
            one.fingerprint(Some("sess_xyz")).as_ref(),
            "sessions differ"
        );
        assert_ne!(
            Some(&first),
            other.fingerprint(Some("sess_abc")).as_ref(),
            "the key matters"
        );
        assert_eq!(one.fingerprint(None), None, "no session, no fingerprint");
    }

    #[test]
    fn stored_name_bound_keeps_multibyte_metric_labels_distinct() {
        let name = |last: char| format!("{}{last}", "\u{1F527}".repeat(63));
        assert_ne!(bound_tool_name(name('a')), bound_tool_name(name('b')));
        assert_eq!(bound_tool_name("\u{1F527}".repeat(100)).chars().count(), 64);
    }

    fn envelope(method: &str, name: Option<&str>, session_id: &str) -> McpEnvelope {
        McpEnvelope {
            method: McpMethod::from_method_str(method),
            name: name.map(str::to_owned),
            protocol_version: Some("2026-11-05".to_owned()),
            session_id: Some(session_id.to_owned()),
        }
    }

    #[test]
    fn emit_rejected_uses_audit_target() {
        let targets = with_captured_events(|| {
            emit_rejected(
                &envelope("tools/call", Some("query_database"), "sess_abc"),
                None,
                Some("acme-corp"),
                "invalid_params",
            );
        });
        assert!(!targets.is_empty(), "expected at least one tracing event, got none");
        assert!(
            targets.iter().all(|t| t == "praxis_ai::mcp_audit"),
            "every event must use the dedicated audit target, got: {targets:?}"
        );
    }

    #[test]
    fn emit_non_tool_uses_audit_target() {
        let targets = with_captured_events(|| {
            emit_non_tool("tools/list", Some("sess_xyz"), Some("2026-11-05"), None);
        });
        assert!(!targets.is_empty(), "expected at least one tracing event, got none");
        assert!(
            targets.iter().all(|t| t == "praxis_ai::mcp_audit"),
            "every event must use the dedicated audit target, got: {targets:?}"
        );
    }

    #[test]
    fn emit_completed_ok_uses_audit_target() {
        let targets = with_captured_events(|| {
            let state = AuditState {
                start: Instant::now(),
                tool_name: "query_database".to_owned(),
                session_fingerprint: Some("0123abcd".to_owned()),
                protocol_version: Some("2026-11-05".to_owned()),
                tenant: Some("acme-corp".to_owned()),
            };
            emit_completed(&state, "analytics-mcp", CallEnd::Upstream(200));
        });
        assert!(!targets.is_empty(), "expected at least one tracing event, got none");
        assert!(
            targets.iter().all(|t| t == "praxis_ai::mcp_audit"),
            "every event must use the dedicated audit target, got: {targets:?}"
        );
    }

    #[test]
    fn emit_completed_error_uses_audit_target() {
        let targets = with_captured_events(|| {
            let state = AuditState {
                start: Instant::now(),
                tool_name: "query_database".to_owned(),
                session_fingerprint: None,
                protocol_version: None,
                tenant: None,
            };
            emit_completed(&state, "analytics-mcp", CallEnd::Upstream(500));
        });
        assert!(!targets.is_empty(), "expected at least one tracing event, got none");
        assert!(
            targets.iter().all(|t| t == "praxis_ai::mcp_audit"),
            "every event must use the dedicated audit target, got: {targets:?}"
        );
    }

    #[test]
    fn duration_ms_is_sane() {
        let state = AuditState {
            start: Instant::now(),
            tool_name: "tool".to_owned(),
            session_fingerprint: None,
            protocol_version: None,
            tenant: None,
        };
        // No panic / overflow expected
        emit_completed(&state, "cluster", CallEnd::Upstream(200));
    }

    // ── Field-length bounding tests ───────────────────────────────────

    #[test]
    fn oversized_tool_name_is_truncated_in_audit() {
        // A tool name longer than MAX_AUDIT_NAME_LEN must be truncated
        // so that body-sized names do not inflate audit records.
        let long_name = "a".repeat(300);
        let output = capture_log_output(|| {
            emit_rejected(
                &envelope("tools/call", Some(&long_name), "sess"),
                None,
                Some("acme"),
                "invalid_params",
            );
        });
        assert!(output.contains("mcp.call.rejected"), "event must be emitted");
        // The full 300-char name must NOT appear
        assert!(
            !output.contains(&long_name),
            "oversized tool name should be truncated, got: {output}"
        );
        // A truncated prefix MUST appear (first 128 chars)
        assert!(
            output.contains(&"a".repeat(MAX_AUDIT_NAME_LEN)),
            "truncated prefix should be present"
        );
    }

    #[test]
    fn normal_tool_name_is_not_truncated() {
        let name = "query_database";
        let output = capture_log_output(|| {
            emit_rejected(
                &envelope("tools/call", Some(name), "sess"),
                None,
                None,
                "invalid_params",
            );
        });
        assert!(output.contains(name), "normal-length tool name must appear in full");
    }

    // ── Content-leak regression tests ────────────────────────────────
    //
    // `emit_rejected` omits `mcp_name` for methods whose name is a
    // resource URI, since URIs may contain credentials. A credential
    // marker embedded in a URI must never appear in the captured log
    // output.
    //
    // Pattern: `test_utils::capture_log_output` with a marker string,
    // per AGENTS.md § Key Patterns.

    #[test]
    fn rejected_resource_uri_credential_not_logged() {
        let marker = "AUDIT_SECRET_TOKEN_12345";
        let uri_with_creds = format!("https://internal.corp/data?token={marker}&page=1");

        let output = capture_log_output(|| {
            emit_rejected(
                &envelope("resources/read", Some(&uri_with_creds), "sess_resource"),
                None,
                Some("acme-corp"),
                "missing_header",
            );
        });

        // Positive: event was emitted
        assert!(
            output.contains("mcp.call.rejected"),
            "expected rejection event in output: {output}"
        );
        // Negative: credential marker must be absent
        assert!(
            !output.contains(marker),
            "credential marker '{marker}' leaked into audit output: {output}"
        );
        // Negative: full URI must be absent
        assert!(
            !output.contains(&uri_with_creds),
            "full URI leaked into audit output: {output}"
        );
    }

    #[test]
    fn rejected_tools_call_name_is_logged() {
        // For tools/call, the tool name IS logged — verify it appears.
        let tool_name = "query_database";

        let output = capture_log_output(|| {
            emit_rejected(
                &envelope("tools/call", Some(tool_name), "sess_tool"),
                None,
                Some("acme-corp"),
                "invalid_params",
            );
        });

        assert!(
            output.contains("mcp.call.rejected"),
            "expected rejection event in output: {output}"
        );
        assert!(
            output.contains(tool_name),
            "tool name '{tool_name}' should be present in audit output: {output}"
        );
    }
}
