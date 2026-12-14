// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Configuration for a managed Responses listener.

use std::{collections::HashSet, net::SocketAddrV4};

use anyhow::{Result, ensure};
use http::uri::PathAndQuery;
use serde::Deserialize;

use super::{MAX_MESSAGE, metering::MeterConfig};

/// Registry key for the managed filter.
pub(crate) const FILTER_NAME: &str = "responses_websocket";
/// Default upgrade path and fixed provider endpoint.
pub const RESPONSES_PATH: &str = "/v1/responses";

/// Limits and identity policy for one dedicated listener.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FilterConfig {
    /// Exact upgrade path. Defaults to `/v1/responses`.
    #[serde(default = "responses_path")]
    pub path: String,
    /// Up to 4096 authenticated subjects. Each gets one in-flight turn per filter instance.
    pub subjects: Vec<String>,
    /// Allowed model identifiers. Supply between 1 and 128 distinct names.
    pub models: Vec<String>,
    /// IPv4 loopback address and port of the trusted WebSocket peer.
    pub upstream: Option<SocketAddrV4>,
    /// Named Praxis WSS cluster with verified TLS. Mutually exclusive with upstream.
    pub cluster: Option<String>,
    /// Credential injection chain used only with a named cluster.
    pub outbound_filters: Option<praxis_core::config::ChainRef>,
    /// Per-socket limits on incoming application messages.
    #[serde(default)]
    pub ingress: IngressLimits,
    /// Deadlines for establishing and using a provider session.
    #[serde(default)]
    pub timeouts: Timeouts,
    /// Optional PPE policy backed by a named Limitador cluster. Leave disabled when using `accounting`.
    #[serde(default)]
    pub quota: QuotaConfig,
    /// Optional durable policy. Choose a compiled backend and supply a unique `event_id` UUID per turn.
    pub accounting: Option<super::accounting::TurnAccounting>,
    /// Opt-in metrics, spans and per-turn event exporters.
    #[serde(default)]
    pub metering: MeterConfig,
}

/// Bound all input, including malformed and overlapping messages.
#[derive(Clone, Copy, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct IngressLimits {
    /// Maximum message length in bytes, up to 65536.
    pub max_message_bytes: usize,
    /// Maximum messages per one-second window. Defaults to 20.
    pub messages_per_second: usize,
    /// Maximum payload bytes per one-second window. Defaults to 262144.
    pub bytes_per_second: usize,
}

impl Default for IngressLimits {
    fn default() -> Self {
        Self {
            max_message_bytes: MAX_MESSAGE,
            messages_per_second: 20,
            bytes_per_second: 256 * 1024,
        }
    }
}

/// Positive deadlines in milliseconds, each capped at 60000.
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Timeouts {
    /// Provider handshake deadline. Defaults to 5000.
    pub connect_ms: u64,
    /// Deadline from dispatch through the last provider event. Defaults to 10000.
    pub turn_ms: u64,
    /// Time to wait for the next client turn. Defaults to 60000.
    pub idle_ms: u64,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self {
            connect_ms: 5_000,
            turn_ms: 10_000,
            idle_ms: 60_000,
        }
    }
}

/// Admission and reporting through the PPE Limitador plugin.
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct QuotaConfig {
    /// Enable quota checks and debits. Disabled by default.
    pub enabled: bool,
    /// Named Limitador cluster. Required when quota is enabled.
    pub cluster: String,
    /// Outbound policy chain for the two quota calls.
    pub outbound_filters: Option<praxis_core::config::ChainRef>,
    /// Limitador namespace. Defaults to `responses-websocket`.
    pub namespace: String,
    /// Timeout for each policy call in seconds. Defaults to 2.
    pub timeout_seconds: u16,
    /// Debit when usage is missing or zero. Defaults to 1000.
    pub missing_usage_charge: u32,
}

impl Default for QuotaConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            cluster: String::new(),
            outbound_filters: None,
            namespace: "responses-websocket".to_owned(),
            timeout_seconds: 2,
            missing_usage_charge: 1_000,
        }
    }
}

/// Construct the default owned path for deserialization.
fn responses_path() -> String {
    RESPONSES_PATH.to_owned()
}

impl FilterConfig {
    /// Reject inconsistent configuration before pipeline construction.
    pub fn validate(&self) -> Result<()> {
        let path = self.path.parse::<PathAndQuery>()?;
        ensure!(
            path.path().starts_with('/') && path.path() != "/healthz" && path.query().is_none(),
            "path must be an exact absolute request path distinct from /healthz"
        );
        validate_names("subjects", &self.subjects, 4096)?;
        validate_names("models", &self.models, 128)?;
        self.metering.validate(&self.subjects, &self.models)?;
        self.validate_accounting()?;
        ensure!(
            match (self.upstream, self.cluster.as_deref()) {
                (Some(addr), None) => addr.ip().is_loopback() && addr.port() != 0 && self.outbound_filters.is_none(),
                (None, Some(name)) => !name.trim().is_empty(),
                _ => false,
            },
            "choose either a named WSS cluster or an IPv4 loopback upstream"
        );
        ensure!(
            self.quota.enabled != self.quota.cluster.trim().is_empty(),
            "set quota.enabled and quota.cluster together"
        );
        ensure!(
            self.quota.enabled || self.quota.outbound_filters.is_none(),
            "quota.outbound_filters requires quota.enabled"
        );
        self.validate_ingress()?;
        self.validate_quota()
    }

    /// Only a single authority may charge a turn.
    fn validate_accounting(&self) -> Result<()> {
        if let Some(accounting) = &self.accounting {
            ensure!(!self.quota.enabled, "choose one accounting authority per turn");
            ensure!(
                accounting.input_overhead_tokens > 0
                    && accounting.input_overhead_tokens.saturating_add(1) < accounting.reserve_tokens,
                "framing must leave space for input and output"
            );
            accounting.policy.validate(accounting.reserve_tokens)?;
        }
        Ok(())
    }

    /// Keep work bounded even on a long-lived socket.
    fn validate_ingress(&self) -> Result<()> {
        ensure!(
            (1..=MAX_MESSAGE).contains(&self.ingress.max_message_bytes),
            "max_message_bytes must be between 1 and {MAX_MESSAGE}"
        );
        ensure!(
            (1..=10_000).contains(&self.ingress.messages_per_second),
            "messages_per_second must be between 1 and 10000"
        );
        ensure!(
            (self.ingress.max_message_bytes..=16 * 1024 * 1024).contains(&self.ingress.bytes_per_second),
            "bytes_per_second must cover one max-sized message and be at most 16 MiB"
        );
        for (label, value) in [
            ("connect_ms", self.timeouts.connect_ms),
            ("turn_ms", self.timeouts.turn_ms),
            ("idle_ms", self.timeouts.idle_ms),
        ] {
            ensure!((1..=60_000).contains(&value), "{label} must be between 1 and 60000");
        }
        Ok(())
    }

    /// Ensure the plugin receives a valid descriptor and timeout.
    fn validate_quota(&self) -> Result<()> {
        ensure!(
            !self.quota.namespace.is_empty()
                && self.quota.namespace.len() <= 64
                && self
                    .quota
                    .namespace
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')),
            "namespace must be a 1–64 character identifier"
        );
        ensure!(
            (1..=3).contains(&self.quota.timeout_seconds),
            "quota timeout_seconds must be between 1 and 3"
        );
        ensure!(
            self.quota.missing_usage_charge > 0,
            "missing_usage_charge must be positive"
        );
        Ok(())
    }
}

/// Bound the subject map and model label cardinality.
fn validate_names(label: &str, names: &[String], maximum: usize) -> Result<()> {
    ensure!(
        (1..=maximum).contains(&names.len()),
        "{label} must contain between 1 and {maximum} entries"
    );
    let unique = names.iter().collect::<HashSet<_>>();
    ensure!(
        unique.len() == names.len()
            && names
                .iter()
                .all(|name| !name.trim().is_empty() && name.len() <= 128 && !name.chars().any(char::is_control)),
        "{label} must contain distinct, non-empty names of at most 128 bytes without control characters"
    );
    Ok(())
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
    use serde_json::{Value, json};

    use super::*;

    fn example() -> Value {
        json!({"subjects": ["first", "second"], "models": ["custom-text"], "upstream": "127.0.0.1:9201"})
    }

    fn validate(values: Value) -> Result<FilterConfig> {
        let config: FilterConfig = serde_json::from_value(values)?;
        config.validate()?;
        Ok(config)
    }

    #[test]
    fn accepts_custom_routing_and_limits() -> Result<()> {
        let mut values = example();
        values["path"] = json!("/custom/responses");
        values["upstream"] = json!("127.0.0.1:9201");
        values["quota"] =
            json!({"enabled":true,"cluster":"quota","namespace":"custom_bucket","missing_usage_charge":7});
        values["ingress"] = json!({"max_message_bytes":512,"messages_per_second":3,"bytes_per_second":1024});
        let config = validate(values)?;
        assert_eq!(config.path, "/custom/responses");
        assert_eq!(config.quota.missing_usage_charge, 7);
        Ok(())
    }

    #[test]
    fn large_subject_sets_do_not_expand_model_cardinality() {
        let mut names: Vec<_> = (0..4096).map(|id| format!("principal-{id}")).collect();
        assert!(validate_names("subjects", &names, 4096).is_ok());
        assert!(validate_names("models", &names, 128).is_err());
        names.push("overflow".to_owned());
        assert!(validate_names("subjects", &names, 4096).is_err());
    }

    #[test]
    fn rejects_invalid_configuration() {
        for (key, value) in [
            ("upstream", json!("192.0.2.1:8080")),
            ("quota", json!({"enabled":true})),
            ("quota", json!({"cluster":"quota"})),
            ("quota", json!({"namespace":"space inside"})),
            ("quota", json!({"missing_usage_charge":0})),
            ("path", json!("/v1/responses?alternate=true")),
            ("subjects", json!(["first", "first"])),
            ("models", json!([])),
            ("ingress", json!({"max_message_bytes":65537})),
            ("ingress", json!({"max_message_bytes":1024,"bytes_per_second":512})),
            ("timeouts", json!({"turn_ms":0})),
            ("unknown", json!(true)),
        ] {
            let mut values = example();
            values[key] = value;
            assert!(validate(values).is_err(), "accepted invalid {key}");
        }
    }
}
