// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Validate client commands and enforce per-socket limits before admission.

use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, ensure};
use praxis_filter::managed_websocket::ManagedWebSocketMessage;
use serde::{Deserialize, Serialize};

use crate::responses_websocket::{
    ceiling::Ceiling,
    config::{FilterConfig, IngressLimits},
};

/// Apply ingress policy before deserializing user input.
pub(super) fn read_turn(
    message: ManagedWebSocketMessage,
    ingress: &mut Ingress,
    models: &[String],
) -> Result<TurnRequest, &'static str> {
    let bytes = message_bytes(&message);
    // Count every complete application message, including rejected input.
    if !ingress.accept(bytes, Instant::now()) {
        return Err("message_rate_exceeded");
    }
    if bytes > ingress.limits.max_message_bytes {
        return Err("message_too_large");
    }
    let ManagedWebSocketMessage::Text(raw) = message else {
        return Err("text_messages_required");
    };
    parse_turn(&raw, models).map_err(|_error| "invalid_inference_request")
}

/// Accept only the supported text-only subset of response.create.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct TurnRequest {
    /// Protocol operation selected by the client.
    #[serde(rename = "type")]
    event: TurnEvent,
    /// The retry identifier belongs to the gateway and stays off the upstream wire.
    #[serde(skip_serializing)]
    pub(super) event_id: Option<uuid::Uuid>,
    /// Model checked against the configured allowlist.
    pub(super) model: String,
    /// Plain text input, never included in usage events.
    input: String,
    /// Gateway-controlled only. A client cannot raise the provider cap.
    #[serde(skip_deserializing, skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
}

impl TurnRequest {
    /// Only durable reservations impose a generation ceiling. Reject prompts that exhaust it.
    pub(super) fn bound(&mut self, config: &FilterConfig) -> Result<Option<Ceiling>> {
        let Some(policy) = &config.accounting else {
            return Ok(None);
        };
        let limit = Ceiling::new(policy.reserve_tokens, policy.input_overhead_tokens, &self.input)
            .context("no output capacity")?;
        self.max_output_tokens = Some(limit.output);
        Ok(Some(limit))
    }
}

/// Supported client commands.
#[derive(Deserialize, Serialize)]
enum TurnEvent {
    /// Begin one independent text response.
    #[serde(rename = "response.create")]
    Create,
}

/// Reject unknown options and unsupported model names.
pub(super) fn parse_turn(raw: &str, models: &[String]) -> Result<TurnRequest> {
    let event: TurnRequest = serde_json::from_str(raw)?;
    ensure!(models.contains(&event.model) && !event.input.is_empty());
    Ok(event)
}

/// Count payload bytes independently of frame segmentation.
pub(super) fn message_bytes(message: &ManagedWebSocketMessage) -> usize {
    match message {
        ManagedWebSocketMessage::Text(raw) => raw.len(),
        ManagedWebSocketMessage::Binary(raw) => raw.len(),
    }
}

/// Fixed one-second accounting window for a single socket.
pub(super) struct Ingress {
    /// Configured per-message and aggregate limits.
    limits: IngressLimits,
    /// Start of the current window.
    start: Instant,
    /// Number of received messages.
    count: usize,
    /// Cumulative application bytes in the window.
    bytes: usize,
}

impl Ingress {
    /// Start an empty ingress window.
    pub(super) fn new(limits: IngressLimits, now: Instant) -> Self {
        Self {
            limits,
            start: now,
            count: 0,
            bytes: 0,
        }
    }

    /// Charge the full message before checking either limit.
    pub(super) fn accept(&mut self, bytes: usize, now: Instant) -> bool {
        if now.saturating_duration_since(self.start) >= Duration::from_secs(1) {
            *self = Self::new(self.limits, now);
        }
        self.count = self.count.saturating_add(1);
        self.bytes = self.bytes.saturating_add(bytes);
        self.count <= self.limits.messages_per_second && self.bytes <= self.limits.bytes_per_second
    }
}
