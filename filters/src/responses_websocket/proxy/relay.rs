// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! One upstream turn. Keep the subject gate, reservation and provider send
//! together so a disconnect cannot trigger a replay or release a spent hold.

use std::time::Duration;

use anyhow::{Context as _, Result, bail, ensure};
use futures::{SinkExt as _, StreamExt as _};
use serde_json::Value;
use tokio::{sync::OwnedMutexGuard, time::timeout};
use tokio_tungstenite::tungstenite::Message;

use super::{Socket, ingress::TurnRequest, reservation::Reservation};
use crate::responses_websocket::{
    ceiling::Ceiling,
    metering::{Turn, Usage},
    provider::Upstream,
    quota::QuotaDenial,
    response::Event,
    settlement::Permit,
};

/// All resources required to send and account for one inference.
pub(super) struct Dispatch<'a> {
    /// Enforce the reservation before releasing provider output.
    ceiling: Option<Ceiling>,
    /// Validated provider request with gateway metadata removed.
    command: Option<Message>,
    /// Expected provider model, borrowed from the current request.
    model: &'a str,
    /// Exactly one authority owns the debit for this operation.
    admission: Admission,
}

impl<'a> Dispatch<'a> {
    /// Serialize the validated command once. Its retry key is local to Praxis.
    pub(super) fn new(request: &'a TurnRequest, ceiling: Option<Ceiling>, admission: Admission) -> Result<Self> {
        Ok(Self {
            ceiling,
            command: Some(Message::Text(serde_json::to_string(request)?.into())),
            model: &request.model,
            admission,
        })
    }

    /// Apply the selected policy before forwarding the terminal event.
    /// Missing usage triggers the PPE fallback or leaves a durable reservation in place.
    pub(super) async fn finish(
        mut self,
        io: &mut Socket<'_>,
        connection: &mut Upstream,
        deadline: Duration,
        turn: &mut Turn<'_>,
    ) -> Result<bool> {
        let result = timeout(deadline, self.relay(io, connection, turn)).await;
        if !turn.dispatched {
            return self.admission.release(io, turn, !matches!(result, Ok(Ok(_)))).await;
        }
        if let Ok(Ok(Some(terminal))) = result {
            return terminal.finish(self.admission, io, turn).await;
        }
        self.admission
            .interrupt(io, turn, result.is_err(), !matches!(result, Ok(Ok(None))))
            .await;
        Ok(false)
    }

    /// Pin the send so an overlapping command cannot restart it. Once it is
    /// polled a partial write may have reached the provider.
    async fn relay(
        &mut self,
        io: &mut Socket<'_>,
        connection: &mut Upstream,
        turn: &mut Turn<'_>,
    ) -> Result<Option<Terminal>> {
        let command = self.command.take().context("turn already dispatched")?;
        let send = async {
            match &mut self.admission {
                Admission::Policy(permit) => permit.arm(),
                Admission::Local {
                    debit: Some(reservation),
                    ..
                } => {
                    reservation.claim().await.map_err(anyhow::Error::msg)?;
                    turn.ledger_state("dispatch_possible");
                },
                Admission::Local { debit: None, .. } => {},
            }
            turn.account("cancelled", Usage::default());
            connection
                .wire
                .stream()
                .send(command)
                .await
                .map_err(anyhow::Error::from)
        };
        let Some(sent) = io.while_open(send).await? else {
            return Ok(None);
        };
        sent?;
        relay_turn(io, connection, self.model, turn, self.ceiling.as_mut()).await
    }
}

/// The gate travels with the charge. This prevents a second turn being
/// admitted while a policy check or the provider write is still in flight.
pub(super) enum Admission {
    /// The independent PPE worker holds the subject gate.
    Policy(Permit),
    /// Direct metering or durable ledger admission.
    Local {
        /// Release only after settlement or cancellation.
        _gate: OwnedMutexGuard<()>,
        /// The policy and opaque receipt returned by a durable admission.
        debit: Option<Reservation>,
    },
}

impl Admission {
    /// Link a telemetry event to its durable reservation before opening the upstream.
    pub(super) fn record(&self, turn: &mut Turn<'_>, operation_id: Option<uuid::Uuid>) {
        turn.admitted = true;
        if let Self::Local {
            debit: Some(reservation),
            ..
        } = self
        {
            turn.operation_id = operation_id;
            turn.receipt_id = Some(reservation.audit_id());
            turn.accounting_state = Some("reserved");
        }
    }

    /// A failed claim prevents the first write and therefore costs zero.
    async fn release(self, io: &mut Socket<'_>, turn: &mut Turn<'_>, failed: bool) -> Result<bool> {
        self.unused().await?;
        turn.ledger_state("released");
        if failed {
            turn.outcome = "accounting_unavailable";
            io.error(turn.outcome).await?;
        }
        Ok(false)
    }

    /// An interrupted provider can no longer release the reservation.
    async fn interrupt(self, io: &mut Socket<'_>, turn: &mut Turn<'_>, timed_out: bool, notify: bool) {
        turn.account(
            if timed_out {
                "timeout"
            } else if turn.outcome == "turn_limit_exceeded" {
                "turn_limit_exceeded"
            } else {
                "interrupted"
            },
            Usage::default(),
        );
        if let Err(code) = self.settle(None).await {
            tracing::error!(code, "could not settle interrupted turn");
        }
        if notify {
            let _reply = io
                .error(if turn.outcome == "turn_limit_exceeded" {
                    "turn_limit_exceeded"
                } else {
                    "turn_interrupted"
                })
                .await;
        }
    }

    /// Release a reservation when dispatch provably never started.
    pub(super) async fn unused(self) -> Result<()> {
        if let Self::Local {
            debit: Some(reservation),
            ..
        } = self
        {
            reservation.settle(Some(0)).await.map_err(anyhow::Error::msg)?;
        }
        Ok(())
    }

    /// Report through PPE, settle a reservation or skip charging for local limits only.
    async fn settle(self, usage: Option<u32>) -> Result<(), &'static str> {
        match self {
            Self::Policy(permit) => permit.settle(usage).await.map_err(QuotaDenial::code),
            Self::Local {
                debit: Some(reservation),
                ..
            } => reservation.settle(usage).await,
            Self::Local { debit: None, .. } => Ok(()),
        }
    }
}

/// Empty deltas do not establish time to first token.
fn has_text(event: &Value) -> bool {
    event
        .get("delta")
        .and_then(Value::as_str)
        .is_some_and(|text| !text.is_empty())
}

/// Accounting evidence survives independently of the response delivery decision.
struct Terminal {
    /// Bounded telemetry and client decision.
    outcome: &'static str,
    /// Trusted after correlation and accounting validation.
    usage: Usage,
    /// A rejected snapshot never reaches the client.
    delivery: Option<Value>,
}

impl Terminal {
    /// A final response is only released after the accounting authority accepts it.
    async fn finish(self, admission: Admission, io: &mut Socket<'_>, turn: &mut Turn<'_>) -> Result<bool> {
        turn.account(self.outcome, self.usage);
        turn.ledger_state("unconfirmed");
        if let Err(code) = admission.settle(self.usage.total_tokens).await {
            turn.outcome = code;
            io.error(code).await?;
            return Ok(false);
        }
        turn.ledger_state(if self.usage.total_tokens.is_some() {
            "settled"
        } else {
            "unknown_usage"
        });
        let Some(completion) = self.delivery else {
            io.error(self.outcome).await?;
            return Ok(false);
        };
        io.send(completion.to_string()).await?;
        Ok(true)
    }

    /// Never use a provisional report or contradictory counts for a debit.
    fn withheld(limit: &Ceiling, event: &Value, kind: &Event) -> Result<Self> {
        ensure!(matches!(kind, Event::Terminal(_)), "interrupted output");
        let usage = limit
            .withheld_usage(event)
            .context("invalid or excessive provider consumption")?;
        Ok(Self {
            outcome: "turn_limit_exceeded",
            usage,
            delivery: None,
        })
    }

    /// Retain the original event only when delivery is allowed.
    fn accepted(outcome: &'static str, event: Value) -> Self {
        Self {
            outcome,
            usage: Usage::from_event(&event),
            delivery: Some(event),
        }
    }
}

/// Validate each event and return the terminal to the caller for policy handling.
async fn relay_turn(
    io: &mut Socket<'_>,
    upstream: &mut Upstream,
    model: &str,
    turn: &mut Turn<'_>,
    mut ceiling: Option<&mut Ceiling>,
) -> Result<Option<Terminal>> {
    while let Some(inbound) = io.while_open(upstream.wire.stream().next()).await? {
        match inbound.context("upstream disconnected")?? {
            Message::Text(raw) => {
                let event: Value = serde_json::from_str(&raw)?;
                // Correlation precedes both the accounting and delivery decisions.
                let kind = upstream.responses.accept(&event, model)?;
                if let Some(limit) = ceiling.as_deref_mut()
                    && limit.check(&event, &kind).is_err()
                {
                    turn.outcome = "turn_limit_exceeded";
                    return Terminal::withheld(limit, &event, &kind).map(Some);
                }
                match kind {
                    Event::Terminal(outcome) => return Ok(Some(Terminal::accepted(outcome, event))),
                    Event::Delta if has_text(&event) => {
                        turn.first_delta();
                    },
                    Event::Created | Event::Delta | Event::Progress => {},
                }
                io.send(raw.to_string()).await?;
            },
            Message::Close(_) => bail!("upstream closed during inference"),
            Message::Ping(_) => upstream.wire.stream().flush().await?,
            Message::Pong(_) => {},
            _ => bail!("unsupported upstream message"),
        }
    }
    Ok(None)
}
