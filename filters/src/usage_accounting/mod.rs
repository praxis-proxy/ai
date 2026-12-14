// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Protocol-independent access checks and accounting. Deployment policy
//! binds a verified identity to one project and its configured ledger.
//! Adapters supply a validated resource, operation ID and cost in units.

mod backend;
// Without a compiled driver, configurations with accounting are rejected at
// load time. Only drivers consume operation fields and create ledger replies.
#[cfg_attr(
    not(feature = "usage-accounting-postgres"),
    expect(dead_code, reason = "no storage driver compiled")
)]
mod ledger;
use ledger::Ledger;
pub(crate) use ledger::{Charge, Denial, Operation, Receipt};
mod oidc;
#[cfg(feature = "usage-accounting-postgres")]
mod postgres;
pub(crate) use oidc::SessionIdentity;
#[cfg(feature = "usage-accounting-postgres")]
pub use postgres::monitor::refresh_accounting;
#[cfg(test)]
#[cfg(feature = "usage-accounting-postgres")]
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

use std::collections::BTreeMap;

use anyhow::{Result, ensure};
use praxis_filter::{AuthenticatedIdentity, HttpFilterContext};
use serde::Deserialize;

/// A single filter instance owns one tenant and project. Other projects may
/// share its database and consume the same tenant allowance.
#[derive(Debug, Deserialize)]
#[serde(try_from = "backend::Policy")]
pub(crate) struct AccountingConfig {
    /// Bind once per policy, so both protocol adapters see only the ledger contract.
    ledger: std::sync::Arc<dyn Ledger>,
    /// Operator-assigned tenant ID.
    tenant: String,
    /// Project within this tenant.
    project: String,
    /// Trusted principal mapping, checked before any charge or dispatch.
    identity: IdentityRule,
    /// Limits in a shared unit across protocols.
    budgets: Budgets,
}

/// Verify a signed token, bind a TLS peer or consume claims verified by an earlier filter.
/// A caller-supplied subject header alone cannot establish identity.
#[derive(Debug, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
enum IdentityRule {
    /// Signed access tokens from a configured OIDC issuer.
    Oidc(oidc::Issuer),
    /// A workload account bound to a verified client certificate.
    Mtls {
        /// Stable workload ID across key rotations.
        subject: String,
        /// Accepted lowercase SHA-256 leaf digests. Two allow a rolling rotation.
        certificates: Vec<String>,
    },
    /// Verified identity from an upstream Praxis authentication filter.
    Claims {
        /// Custom claim whose value must equal the configured tenant.
        tenant_claim: String,
        /// Custom claim whose value must equal the configured project.
        project_claim: String,
        /// Optional required membership.
        role: Option<String>,
    },
}

/// Fixed UTC windows apply to every level of a hierarchy.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Budgets {
    /// Duration of each window, aligned to the Unix epoch.
    window_seconds: u32,
    /// Entire tenant across projects.
    tenant: u32,
    /// All subjects within the configured project.
    project: u32,
    /// One authenticated principal in this project.
    subject: u32,
}

/// Reject ambiguous labels, empty claims and unbounded identifiers.
fn valid(value: &str) -> bool {
    !value.trim().is_empty() && value.len() <= 128 && !value.chars().any(char::is_control)
}

impl AccountingConfig {
    /// Charge through the backend bound to this policy at configuration time.
    pub(crate) async fn debit(&self, operation: Operation<'_>) -> Result<Receipt, Denial> {
        self.ledger.debit(self, operation).await
    }

    /// Claim this reservation exactly once before attempting to send any bytes.
    #[cfg(feature = "responses-websocket-filter")]
    pub(crate) async fn begin_dispatch(&self, receipt: Receipt) -> Result<(), Denial> {
        self.ledger.begin_dispatch(self, receipt).await
    }

    /// Keep backend-specific receipts opaque to the turn relay.
    #[cfg(feature = "responses-websocket-filter")]
    pub(crate) async fn settle(&self, receipt: Receipt, units: u32) -> Result<(), Denial> {
        self.ledger.settle(self, receipt, units).await
    }

    /// Validate the complete policy before a listener can start.
    pub(crate) fn validate(&self, maximum_charge: u32) -> Result<()> {
        let limits = &self.budgets;
        ensure!(
            (1..=31_536_000).contains(&limits.window_seconds),
            "invalid budget window"
        );
        ensure!(
            maximum_charge > 0
                && maximum_charge <= limits.subject
                && limits.subject <= limits.project
                && limits.project <= limits.tenant,
            "invalid budget hierarchy"
        );
        self.validate_identity()
    }

    /// Reject ambiguous claim sources or unusable certificate digests.
    fn validate_identity(&self) -> Result<()> {
        match &self.identity {
            IdentityRule::Oidc(issuer) => issuer.validate()?,
            IdentityRule::Mtls { subject, certificates } => {
                ensure!(
                    valid(subject)
                        && (1..=2).contains(&certificates.len())
                        && certificates
                            .iter()
                            .all(|v| v.len() == 64
                                && v.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))),
                    "expected a workload and one or two lowercase SHA-256 certificate fingerprints"
                );
            },
            IdentityRule::Claims {
                tenant_claim,
                project_claim,
                role,
            } => {
                ensure!(
                    tenant_claim != project_claim
                        && valid(tenant_claim)
                        && valid(project_claim)
                        && role.as_deref().is_none_or(valid),
                    "invalid verified claim mapping"
                );
            },
        }
        Ok(())
    }

    /// Require TLS for every durable policy. Remove a bearer token verified
    /// here before forwarding. Earlier authentication filters own their credentials.
    pub(crate) async fn authenticate(&self, ctx: &mut HttpFilterContext<'_>) -> Option<SessionIdentity> {
        if !ctx.downstream_tls {
            return None;
        }
        if let IdentityRule::Oidc(issuer) = &self.identity {
            let token = {
                let mut headers = ctx.request.headers.get_all(http::header::AUTHORIZATION).iter();
                let (scheme, token) = headers.next()?.to_str().ok()?.split_once(' ')?;
                if !scheme.eq_ignore_ascii_case("bearer") || token.len() > 16384 || headers.next().is_some() {
                    return None;
                }
                token.to_owned()
            };
            let session = issuer.verify(&token, &self.tenant, &self.project).await.ok()?;
            if ctx
                .extensions
                .get::<AuthenticatedIdentity>()
                .is_some_and(|id| id.subject_id() != session.subject)
            {
                return None;
            }
            ctx.request_headers_to_remove.push(http::header::AUTHORIZATION);
            return Some(session);
        }
        Some(SessionIdentity {
            subject: self.authorize(ctx)?.to_owned(),
            #[cfg(feature = "responses-websocket-filter")]
            lease: None,
        })
    }

    /// Fail closed on expiration, issuer key retirement or stale revocations.
    #[cfg(feature = "responses-websocket-filter")]
    pub(crate) async fn current(&self, session: &SessionIdentity) -> bool {
        match (&self.identity, &session.lease) {
            (IdentityRule::Oidc(issuer), Some(lease)) => issuer.check(&session.subject, lease).await.is_ok(),
            (IdentityRule::Oidc(_), None) | (_, Some(_)) => false,
            (_, None) => true,
        }
    }

    /// Resolve non-bearer identities from the verified request context. Both
    /// protocol adapters call this through the request authentication step.
    fn authorize<'a>(&'a self, ctx: &'a HttpFilterContext<'_>) -> Option<&'a str> {
        if !ctx.downstream_tls {
            return None;
        }
        if let IdentityRule::Mtls { certificates, .. } = &self.identity {
            let digest = ctx.peer_identity.as_ref()?.hex_digest();
            if !certificates.contains(&digest) {
                return None;
            }
        }
        self.subject(ctx.extensions.get::<AuthenticatedIdentity>())
    }

    /// Recheck the immutable identity projection when taking over a socket.
    /// A workload has exactly one configured subject, authenticated at the head.
    pub(crate) fn subject<'a>(&'a self, identity: Option<&'a AuthenticatedIdentity>) -> Option<&'a str> {
        match &self.identity {
            IdentityRule::Oidc(_) => None,
            IdentityRule::Mtls { subject, .. } => {
                identity.is_none_or(|id| id.subject_id() == subject).then_some(subject)
            },
            IdentityRule::Claims { role, .. } => {
                let id = identity?;
                (valid(id.subject_id())
                    && self.matches_claims(id.custom_claims())
                    && role.as_ref().is_none_or(|r| id.roles().contains(r)))
                .then_some(id.subject_id())
            },
        }
    }

    /// Tenant and project must come from distinct, verified claims.
    fn matches_claims(&self, claims: &BTreeMap<String, String>) -> bool {
        matches!(&self.identity, IdentityRule::Claims {tenant_claim, project_claim, ..}
            if claims.get(tenant_claim) == Some(&self.tenant) && claims.get(project_claim) == Some(&self.project))
    }
}
