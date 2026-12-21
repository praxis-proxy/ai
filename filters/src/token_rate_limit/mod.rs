// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Token-denominated rate limiting filter.
//!
//! **Experimental.** Requires the `token-rate-limit-filter` cargo
//! feature, which is off by default and activates the `experimental`
//! marker. This filter delivers the epic's agreed M1/M2/M6/M7 scope (see
//! below), but its parent proposal (`00121_token-rate-limiting.md`) is
//! not yet `accepted`, and open questions remain: HA/clustered-Valkey
//! failure modes, and this filter's relationship to Kuadrant's
//! `TokenRateLimitPolicy` (a separate, already-shipped mechanism for
//! the same problem -- see `ai#127`). The configuration surface may
//! change between releases. Anything beyond the agreed M1/M2/M6/M7 scope
//! belongs in `praxis-proxy/experimental` first, not here -- see
//! `grid#101`.
//!
//! Implements the agreed M1/M2/M6 core of the token rate limiting
//! proposal (`00121_token-rate-limiting.md` in `praxis-proxy/enhancements`,
//! tracked by epic `ai#121`): an ordered list of `rules`, each an optional
//! static header-value match condition ("static matchers")
//! bound to an independently-chosen admission algorithm and its own
//! token budget, reservation-based admission reconciled against actual
//! provider-reported usage, and standard 429 responses with
//! token-denominated rate limit headers.
//!
//! Two algorithms are supported per rule, chosen via `algorithm:`:
//!
//! - `sliding_window` (see [`ledger`]): exact sliding-window admission, adapted from nerdalert's
//!   `poc/distributed-token-rate-limit-demo` spike branch. Tracks usage over a continuous trailing `window`.
//! - `token_bucket` (see [`token_bucket_ledger`]): continuous refill up to `capacity` at `refill_rate` tokens/second,
//!   reusing the refill formula from Praxis's own lock-free `traffic_management::token_bucket`, extended with the
//!   reserve/reconcile split this filter needs.
//!
//! Both sit behind the same pluggable [`backend`] trait, so either
//! algorithm runs in-process (`backend: {kind: memory}`) or against a shared Redis/Valkey
//! backend (`backend: {kind: redis}` or `{kind: valkey}`) for state shared across gateway
//! instances/replicas -- see `praxis-proxy/grid#83` for the fuller
//! shared-backend spec this milestone is a narrower slice of.
//!
//! Per-rule algorithm choice, rather than one fixed algorithm for the
//! whole filter, mirrors the `GuardrailsFilter`'s own `rules: Vec<RuleConfig>`
//! architecture and answers the maintainer's own framing on
//! `ai#789`/`praxis#551` ("this looks like a per-rule choice, similar to
//! `shadow`/enforcement-action knobs elsewhere").
//!
//! Deliberately deferred, pending the proposal's own open design questions:
//!
//! - **CEL-expression matchers**: only static, exact header-value equality matching is implemented (overlapping
//!   `praxis#189`/`#232`).
//! - **Flexible bucket keys (M5)**: filter-level `key:` accepts `global` (default), `authenticated_subject`, `ip`,
//!   `model`, named headers, and ordered composites of those (ai#123 / ai#129). Values are hashed before storage.
//!   Missing dimensions reject by default and can `fallback` to the remaining dimensions (or the global bucket).
//!   CEL-expression keys remain deferred.
//! - **Configurable estimation (M3)**: implemented -- per-rule `estimation:` block with pluggable strategies (`fixed`,
//!   `max_tokens`, `input_plus_max_tokens`, `model_scaled`). See [`config::EstimationConfig`].
//! - **Multiple budgets per rule, soft-limit tiers**: the proposal allows several `token_budgets` (e.g. hourly + daily)
//!   and graduated tiers per rule; this milestone supports one budget per rule with graduated soft-limit tiers
//!   (`inject` action) and a hard deny at capacity (`deny` action) — see [`config::TierConfig`] and proposal S1.
//!   Per-rule `enforcement: hard|soft` (`ai#1241`) chooses whether an over-budget denial is a 429 or a forwarded
//!   annotation.
//! - **Observability (M7)**: implemented by `ai#883`: bounded Prometheus metrics, privacy-safe accounting records, and
//!   an optional request-scoped decision span when the `opentelemetry` feature is enabled.
//! - **Billing-grade metering (S3)**: still out of scope. Accounting records are best-effort operational audit data,
//!   not a durable billing ledger.
//! - **Trust boundary, non-inference traffic scoping**: this filter assumes request identity has already been resolved
//!   upstream (the proposal's own Non-Goals) and does not itself authenticate callers or exempt probes/health
//!   checks/malformed requests from a catch-all rule's reservation. Scope rules with explicit `match:` conditions, or
//!   place an identity/auth filter earlier in the pipeline. Tracked as follow-on integration work in `grid#101`.
//!
//! `X-RateLimit-*` headers are emitted on 429 rejection only, matching
//! the validated pattern on the source spike branch: computing
//! "remaining" for every successful response would need an extra read
//! on the Valkey path (doubling backend round-trips per request), so
//! both backends behave identically here rather than diverging by
//! backend.
//!
//! Token-type-aware accounting (M4) applies configurable per-type weights at
//! reconciliation (see [`weights`]). Cache read/write are partitioned out of
//! `token.input`; reasoning is nested in `token.output` on OpenAI/Anthropic and
//! additive on Google. Any remainder of `token.total` not covered by the typed
//! parents (Bedrock Converse hiding cache in `total`) is charged at the input
//! weight. Typed parents missing falls back to `token.total` at
//! weight 1.0; if that is missing too, the reservation estimate stands.
//! Admission still reserves the estimation/`reserved_tokens` cost unweighted.
//!
//! Depends on `token_count` running earlier in the response phase to
//! populate `token.*` in `filter_metadata`; if that metadata is
//! absent when the response completes, the reservation is left as
//! final rather than guessed at.

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    reason = "tests"
)]
pub(crate) mod tests;

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::panic, clippy::too_many_lines, reason = "tests")]
mod hierarchy_tests;

mod backend;
mod config;
mod keys;
mod ledger;
mod token_bucket_ledger;
mod valkey;
mod weights;

use std::{
    collections::{BTreeMap, HashSet},
    sync::Arc,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use async_trait::async_trait;
use bytes::Bytes;
use http::header::HeaderName;
use metrics::{counter, gauge};
use praxis_ai_apis::RecordAiMetadata as _;
use praxis_filter::{
    AuthenticatedIdentity, BodyAccess, BodyMode, FilterAction, FilterError, HttpFilter, HttpFilterContext, Rejection,
    TrustedHeaderMutation, parse_filter_config,
};

use self::{
    backend::{
        BackendError, BackendReserve, BackendSettlement, CleanupReport, InMemoryTokenBucketBackend,
        InMemoryTokenRateLimitBackend, ReconcileRequest, ReserveRequest, TokenRateLimitStateBackend,
    },
    config::{
        ActionType, BackendConfig, BackendKind, BackendOnFailure, DEFAULT_RESERVATION_TIMEOUT, EnforcementMode,
        EstimationConfig, EstimationStrategy, HierarchyIdentitySource, HierarchyLevel, HierarchyLevelConfig,
        HierarchySubjectSource, MatchConfig, OverQuotaConfig, RuleAlgorithm, RuleConfig, TierConfig,
        TokenRateLimitConfig,
    },
    keys::{CompiledKeySpec, KeyDecision, KeyInputs, compile_key_spec},
    ledger::{Budget, DenialReason, Ledger, LedgerConfig},
    token_bucket_ledger::{TokenBucketConfig, TokenBucketLedger},
    valkey::{
        ValkeyConnection, ValkeySlidingWindowBackend, ValkeySlidingWindowConfig, ValkeyTokenBucketBackend,
        ValkeyTokenBucketConfig,
    },
    weights::{TokenWeights, UsageCounts, weighted_cost},
};
#[cfg(feature = "token-quota-filter")]
use crate::token_quota::TokenQuotaResultStatus;

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Metadata key exposing this request's computed estimate for the rest of
/// the exchange. Settlement does not read it: every backend settles
/// against the estimate it stored with the reservation.
const META_ESTIMATE: &str = "token_rate_limit.estimate";

/// The budget key used by the backward-compatible global key mode.
pub(super) const FALLBACK_KEY: &str = "__fallback__";

/// Bound on distinct budget keys retained at once, per rule on every backend.
///
/// High-cardinality dimensions (header, IP, model, composites) can
/// create one entry per distinct resolved key. Operators can lower this
/// with `max_keys`. Mirrors the soft cap `rate_limit` uses for per-IP
/// entries.
pub(super) const MAX_KEYS: usize = 100_000;

/// Idle-key scan budget applied on each in-process admission.
///
/// Cleanup walks this many `DashMap` entries per request, including keys
/// that still have in-window usage, so a busy first entry cannot pin
/// the table at `max_keys`.
const CLEANUP_SCAN_LIMIT: usize = 32;

/// Default header consulted for the `model` key dimension and for
/// `model_scaled` estimation when the body has no `model` field.
pub(super) const DEFAULT_MODEL_HEADER: HeaderName = HeaderName::from_static("x-model");

/// Bound on a single budget key's length.
pub(super) const MAX_KEY_LENGTH: usize = 256;

/// Bound on reservations awaiting reconciliation across all keys: per rule
/// on the in-memory backends, per namespace and algorithm on Valkey.
const MAX_ACTIVE_RESERVATIONS: usize = 200_000;

/// Default request header for optional used-quota metadata on soft
/// over-quota annotation (`ai#1241`).
const DEFAULT_USED_QUOTA_HEADER: &str = "X-Token-Quota-Used";

/// Largest exact integer representable by Prometheus's f64 gauge values and
/// by the token bucket's f64 balance. The remaining-budget gauge saturates
/// here instead of wrapping or reporting backend-dependent precision loss.
const MAX_REPORTED_REMAINING: u64 = 9_007_199_254_740_991;

/// Maximum request body bytes buffered for body-dependent estimation
/// strategies. 2 MiB -- generous enough for the largest realistic
/// inference request body, small enough not to materially affect
/// memory pressure.
const MAX_ESTIMATION_BODY_BYTES: usize = 2_097_152;

/// Rate limit header: configured token budget.
///
/// Uses the `-Tokens` suffix per `ai#124`'s spec, distinct from the
/// existing `rate_limit` filter's unsuffixed `X-RateLimit-Limit`, to
/// avoid a header collision when both filters run in the same
/// pipeline.
const HEADER_RATELIMIT_LIMIT_TOKENS: &str = "X-RateLimit-Limit-Tokens";

/// Rate limit header: remaining tokens (always `0` -- only sent on 429).
const HEADER_RATELIMIT_REMAINING_TOKENS: &str = "X-RateLimit-Remaining-Tokens";

/// Rate limit header: seconds until another admission attempt may succeed.
const HEADER_RATELIMIT_RESET: &str = "X-RateLimit-Reset-Tokens";

/// Resolved, ready-to-use form of the filter-level `backend:` config:
/// either every rule uses in-process state, or every rule shares one
/// lazily connected Redis/Valkey transport (see [`ValkeyConnection`]'s doc
/// comment for why this is built once and `Clone`d, not once per rule).
enum BackendResource {
    /// Every rule gets its own explicitly selected in-process ledger.
    Memory,
    /// Every rule shares this one Redis/Valkey connection, differentiated by
    /// `namespace`/rule-name key hashing. Boxed: `ValkeyConnection` embeds
    /// a `redis::Client`/`ConnectionInfo`, large enough that an unboxed
    /// field here would size the whole enum (including the zero-data
    /// `Memory` variant) up to match it.
    Shared {
        /// Filter-shared Redis/Valkey connection, `Clone`d into each
        /// network-backed rule's own backend.
        connection: Box<ValkeyConnection>,
        /// Key namespace prefix, see [`BackendConfig::namespace`].
        namespace: String,
    },
}

/// Resolve the filter's `backend:` block into a [`BackendResource`], creating
/// one shared transport whose network connection/discovery remains lazy.
///
/// # Errors
///
/// Returns [`FilterError`] if a network backend has neither `url` nor
/// `sentinel`, or a topology value fails to parse/expand.
fn build_backend_resource(backend: &BackendConfig) -> Result<BackendResource, FilterError> {
    match backend.kind {
        BackendKind::Memory => Ok(BackendResource::Memory),
        BackendKind::Redis | BackendKind::Valkey => {
            let backend_name = match backend.kind {
                BackendKind::Redis | BackendKind::Valkey => "shared_kv",
                BackendKind::Memory => unreachable!("network backend name requested for memory"),
            };
            let namespace = backend
                .namespace
                .clone()
                .unwrap_or_else(|| "praxis:token_rate_limit".to_owned());
            let connection = Box::new(ValkeyConnection::from_backend_config(backend, backend_name)?);
            Ok(BackendResource::Shared { connection, namespace })
        },
    }
}

/// Build the configured state backend for a `sliding_window` rule
/// (in-process ledger, or a handle onto the filter's shared Valkey
/// connection).
///
/// # Errors
///
/// Returns [`FilterError`] if the ledger config is invalid.
#[expect(
    clippy::too_many_arguments,
    reason = "builder parameters are the distinct sliding-window accounting fields"
)]
fn build_sliding_window_backend(
    backend: &BackendResource,
    rule_name: &str,
    budgets: Vec<Budget>,
    reservation_timeout_ms: u64,
    max_keys: usize,
    accounting: &AccountingPolicy,
) -> Result<Arc<dyn TokenRateLimitStateBackend>, FilterError> {
    match backend {
        BackendResource::Memory => {
            let ledger = Ledger::new(LedgerConfig {
                budgets,
                reservation_timeout_ms,
                max_keys,
                max_key_length: MAX_KEY_LENGTH,
                max_active_reservations: MAX_ACTIVE_RESERVATIONS,
            })
            .map_err(|error| format!("token_rate_limit: rule '{rule_name}': {error}"))?;
            Ok(Arc::new(InMemoryTokenRateLimitBackend::new(ledger)))
        },
        BackendResource::Shared { connection, namespace } => build_sw_valkey_backend(
            rule_name,
            budgets,
            reservation_timeout_ms,
            max_keys,
            connection,
            namespace.as_str(),
            accounting,
        ),
    }
}

/// Validate and construct the Valkey sliding-window backend for one rule.
///
/// Separated from [`build_sliding_window_backend`] to keep both functions
/// within the line-count limit enforced by `clippy::too_many_lines`.
///
/// # Errors
///
/// Returns [`FilterError`] if `reservation_timeout_ms` exceeds the shortest
/// budget window, which would cause late settlements to miss their window.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors build_token_bucket_backend; parameters are all distinct and required"
)]
fn build_sw_valkey_backend(
    rule_name: &str,
    budgets: Vec<Budget>,
    reservation_timeout_ms: u64,
    max_keys: usize,
    valkey: &ValkeyConnection,
    namespace: &str,
    accounting: &AccountingPolicy,
) -> Result<Arc<dyn TokenRateLimitStateBackend>, FilterError> {
    let min_window_ms = budgets.iter().map(|b| b.window_ms).min().unwrap_or(0);
    if reservation_timeout_ms > min_window_ms {
        return Err(format!(
            "token_rate_limit: rule '{rule_name}': reservation_timeout ({reservation_timeout_ms} ms) \
             must not exceed the shortest window ({min_window_ms} ms) for the Valkey sliding_window backend"
        )
        .into());
    }
    Ok(Arc::new(ValkeySlidingWindowBackend::new(ValkeySlidingWindowConfig {
        valkey: valkey.clone(),
        namespace: namespace.to_owned(),
        rule: rule_name.to_owned(),
        budgets,
        reservation_timeout_ms,
        max_keys,
        max_active_reservations: MAX_ACTIVE_RESERVATIONS,
        accounting: accounting.clone(),
    })))
}

/// Build the configured state backend for a `token_bucket` rule
/// (in-process ledger, or a handle onto the filter's shared Valkey
/// connection).
///
/// # Errors
///
/// Returns [`FilterError`] if the ledger config is invalid.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors sliding-window builder; bounds stay explicit rather than a throwaway struct"
)]
fn build_token_bucket_backend(
    backend: &BackendResource,
    rule_name: &str,
    capacity: u64,
    refill_rate: f64,
    reservation_timeout_ms: u64,
    max_keys: usize,
    accounting: &AccountingPolicy,
) -> Result<Arc<dyn TokenRateLimitStateBackend>, FilterError> {
    match backend {
        BackendResource::Memory => {
            let ledger = TokenBucketLedger::new(TokenBucketConfig {
                capacity,
                refill_rate,
                reservation_timeout_ms,
                max_keys,
                max_key_length: MAX_KEY_LENGTH,
                max_active_reservations: MAX_ACTIVE_RESERVATIONS,
            })
            .map_err(|error| format!("token_rate_limit: rule '{rule_name}': {error}"))?;
            Ok(Arc::new(InMemoryTokenBucketBackend::new(ledger)))
        },
        BackendResource::Shared { connection, namespace } => {
            Ok(Arc::new(ValkeyTokenBucketBackend::new(ValkeyTokenBucketConfig {
                valkey: (**connection).clone(),
                namespace: namespace.clone(),
                rule: rule_name.to_owned(),
                capacity,
                refill_rate,
                reservation_timeout_ms,
                max_keys,
                max_active_reservations: MAX_ACTIVE_RESERVATIONS,
                accounting: accounting.clone(),
            })?))
        },
    }
}

// -----------------------------------------------------------------------------
// Estimation
// -----------------------------------------------------------------------------

/// Minimal serde struct for probing request-body fields needed by
/// body-dependent estimation strategies, without deserializing the
/// entire request payload.
#[derive(serde::Deserialize)]
pub(super) struct BodyProbe {
    /// OpenAI-style `max_tokens` field (preferred over `max_completion_tokens`).
    pub(super) max_tokens: Option<u64>,
    /// OpenAI-style `max_completion_tokens` fallback field.
    pub(super) max_completion_tokens: Option<u64>,
    /// Model identifier, used by `model_scaled` strategy and M5 model keys.
    pub(super) model: Option<String>,
}

// -----------------------------------------------------------------------------
// Hierarchy
// -----------------------------------------------------------------------------

/// How a hierarchy level resolves the request identity key.
enum CompiledHierarchyIdentity {
    /// Read from a request header (org/team levels).
    Header(HeaderName),
    /// Read from the `AuthenticatedIdentity` extension (user level).
    AuthenticatedSubject,
}

/// One compiled hierarchy level, ready for admission.
struct CompiledHierarchyLevel {
    /// This level's own admission state backend.
    backend: Arc<dyn TokenRateLimitStateBackend>,
    /// How to resolve the request identity for this level.
    identity: CompiledHierarchyIdentity,
    /// Human-readable name for logging (e.g. "org", "team", "user").
    name: &'static str,
    /// Prometheus `rule` label. Chosen once at config load.
    metric_rule: &'static str,
}

/// Label string for a hierarchy level.
fn hierarchy_level_name(level: HierarchyLevel) -> &'static str {
    match level {
        HierarchyLevel::Org => "org",
        HierarchyLevel::Team => "team",
        HierarchyLevel::User => "user",
    }
}

/// Validate and compile the hierarchy config into ready-to-use levels.
///
/// Enforces: exactly 3 levels, in `[org, team, user]` order, no
/// duplicates. Org/team must have `identity_header`; user must have
/// `identity: authenticated_subject`.
fn compile_hierarchy(
    levels: &[HierarchyLevelConfig],
    backend_resource: &BackendResource,
    max_keys: usize,
    key_fingerprint: &str,
) -> Result<Vec<CompiledHierarchyLevel>, FilterError> {
    let expected = [HierarchyLevel::Org, HierarchyLevel::Team, HierarchyLevel::User];

    if levels.len() != 3 {
        return Err(format!(
            "token_rate_limit: hierarchy must have exactly 3 levels (org, team, user), got {}",
            levels.len()
        )
        .into());
    }

    validate_hierarchy_order(levels, &expected)?;

    let mut compiled = Vec::with_capacity(3);
    for level_cfg in levels {
        compiled.push(compile_hierarchy_level(
            level_cfg,
            backend_resource,
            max_keys,
            key_fingerprint,
        )?);
    }
    Ok(compiled)
}

/// Verify the hierarchy levels appear in the required order.
fn validate_hierarchy_order(levels: &[HierarchyLevelConfig], expected: &[HierarchyLevel]) -> Result<(), FilterError> {
    for (i, (level_cfg, expected_level)) in levels.iter().zip(expected.iter()).enumerate() {
        if level_cfg.level != *expected_level {
            return Err(format!(
                "token_rate_limit: hierarchy level {i} must be {}, got {}",
                hierarchy_level_name(*expected_level),
                hierarchy_level_name(level_cfg.level),
            )
            .into());
        }
    }
    Ok(())
}

/// Accounting marker for one hierarchy level.
///
/// The matched rule supplies the token count. This records the shared key
/// policy so a replica with a different key spec cannot reuse the level's
/// Valkey state. The level does not estimate or apply token-type weights.
fn hierarchy_accounting_policy(key_fingerprint: &str) -> AccountingPolicy {
    AccountingPolicy {
        estimation: CompiledEstimation::Fixed { estimate: 1 },
        weights: TokenWeights::UNITY,
        key_fingerprint: key_fingerprint.to_owned(),
    }
}

/// Compile one hierarchy level config into a [`CompiledHierarchyLevel`].
fn compile_hierarchy_level(
    level_cfg: &HierarchyLevelConfig,
    backend_resource: &BackendResource,
    max_keys: usize,
    key_fingerprint: &str,
) -> Result<CompiledHierarchyLevel, FilterError> {
    let level_name = hierarchy_level_name(level_cfg.level);
    let rule_name = format!("hierarchy:{level_name}");
    let capacity = level_cfg.algorithm.capacity();
    validate_capacity_safe_integer_bound(&rule_name, capacity)?;

    let reservation_timeout_ms = parse_duration_ms(
        level_cfg
            .reservation_timeout
            .as_deref()
            .unwrap_or(DEFAULT_RESERVATION_TIMEOUT),
    )?;

    let accounting = hierarchy_accounting_policy(key_fingerprint);
    let backend_impl = build_rule_backend(
        &level_cfg.algorithm,
        backend_resource,
        &rule_name,
        reservation_timeout_ms,
        max_keys,
        &accounting,
    )?;
    let identity = compile_hierarchy_identity(level_cfg, level_name)?;

    Ok(CompiledHierarchyLevel {
        backend: backend_impl,
        identity,
        name: level_name,
        metric_rule: hierarchy_metric_rule(level_name),
    })
}

/// Require a catch-all rule and an estimate that cannot be absent.
///
/// Hierarchy budgets run on the matched rule's estimate. A rule list with
/// no catch-all, or a body strategy with no `fallback_estimate`, would let
/// a request skip org, team, and user. Those configs are rejected here.
fn validate_hierarchy_applies_to_every_request(rules: &[RuleConfig]) -> Result<(), FilterError> {
    for rule in rules {
        if matches!(
            rule.name.as_str(),
            "hierarchy:org" | "hierarchy:team" | "hierarchy:user"
        ) {
            return Err(format!("token_rate_limit: rule name '{}' is reserved for hierarchy", rule.name).into());
        }
    }
    if !rules.iter().any(|rule| rule.r#match.is_none()) {
        return Err(
            "token_rate_limit: hierarchy requires a catch-all rule with no match, so every request is checked".into(),
        );
    }
    for rule in rules {
        let estimate_always_present = rule.reserved_tokens.is_some()
            || rule
                .estimation
                .as_ref()
                .is_some_and(|estimation| estimation.fallback_estimate.is_some_and(|estimate| estimate > 0));
        if !estimate_always_present {
            return Err(format!(
                "token_rate_limit: hierarchy requires rule '{}' to set reserved_tokens or estimation.fallback_estimate > 0",
                rule.name
            )
            .into());
        }
    }
    Ok(())
}

/// A fixed rule estimate that is larger than a hierarchy level can never
/// be admitted. Reject that at load time instead of 429ing every request.
fn validate_rule_estimates_fit_hierarchy(
    rules: &[RuleConfig],
    levels: &[HierarchyLevelConfig],
) -> Result<(), FilterError> {
    for rule in rules {
        let Some(estimate) = fixed_rule_estimate(rule) else {
            continue;
        };
        for level in levels {
            let capacity = level.algorithm.capacity();
            if estimate > capacity {
                return Err(format!(
                    "token_rate_limit: rule '{}': estimate {estimate} exceeds hierarchy {} capacity {capacity}",
                    rule.name,
                    hierarchy_level_name(level.level),
                )
                .into());
            }
        }
    }
    Ok(())
}

/// The estimate a rule charges on every request.
///
/// Body strategies can be smaller than their fallback, so only
/// `reserved_tokens` and `strategy: fixed` are known at load time.
/// A fixed strategy includes its multiplier, matching admission.
fn fixed_rule_estimate(rule: &RuleConfig) -> Option<u64> {
    if let Some(reserved) = rule.reserved_tokens {
        return Some(reserved);
    }
    let estimation = rule.estimation.as_ref()?;
    match estimation.strategy {
        EstimationStrategy::Fixed => estimation.fallback_estimate.map(|raw| {
            let multiplier = estimation.multiplier.unwrap_or(1.0);
            if multiplier.is_finite() && multiplier > 0.0 {
                apply_multiplier(raw, multiplier)
            } else {
                raw
            }
        }),
        _ => None,
    }
}

/// Resolve the identity source for one hierarchy level.
fn compile_hierarchy_identity(
    level_cfg: &HierarchyLevelConfig,
    level_name: &str,
) -> Result<CompiledHierarchyIdentity, FilterError> {
    match (level_cfg.level, &level_cfg.identity) {
        (HierarchyLevel::Org | HierarchyLevel::Team, HierarchyIdentitySource::IdentityHeader(header)) => {
            let header_name = HeaderName::try_from(header).map_err(|e| {
                FilterError::from(format!(
                    "token_rate_limit: hierarchy {level_name}: invalid identity_header '{header}': {e}"
                ))
            })?;
            Ok(CompiledHierarchyIdentity::Header(header_name))
        },
        (HierarchyLevel::Org | HierarchyLevel::Team, HierarchyIdentitySource::Identity(_)) => {
            Err(format!("token_rate_limit: hierarchy {level_name} level requires identity_header").into())
        },
        (HierarchyLevel::User, HierarchyIdentitySource::Identity(HierarchySubjectSource::AuthenticatedSubject)) => {
            Ok(CompiledHierarchyIdentity::AuthenticatedSubject)
        },
        (HierarchyLevel::User, HierarchyIdentitySource::IdentityHeader(_)) => {
            Err("token_rate_limit: hierarchy user level requires identity: authenticated_subject".into())
        },
    }
}

/// Build a non-identifying backend key for a hierarchy level + header value.
fn hierarchy_bucket_key(level_name: &str, header_value: &str) -> String {
    keys::opaque_part(level_name, header_value.as_bytes())
}

/// Resolve all three hierarchy identity keys upfront.
///
/// Returns the level name whose identity is missing. Blank org and team
/// headers are missing. The caller returns 401 and charges nothing.
fn resolve_hierarchy_keys(
    hierarchy: &[CompiledHierarchyLevel],
    ctx: &HttpFilterContext<'_>,
) -> Result<Vec<String>, &'static str> {
    let mut keys = Vec::with_capacity(hierarchy.len());
    for level in hierarchy {
        let key = match &level.identity {
            CompiledHierarchyIdentity::Header(header_name) => {
                let Some(value) = keys::header_value(&ctx.request.headers, header_name) else {
                    return Err(level.name);
                };
                hierarchy_bucket_key(level.name, value)
            },
            CompiledHierarchyIdentity::AuthenticatedSubject => {
                let Some(identity) = ctx.extensions.get::<AuthenticatedIdentity>() else {
                    return Err(level.name);
                };
                keys::opaque_part("subject", identity.subject_id().as_bytes())
            },
        };
        keys.push(key);
    }
    Ok(keys)
}

/// Prometheus `rule` label for one hierarchy level.
fn hierarchy_metric_rule(level_name: &str) -> &'static str {
    match level_name {
        "org" => "hierarchy:org",
        "team" => "hierarchy:team",
        _ => "hierarchy:user",
    }
}

/// Reserve hierarchy levels in order (org → team → user). On denial at
/// level N, reconcile levels 0..N with `actual=Some(0)` (full refund).
///
/// Returns `Ok(stashed)` on success — a list of `(reservation_id, key)`
/// per level — or `Err(action)` with the 429 rejection.
#[expect(
    clippy::too_many_arguments,
    reason = "hierarchy admission carries policy, keys, estimate, and request context"
)]
async fn admit_hierarchy(
    hierarchy: &[CompiledHierarchyLevel],
    keys: &[String],
    estimate: u64,
    now_ms: u64,
    ctx: &mut HttpFilterContext<'_>,
    on_failure: BackendOnFailure,
) -> Result<Option<Vec<(u64, String)>>, FilterAction> {
    let mut stashed: Vec<(u64, String)> = Vec::with_capacity(hierarchy.len());

    for (level, key) in hierarchy.iter().zip(keys.iter()) {
        match reserve_hierarchy_level(ctx, level, key, estimate, now_ms, on_failure).await {
            Ok(Some(reserved)) => stashed.push(reserved),
            Ok(None) => {
                rollback_hierarchy_sync(hierarchy, &stashed, now_ms);
                return Ok(None);
            },
            Err(action) => {
                rollback_hierarchy_sync(hierarchy, &stashed, now_ms);
                return Err(action);
            },
        }
    }

    Ok(Some(stashed))
}

/// Reserve one hierarchy level. The caller refunds earlier levels on `Err`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "one hierarchy level owns reserve result classification and fail-open telemetry"
)]
async fn reserve_hierarchy_level(
    ctx: &mut HttpFilterContext<'_>,
    level: &CompiledHierarchyLevel,
    key: &str,
    estimate: u64,
    now_ms: u64,
    on_failure: BackendOnFailure,
) -> Result<Option<(u64, String)>, FilterAction> {
    let outcome = level
        .backend
        .reserve(ReserveRequest {
            key: key.to_owned(),
            estimate,
            now_ms,
        })
        .await;
    match outcome {
        Ok(BackendReserve::Admitted { reservation_id, .. }) => {
            record_state_metrics(level.metric_rule, level.backend.as_ref());
            Ok(Some((reservation_id, key.to_owned())))
        },
        Ok(BackendReserve::Denied {
            retry_after_ms, reason, ..
        }) => Err(hierarchy_denied_action(ctx, level, estimate, retry_after_ms, reason)),
        Err(error) => {
            if let BackendOnFailure::Open = on_failure
                && let Some(outcome) = fail_open_outcome(&error)
            {
                record_hierarchy_fail_open(level, estimate, outcome, &error);
                record_named_admission_span(
                    ctx,
                    level.metric_rule,
                    level.backend.algorithm_name(),
                    estimate,
                    outcome,
                );
                return Ok(None);
            }
            Err(hierarchy_backend_error(ctx, level, estimate, &error))
        },
    }
}

/// Build the 429 rejection for a denied hierarchy level.
fn hierarchy_denied_action(
    ctx: &mut HttpFilterContext<'_>,
    level: &CompiledHierarchyLevel,
    estimate: u64,
    retry_after_ms: u64,
    reason: DenialReason,
) -> FilterAction {
    tracing::info!(
        level = level.name,
        ?reason,
        "token_rate_limit: hierarchy denied, returning 429"
    );
    record_request_metric(level.metric_rule, "denied");
    record_state_metrics(level.metric_rule, level.backend.as_ref());
    record_hierarchy_denial_accounting(level, estimate, reason);
    record_named_admission_span(
        ctx,
        level.metric_rule,
        level.backend.algorithm_name(),
        estimate,
        "denied",
    );
    let retry_secs = retry_after_ms.saturating_add(999) / 1000;
    let retry_secs = retry_secs.max(1);
    FilterAction::Reject(
        Rejection::status(429)
            .with_header("Retry-After", retry_secs.to_string())
            .with_header(HEADER_RATELIMIT_LIMIT_TOKENS, level.backend.limit().to_string())
            .with_header(HEADER_RATELIMIT_REMAINING_TOKENS, "0")
            .with_header(HEADER_RATELIMIT_RESET, retry_secs.to_string()),
    )
}

/// Record a hierarchy backend failure and reject with 503.
fn hierarchy_backend_error(
    ctx: &mut HttpFilterContext<'_>,
    level: &CompiledHierarchyLevel,
    estimate: u64,
    error: &BackendError,
) -> FilterAction {
    record_backend_error_metric(level.metric_rule, level.backend.backend_name(), error);
    record_named_admission_span(
        ctx,
        level.metric_rule,
        level.backend.algorithm_name(),
        estimate,
        "error",
    );
    tracing::error!(%error, level = level.name, "token_rate_limit: hierarchy backend error");
    FilterAction::Reject(Rejection::status(503))
}

/// A missing org, team, or user identity is 401 and charges nothing.
fn reject_missing_hierarchy_identity(
    ctx: &mut HttpFilterContext<'_>,
    hierarchy: &[CompiledHierarchyLevel],
    level_name: &'static str,
    estimate: u64,
) -> FilterAction {
    let metric_rule = hierarchy_metric_rule(level_name);
    let algorithm = hierarchy
        .iter()
        .find(|level| level.name == level_name)
        .map_or("sliding_window", |level| level.backend.algorithm_name());
    tracing::info!(
        level = level_name,
        "token_rate_limit: hierarchy identity missing, returning 401"
    );
    record_unauthenticated_metric(metric_rule);
    record_named_admission_span(ctx, metric_rule, algorithm, estimate, "unauthenticated");
    FilterAction::Reject(Rejection::status(401))
}

/// Rollback previously admitted hierarchy levels by reconciling with
/// `actual=Some(0)` (full refund of the estimate).
fn rollback_hierarchy_sync(hierarchy: &[CompiledHierarchyLevel], stashed: &[(u64, String)], now_ms: u64) {
    for (level, (reservation_id, key)) in hierarchy.iter().zip(stashed.iter()) {
        let request = ReconcileRequest {
            key: key.clone(),
            reservation_id: *reservation_id,
            actual: Some(0),
            now_ms,
        };
        if let Some(settlement) = level.backend.reconcile_sync(&request) {
            record_hierarchy_settlement(level, &settlement);
        } else if let Err(e) = level.backend.enqueue_reconcile(request) {
            record_backend_error_metric(level.metric_rule, level.backend.backend_name(), &e);
            tracing::error!(%e, level = level.name, "token_rate_limit: failed to enqueue hierarchy rollback");
        }
    }
}

/// Reconcile all admitted hierarchy levels with the same actual usage.
fn reconcile_hierarchy(
    hierarchy: &[CompiledHierarchyLevel],
    held: Vec<(u64, String)>,
    actual: Option<u64>,
    now_ms: u64,
) {
    for (level, (reservation_id, key)) in hierarchy.iter().zip(held) {
        let request = ReconcileRequest {
            key,
            reservation_id,
            actual,
            now_ms,
        };
        if let Some(settlement) = level.backend.reconcile_sync(&request) {
            record_hierarchy_settlement(level, &settlement);
        } else if let Err(e) = level.backend.enqueue_reconcile(request) {
            record_backend_error_metric(level.metric_rule, level.backend.backend_name(), &e);
            tracing::error!(%e, level = level.name, "token_rate_limit: hierarchy reconciliation enqueue failed");
        }
    }
}

/// Record request and reserved-token metrics for one hierarchy level.
///
/// Called only after every level in the admission has accepted, so a
/// rolled-back hold is not counted as admitted.
fn record_hierarchy_admission(level: &CompiledHierarchyLevel, estimate: u64) {
    record_request_metric(level.metric_rule, "admitted");
    record_reserved_metric(level.metric_rule, estimate);
}

/// Record an accounting log entry for a hierarchy denial.
///
/// `level` stays `org`, `team`, or `user`. `rule` uses the same
/// `hierarchy:{level}` label as the metrics. `outcome` uses the
/// filter's existing denial vocabulary.
fn record_hierarchy_denial_accounting(level: &CompiledHierarchyLevel, estimate: u64, reason: DenialReason) {
    tracing::info!(
        target: "praxis_ai::token_rate_limit::accounting",
        phase = "admission",
        rule = level.metric_rule,
        level = level.name,
        algorithm = level.backend.algorithm_name(),
        backend = level.backend.backend_name(),
        result = "denied",
        estimate,
        outcome = denial_reason_outcome(reason),
        "token rate limit hierarchy accounting"
    );
}

/// Compiled, ready-to-use estimation strategy for one rule.
///
/// Built once at filter construction from the deserialized
/// [`EstimationConfig`]; all per-request math runs against this
/// pre-validated form.
#[derive(Clone)]
enum CompiledEstimation {
    /// Constant per request (the legacy `reserved_tokens` path, plus
    /// the `estimation: { strategy: fixed }` equivalent).
    Fixed {
        /// Pre-computed token estimate (already incorporates any multiplier).
        estimate: u64,
    },

    /// From request body `max_tokens` (or `max_completion_tokens`).
    MaxTokens {
        /// Fallback when body has no `max_tokens`/`max_completion_tokens`.
        fallback_estimate: Option<u64>,
        /// Safety-margin multiplier applied to the extracted value.
        multiplier: f64,
    },

    /// Content-Length-based input estimate plus `max_tokens` from body.
    InputPlusMaxTokens {
        /// Fallback for the output portion when `max_tokens` is absent.
        fallback_estimate: Option<u64>,
        /// Safety-margin multiplier applied to the total.
        multiplier: f64,
        /// Approximate bytes-per-token ratio for input estimation.
        bytes_per_token: f64,
    },

    /// `max_tokens` scaled by a per-model multiplier.
    ModelScaled {
        /// Fallback when body has no `max_tokens`/`max_completion_tokens`.
        fallback_estimate: Option<u64>,
        /// Per-model multiplier overrides.
        model_multipliers: BTreeMap<String, f64>,
        /// Multiplier for models not in `model_multipliers`.
        default_multiplier: f64,
    },
}

impl CompiledEstimation {
    /// Whether this strategy requires access to the request body.
    fn needs_body(&self) -> bool {
        !matches!(self, Self::Fixed { .. })
    }

    /// Compute the token estimate for a single request.
    ///
    /// Returns `None` when the strategy cannot extract the needed
    /// value (e.g. `max_tokens` absent from the body) and no
    /// `fallback_estimate` is configured -- the caller should admit
    /// without a reservation in that case.
    fn estimate(&self, headers: &http::HeaderMap, body_probe: Option<&BodyProbe>) -> Option<u64> {
        match self {
            Self::Fixed { estimate } => Some(*estimate),
            Self::MaxTokens {
                fallback_estimate,
                multiplier,
            } => {
                let raw = extract_max_tokens(body_probe, *fallback_estimate)?;
                Some(apply_multiplier(raw, *multiplier))
            },
            Self::InputPlusMaxTokens {
                fallback_estimate,
                multiplier,
                bytes_per_token,
            } => {
                let input = content_length_tokens(headers, *bytes_per_token);
                let output = extract_max_tokens(body_probe, *fallback_estimate)?;
                Some(apply_multiplier(input.saturating_add(output), *multiplier))
            },
            Self::ModelScaled {
                fallback_estimate,
                model_multipliers,
                default_multiplier,
            } => {
                let raw = extract_max_tokens(body_probe, *fallback_estimate)?;
                let model_mult = resolve_model_multiplier(body_probe, headers, model_multipliers, *default_multiplier);
                Some(apply_multiplier(raw, model_mult))
            },
        }
    }
}

/// Stable policy inputs that affect shared Valkey reservations and
/// reconciliation. Request-derived values, such as an individual request's
/// `max_tokens`, remain outside this configuration object.
#[derive(Clone)]
struct AccountingPolicy {
    /// Compiled request-estimation strategy.
    estimation: CompiledEstimation,
    /// Effective token-type reconciliation weights.
    weights: TokenWeights,
    /// Stable digest of the filter-wide budget-key policy.
    key_fingerprint: String,
}

/// Source of the final response-phase reconciliation charge.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReconciliationSource {
    /// Preserve the legacy filter/rule token-weight calculation.
    LegacyWeights,
    /// Consume the shared PPE token-quota result.
    SharedQuota,
}

/// Extract `max_tokens` (preferred) or `max_completion_tokens` from a
/// body probe, falling back to `fallback` if neither is present.
fn extract_max_tokens(body_probe: Option<&BodyProbe>, fallback: Option<u64>) -> Option<u64> {
    // `max_tokens` wins over `max_completion_tokens`, including when it
    // is zero. A non-positive count uses `fallback` when one is set.
    // With no fallback the zero is kept. Dropping it would admit the
    // request with no reservation, so response usage would never be
    // charged. A zero estimate is rejected by the ledger.
    let raw = body_probe.and_then(|bp| bp.max_tokens.or(bp.max_completion_tokens));
    positive_token_count(raw).or(fallback).or(raw)
}

/// `Some(0)` is not a usable token count.
fn positive_token_count(value: Option<u64>) -> Option<u64> {
    value.filter(|count| *count > 0)
}

/// Apply a safety-margin `multiplier` to a raw token count, rounding up.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "token estimates are bounded by config-validated capacity (u64-safe)"
)]
fn apply_multiplier(raw: u64, multiplier: f64) -> u64 {
    ((raw as f64) * multiplier).ceil() as u64
}

/// Estimate input tokens from `Content-Length` and `bytes_per_token`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "token estimates are bounded by config-validated capacity (u64-safe)"
)]
fn content_length_tokens(headers: &http::HeaderMap, bytes_per_token: f64) -> u64 {
    let content_length = headers
        .get(http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    (content_length as f64 / bytes_per_token).ceil() as u64
}

/// Resolve the model multiplier: body `model` field preferred, then
/// [`DEFAULT_MODEL_HEADER`], then `default_multiplier`.
fn resolve_model_multiplier(
    body_probe: Option<&BodyProbe>,
    headers: &http::HeaderMap,
    model_multipliers: &BTreeMap<String, f64>,
    default_multiplier: f64,
) -> f64 {
    let model_name = body_probe
        .and_then(|bp| bp.model.as_deref())
        .or_else(|| headers.get(&DEFAULT_MODEL_HEADER).and_then(|v| v.to_str().ok()));
    model_name
        .and_then(|name| model_multipliers.get(name))
        .copied()
        .unwrap_or(default_multiplier)
}

// -----------------------------------------------------------------------------
// CompiledRule
// -----------------------------------------------------------------------------

/// One `rules:` entry, fully resolved: its match condition (if any),
/// backend, estimation, and graduated enforcement tiers (S1).
struct CompiledRule {
    /// Human-readable identifier, used in metrics labels and error
    /// messages, and folded into Valkey key namespacing.
    name: String,

    /// Static header-value match condition. `None` matches every
    /// request unconditionally (a catch-all rule).
    matcher: Option<HeaderMatchers>,

    /// This rule's own admission state: in-process, or shared via
    /// Valkey; sliding-window or token-bucket.
    backend: Arc<dyn TokenRateLimitStateBackend>,

    /// Compiled estimation strategy for this rule.
    estimation: CompiledEstimation,

    /// Resolved per-type weights for this rule (filter defaults overlaid
    /// with the rule's `weights:`). Applied only at reconciliation.
    weights: TokenWeights,

    /// Graduated enforcement tiers (proposal S1), sorted by ascending
    /// capacity. The last tier may be a `deny` tier (matching the
    /// algorithm's capacity). When empty, the rule has a single implicit
    /// deny at the algorithm's capacity (the pre-S1 default).
    tiers: Vec<CompiledTier>,

    /// Unique header names stripped from inbound requests on every
    /// admission (and on soft over-quota): S1 inject-tier names
    /// plus configured `over_quota` annotation names, so clients cannot
    /// spoof tier or over-quota signals. `within_quota` names are stripped
    /// filter-wide because a different rule may match the request.
    inject_header_names: Vec<HeaderName>,

    /// Hard 429 vs soft annotate when the algorithm
    /// denies a reservation for budget exhaustion (`ai#1241`).
    enforcement: EnforcementMode,

    /// Headers set on an admitted reservation. Empty means no within-quota annotation.
    within_quota: Vec<(HeaderName, http::HeaderValue)>,

    /// Soft over-quota request annotation, when configured.
    over_quota: Option<CompiledOverQuota>,
}

/// Pre-validated over-quota annotation for soft enforcement.
struct CompiledOverQuota {
    /// Static headers injected on the upstream request.
    headers: Vec<(HeaderName, http::HeaderValue)>,
    /// Unique header names to strip before injecting (static + optional
    /// remaining/used names).
    strip_names: Vec<HeaderName>,
    /// When set, inject this header with the backend remaining balance.
    remaining_header: Option<HeaderName>,
    /// When set, inject this header with `limit - remaining`.
    used_header: Option<HeaderName>,
}

/// One graduated enforcement tier, resolved at config time.
struct CompiledTier {
    /// Usage threshold at which this tier activates.
    capacity: u64,
    /// What happens when usage crosses this threshold.
    action: CompiledAction,
}

/// Pre-validated action for one tier.
enum CompiledAction {
    /// Continue the request with these headers injected upstream.
    Inject {
        /// Header name-value pairs to set on the upstream request.
        headers: Vec<(HeaderName, http::HeaderValue)>,
    },
    /// Hard-reject with 429 (identical to the existing M6 behavior).
    Deny,
}

impl CompiledRule {
    /// Whether `headers` satisfies this rule's match condition (or the
    /// rule is a catch-all with no condition at all).
    fn matches(&self, headers: &http::HeaderMap) -> bool {
        self.matcher.as_deref().is_none_or(|conditions| {
            conditions
                .iter()
                .all(|(name, value)| headers.get(name).and_then(|v| v.to_str().ok()) == Some(value.as_str()))
        })
    }
}

/// Validate a rule's `capacity`/`reserved_tokens` bounds and resolve its
/// `reservation_timeout` string to milliseconds.
///
/// # Errors
///
/// Returns [`FilterError`] if `capacity` is zero, exceeds the
/// `f64` safe-integer bound, `reserved_tokens` is zero or exceeds
/// `capacity`, or `reservation_timeout` isn't a valid duration.
fn validate_rule_bounds(rule: &RuleConfig, capacity: u64) -> Result<u64, FilterError> {
    validate_capacity_safe_integer_bound(&rule.name, capacity)?;
    if let Some(reserved) = rule.reserved_tokens {
        if reserved == 0 {
            return Err(format!(
                "token_rate_limit: rule '{}': reserved_tokens must be greater than 0",
                rule.name
            )
            .into());
        }
        if reserved > capacity {
            return Err(format!(
                "token_rate_limit: rule '{}': reserved_tokens must not exceed capacity",
                rule.name
            )
            .into());
        }
    }
    parse_duration_ms(
        rule.reservation_timeout
            .as_deref()
            .unwrap_or(DEFAULT_RESERVATION_TIMEOUT),
    )
}

/// Reject a zero `capacity`, or one beyond the `f64` safe-integer
/// bound.
///
/// `token_bucket_ledger` re-checks this same bound on its own
/// construction path (see `MAX_F64_SAFE_INTEGER`'s doc comment), but
/// `ledger` (`sliding_window`) has no such gate downstream -- checking
/// it here, before either algorithm's backend is built, closes that
/// gap for both.
fn validate_capacity_safe_integer_bound(rule_name: &str, capacity: u64) -> Result<(), FilterError> {
    if capacity == 0 {
        return Err(format!("token_rate_limit: rule '{rule_name}': capacity must be greater than 0").into());
    }
    if capacity > token_bucket_ledger::MAX_F64_SAFE_INTEGER {
        return Err(format!(
            "token_rate_limit: rule '{rule_name}': capacity must not exceed {} (2^53)",
            token_bucket_ledger::MAX_F64_SAFE_INTEGER
        )
        .into());
    }
    Ok(())
}

/// A compiled `match: {headers: ...}` condition: an ordered list of
/// header-name/expected-value pairs that must all match (see
/// [`CompiledRule::matches`]).
type HeaderMatchers = Vec<(HeaderName, String)>;

/// Parse a rule's optional `match: {headers: ...}` block into concrete
/// [`HeaderName`]s, validating each header name along the way.
///
/// # Errors
///
/// Returns [`FilterError`] if any header name is invalid.
fn compile_matcher(rule_name: &str, r#match: Option<MatchConfig>) -> Result<Option<HeaderMatchers>, FilterError> {
    r#match
        .map(|m| {
            m.headers
                .into_iter()
                .map(|(name, value)| {
                    HeaderName::try_from(name.as_str())
                        .map(|header_name| (header_name, value))
                        .map_err(|error| {
                            FilterError::from(format!(
                                "token_rate_limit: rule '{rule_name}': invalid match header '{name}': {error}"
                            ))
                        })
                })
                .collect::<Result<Vec<_>, FilterError>>()
        })
        .transpose()
}

/// Build this rule's state backend per its chosen `algorithm:` variant.
///
/// # Errors
///
/// See [`build_sliding_window_backend`]/[`build_token_bucket_backend`].
#[expect(
    clippy::too_many_arguments,
    reason = "builder parameters are the distinct rule and accounting inputs"
)]
fn build_rule_backend(
    algorithm: &RuleAlgorithm,
    backend: &BackendResource,
    rule_name: &str,
    reservation_timeout_ms: u64,
    max_keys: usize,
    accounting: &AccountingPolicy,
) -> Result<Arc<dyn TokenRateLimitStateBackend>, FilterError> {
    match algorithm {
        RuleAlgorithm::SlidingWindow { window, capacity } => {
            let window_ms = parse_duration_ms(window)?;
            let budgets = vec![Budget {
                window_ms,
                capacity: *capacity,
            }];
            build_sliding_window_backend(
                backend,
                rule_name,
                budgets,
                reservation_timeout_ms,
                max_keys,
                accounting,
            )
        },
        RuleAlgorithm::TokenBucket { capacity, refill_rate } => build_token_bucket_backend(
            backend,
            rule_name,
            *capacity,
            *refill_rate,
            reservation_timeout_ms,
            max_keys,
            accounting,
        ),
    }
}

/// Validate and compile the estimation configuration for one rule,
/// enforcing mutual exclusion between `reserved_tokens` and `estimation`.
fn compile_estimation(
    rule_name: &str,
    reserved_tokens: Option<u64>,
    estimation: Option<EstimationConfig>,
    capacity: u64,
) -> Result<CompiledEstimation, FilterError> {
    if reserved_tokens.is_some() && estimation.is_some() {
        return Err(format!(
            "token_rate_limit: rule '{rule_name}': cannot specify both reserved_tokens and estimation"
        )
        .into());
    }
    if let Some(est) = estimation {
        compile_estimation_config(rule_name, est, capacity)
    } else if let Some(reserved) = reserved_tokens {
        Ok(CompiledEstimation::Fixed { estimate: reserved })
    } else {
        Err(format!("token_rate_limit: rule '{rule_name}': must have either reserved_tokens or estimation").into())
    }
}

/// Compile a deserialized [`EstimationConfig`] into a [`CompiledEstimation`],
/// validating all strategy-specific invariants.
fn compile_estimation_config(
    rule_name: &str,
    est: EstimationConfig,
    capacity: u64,
) -> Result<CompiledEstimation, FilterError> {
    let multiplier = est.multiplier.unwrap_or(1.0);
    validate_positive_finite(rule_name, "estimation.multiplier", multiplier)?;
    match est.strategy {
        EstimationStrategy::Fixed => compile_fixed_estimation(rule_name, &est, multiplier, capacity),
        EstimationStrategy::MaxTokens => compile_max_tokens_estimation(rule_name, &est, multiplier, capacity),
        EstimationStrategy::InputPlusMaxTokens => compile_input_plus_estimation(rule_name, &est, multiplier, capacity),
        EstimationStrategy::ModelScaled => compile_model_scaled_estimation(rule_name, est, multiplier, capacity),
    }
}

/// Compile a `fixed` estimation strategy.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "token estimates are bounded by config-validated capacity (u64-safe)"
)]
fn compile_fixed_estimation(
    rule_name: &str,
    est: &EstimationConfig,
    multiplier: f64,
    capacity: u64,
) -> Result<CompiledEstimation, FilterError> {
    reject_unused_estimation_fields(
        rule_name,
        "fixed",
        &[
            ("model_multipliers", est.model_multipliers.is_some()),
            ("default_multiplier", est.default_multiplier.is_some()),
            ("bytes_per_token", est.bytes_per_token.is_some()),
        ],
    )?;
    let estimate = est.fallback_estimate.ok_or_else(|| {
        FilterError::from(format!(
            "token_rate_limit: rule '{rule_name}': fixed strategy requires fallback_estimate"
        ))
    })?;
    let effective = ((estimate as f64) * multiplier).ceil() as u64;
    if effective == 0 {
        return Err(
            format!("token_rate_limit: rule '{rule_name}': effective fixed estimate must be greater than 0").into(),
        );
    }
    if effective > capacity {
        return Err(
            format!("token_rate_limit: rule '{rule_name}': effective fixed estimate must not exceed capacity").into(),
        );
    }
    Ok(CompiledEstimation::Fixed { estimate: effective })
}

/// Compile a `max_tokens` estimation strategy.
fn compile_max_tokens_estimation(
    rule_name: &str,
    est: &EstimationConfig,
    multiplier: f64,
    capacity: u64,
) -> Result<CompiledEstimation, FilterError> {
    reject_unused_estimation_fields(
        rule_name,
        "max_tokens",
        &[
            ("model_multipliers", est.model_multipliers.is_some()),
            ("default_multiplier", est.default_multiplier.is_some()),
            ("bytes_per_token", est.bytes_per_token.is_some()),
        ],
    )?;
    validate_fallback_within_capacity(rule_name, est.fallback_estimate, capacity)?;
    Ok(CompiledEstimation::MaxTokens {
        fallback_estimate: est.fallback_estimate,
        multiplier,
    })
}

/// Compile an `input_plus_max_tokens` estimation strategy.
fn compile_input_plus_estimation(
    rule_name: &str,
    est: &EstimationConfig,
    multiplier: f64,
    capacity: u64,
) -> Result<CompiledEstimation, FilterError> {
    reject_unused_estimation_fields(
        rule_name,
        "input_plus_max_tokens",
        &[
            ("model_multipliers", est.model_multipliers.is_some()),
            ("default_multiplier", est.default_multiplier.is_some()),
        ],
    )?;
    let bytes_per_token = est.bytes_per_token.unwrap_or(4.0);
    validate_positive_finite(rule_name, "estimation.bytes_per_token", bytes_per_token)?;
    validate_fallback_within_capacity(rule_name, est.fallback_estimate, capacity)?;
    Ok(CompiledEstimation::InputPlusMaxTokens {
        fallback_estimate: est.fallback_estimate,
        multiplier,
        bytes_per_token,
    })
}

/// Compile a `model_scaled` estimation strategy.
fn compile_model_scaled_estimation(
    rule_name: &str,
    est: EstimationConfig,
    multiplier: f64,
    capacity: u64,
) -> Result<CompiledEstimation, FilterError> {
    reject_unused_estimation_fields(
        rule_name,
        "model_scaled",
        &[("bytes_per_token", est.bytes_per_token.is_some())],
    )?;
    let default_multiplier = est.default_multiplier.unwrap_or(1.0) * multiplier;
    validate_positive_finite(rule_name, "estimation.default_multiplier", default_multiplier)?;
    let model_multipliers: BTreeMap<String, f64> = est
        .model_multipliers
        .unwrap_or_default()
        .into_iter()
        .map(|(model, mult)| (model, mult * multiplier))
        .collect();
    for (model, &mult) in &model_multipliers {
        if !mult.is_finite() || mult <= 0.0 {
            return Err(format!(
                "token_rate_limit: rule '{rule_name}': model_multipliers['{model}'] must be finite and positive"
            )
            .into());
        }
    }
    validate_fallback_within_capacity(rule_name, est.fallback_estimate, capacity)?;
    Ok(CompiledEstimation::ModelScaled {
        fallback_estimate: est.fallback_estimate,
        model_multipliers,
        default_multiplier,
    })
}

/// Reject strategy-irrelevant `estimation:` fields so a leftover knob from
/// a previous strategy is a config error instead of a silent no-op.
fn reject_unused_estimation_fields(
    rule_name: &str,
    strategy: &str,
    unused: &[(&str, bool)],
) -> Result<(), FilterError> {
    let names: Vec<&str> = unused
        .iter()
        .filter(|(_, present)| *present)
        .map(|(name, _)| *name)
        .collect();
    if names.is_empty() {
        return Ok(());
    }
    Err(format!(
        "token_rate_limit: rule '{rule_name}': {strategy} strategy does not accept {}",
        names.join(", ")
    )
    .into())
}

/// Validate that a named f64 parameter is finite and positive.
fn validate_positive_finite(rule_name: &str, param: &str, value: f64) -> Result<(), FilterError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(format!("token_rate_limit: rule '{rule_name}': {param} must be finite and positive").into());
    }
    Ok(())
}

/// Validate that a `fallback_estimate`, if set, doesn't exceed `capacity`.
fn validate_fallback_within_capacity(rule_name: &str, fallback: Option<u64>, capacity: u64) -> Result<(), FilterError> {
    if let Some(fb) = fallback
        && fb > capacity
    {
        return Err(format!("token_rate_limit: rule '{rule_name}': fallback_estimate must not exceed capacity").into());
    }
    Ok(())
}

/// Validate and compile the optional graduated tier list for one rule.
///
/// When `tiers` is `None`, returns an empty `Vec` — the pre-S1 default
/// behavior (single implicit deny at the algorithm's `capacity`).
///
/// # Errors
///
/// Returns [`FilterError`] if capacities are not strictly ascending, the
/// deny tier is not the last, its capacity doesn't match the algorithm's
/// capacity, an inject tier has no headers, or a header name is invalid.
fn compile_tiers(
    rule_name: &str,
    tiers: Option<Vec<TierConfig>>,
    algorithm_capacity: u64,
) -> Result<Vec<CompiledTier>, FilterError> {
    let Some(tiers) = tiers else {
        return Ok(Vec::new());
    };
    if tiers.is_empty() {
        return Err(format!("token_rate_limit: rule '{rule_name}': tiers must not be empty when specified").into());
    }

    let mut compiled = Vec::with_capacity(tiers.len());
    let mut prev_capacity = 0_u64;
    let mut saw_deny = false;

    for (index, tier) in tiers.into_iter().enumerate() {
        validate_tier_ordering(rule_name, index, tier.capacity, prev_capacity, saw_deny)?;
        prev_capacity = tier.capacity;
        let action = compile_tier_action(rule_name, index, &tier, algorithm_capacity, &mut saw_deny)?;
        compiled.push(CompiledTier {
            capacity: tier.capacity,
            action,
        });
    }
    Ok(compiled)
}

/// Collect the de-duplicated set of header names across all `inject`
/// tiers. These are stripped from the inbound client request so that
/// downstream schedulers never see a spoofed tier header.
fn collect_inject_header_names(tiers: &[CompiledTier]) -> Vec<HeaderName> {
    let mut names = Vec::new();
    for tier in tiers {
        if let CompiledAction::Inject { headers } = &tier.action {
            for (name, _) in headers {
                if !names.contains(name) {
                    names.push(name.clone());
                }
            }
        }
    }
    names
}

/// Check tier ordering invariants: strictly ascending, no tier after deny.
fn validate_tier_ordering(
    rule_name: &str,
    index: usize,
    capacity: u64,
    prev_capacity: u64,
    saw_deny: bool,
) -> Result<(), FilterError> {
    if saw_deny {
        return Err(format!(
            "token_rate_limit: rule '{rule_name}': deny tier must be the last tier \
             (found tier at index {index} after deny)"
        )
        .into());
    }
    if capacity == 0 {
        return Err(
            format!("token_rate_limit: rule '{rule_name}': tier at index {index} must have capacity > 0").into(),
        );
    }
    if index > 0 && capacity <= prev_capacity {
        return Err(format!(
            "token_rate_limit: rule '{rule_name}': tier capacities must be strictly ascending \
             (tier at index {index} has capacity {capacity} <= previous {prev_capacity})"
        )
        .into());
    }
    Ok(())
}

/// Compile a single tier's action, validating headers and deny placement.
fn compile_tier_action(
    rule_name: &str,
    index: usize,
    tier: &TierConfig,
    algorithm_capacity: u64,
    saw_deny: &mut bool,
) -> Result<CompiledAction, FilterError> {
    match tier.action.action_type {
        ActionType::Inject => compile_inject_tier_action(rule_name, index, tier, algorithm_capacity),
        ActionType::Deny => {
            if tier.capacity != algorithm_capacity {
                return Err(format!(
                    "token_rate_limit: rule '{rule_name}': deny tier capacity ({}) \
                     must equal the algorithm's capacity ({algorithm_capacity})",
                    tier.capacity
                )
                .into());
            }
            *saw_deny = true;
            Ok(CompiledAction::Deny)
        },
    }
}

/// Validate and compile one `inject` tier.
fn compile_inject_tier_action(
    rule_name: &str,
    index: usize,
    tier: &TierConfig,
    algorithm_capacity: u64,
) -> Result<CompiledAction, FilterError> {
    if tier.capacity > algorithm_capacity {
        return Err(format!(
            "token_rate_limit: rule '{rule_name}': inject tier at index {index} \
             has capacity ({}) above the algorithm's capacity ({algorithm_capacity}); \
             it would never fire",
            tier.capacity
        )
        .into());
    }
    if tier.action.headers.is_empty() {
        return Err(format!(
            "token_rate_limit: rule '{rule_name}': inject tier at index {index} must have at least one header"
        )
        .into());
    }
    Ok(CompiledAction::Inject {
        headers: compile_request_headers(rule_name, "inject", &tier.action.headers)?,
    })
}

/// Parse and validate a map of request headers for inject / over-quota
/// annotation. Rejects reserved/hop-by-hop names and case-normalized duplicates.
fn compile_request_headers(
    rule_name: &str,
    loc: &str,
    headers: &BTreeMap<String, String>,
) -> Result<Vec<(HeaderName, http::HeaderValue)>, FilterError> {
    let compiled = headers
        .iter()
        .map(|(name, value)| {
            let header_name = HeaderName::try_from(name.as_str()).map_err(|error| {
                FilterError::from(format!(
                    "token_rate_limit: rule '{rule_name}': invalid {loc} header '{name}': {error}"
                ))
            })?;
            reject_reserved_request_header(rule_name, loc, &header_name)?;
            let header_value = http::HeaderValue::from_str(value).map_err(|error| {
                FilterError::from(format!(
                    "token_rate_limit: rule '{rule_name}': invalid {loc} header value for '{name}': {error}"
                ))
            })?;
            Ok((header_name, header_value))
        })
        .collect::<Result<Vec<_>, FilterError>>()?;

    // Reject duplicate header names after case normalization.
    // `BTreeMap<String, String>` keys are the raw YAML spelling,
    // so `X-Token-Tier` and `x-token-tier` both pass syntax
    // validation but map to the same `HeaderName`.
    let mut seen = HashSet::with_capacity(compiled.len());
    for (name, _) in &compiled {
        if !seen.insert(name.clone()) {
            return Err(format!(
                "token_rate_limit: rule '{rule_name}': {loc} has duplicate header '{name}' \
                 (after case normalization)"
            )
            .into());
        }
    }
    Ok(compiled)
}

/// Reject hop-by-hop and Praxis-reserved header names for request mutation.
fn reject_reserved_request_header(rule_name: &str, loc: &str, header_name: &HeaderName) -> Result<(), FilterError> {
    let lower = header_name.as_str();
    if lower == http::header::HOST.as_str()
        || lower == http::header::CONTENT_LENGTH.as_str()
        || lower == http::header::TRANSFER_ENCODING.as_str()
        || praxis_core::reserved_headers::HOP_BY_HOP_HEADERS.contains(&lower)
        || praxis_core::reserved_headers::is_reserved(lower)
    {
        return Err(FilterError::from(format!(
            "token_rate_limit: rule '{rule_name}': {loc} uses reserved/hop-by-hop header '{lower}'"
        )));
    }
    Ok(())
}

/// Compile optional soft over-quota annotation (`ai#1241`).
fn compile_over_quota(
    rule_name: &str,
    enforcement: EnforcementMode,
    over_quota: Option<OverQuotaConfig>,
    inject_header_names: &[HeaderName],
) -> Result<Option<CompiledOverQuota>, FilterError> {
    match enforcement {
        EnforcementMode::Hard => {
            if over_quota.is_some() {
                return Err(format!(
                    "token_rate_limit: rule '{rule_name}': over_quota is rejected when \
                     enforcement is hard (only valid for soft)"
                )
                .into());
            }
            Ok(None)
        },
        EnforcementMode::Soft => {
            let Some(cfg) = over_quota else {
                return Err(
                    format!("token_rate_limit: rule '{rule_name}': enforcement soft requires over_quota").into(),
                );
            };
            Ok(Some(compile_over_quota_config(rule_name, &cfg, inject_header_names)?))
        },
    }
}

/// Validate one `over_quota:` block into compiled header metadata.
fn compile_over_quota_config(
    rule_name: &str,
    cfg: &OverQuotaConfig,
    inject_header_names: &[HeaderName],
) -> Result<CompiledOverQuota, FilterError> {
    require_over_quota_surface(rule_name, cfg)?;
    reject_unused_quota_header_names(rule_name, cfg)?;
    let headers = if cfg.headers.is_empty() {
        Vec::new()
    } else {
        compile_request_headers(rule_name, "over_quota", &cfg.headers)?
    };
    let (remaining_header, used_header) = compile_quota_metadata_headers(rule_name, cfg)?;
    reject_over_quota_name_collisions(
        rule_name,
        &headers,
        &remaining_header,
        &used_header,
        inject_header_names,
    )?;
    Ok(CompiledOverQuota {
        strip_names: collect_over_quota_strip_names(&headers, &remaining_header, &used_header),
        headers,
        remaining_header,
        used_header,
    })
}

/// Compile optional remaining/used header names for an `over_quota` block.
fn compile_quota_metadata_headers(
    rule_name: &str,
    cfg: &OverQuotaConfig,
) -> Result<(Option<HeaderName>, Option<HeaderName>), FilterError> {
    let remaining_header = optional_quota_header(
        rule_name,
        "over_quota remaining_header",
        cfg.include_remaining,
        cfg.remaining_header.as_deref(),
        HEADER_RATELIMIT_REMAINING_TOKENS,
    )?;
    let used_header = optional_quota_header(
        rule_name,
        "over_quota used_header",
        cfg.include_used,
        cfg.used_header.as_deref(),
        DEFAULT_USED_QUOTA_HEADER,
    )?;
    Ok((remaining_header, used_header))
}

/// Soft annotation must expose at least one signal to downstream.
fn require_over_quota_surface(rule_name: &str, cfg: &OverQuotaConfig) -> Result<(), FilterError> {
    if cfg.headers.is_empty() && !cfg.include_remaining && !cfg.include_used {
        return Err(format!(
            "token_rate_limit: rule '{rule_name}': over_quota must set at least one header \
             or enable include_remaining / include_used"
        )
        .into());
    }
    Ok(())
}

/// `remaining_header` / `used_header` without the matching `include_*` flag
/// would be silently ignored — reject that at config time.
fn reject_unused_quota_header_names(rule_name: &str, cfg: &OverQuotaConfig) -> Result<(), FilterError> {
    if !cfg.include_remaining && cfg.remaining_header.is_some() {
        return Err(format!(
            "token_rate_limit: rule '{rule_name}': over_quota.remaining_header requires \
             include_remaining: true"
        )
        .into());
    }
    if !cfg.include_used && cfg.used_header.is_some() {
        return Err(format!(
            "token_rate_limit: rule '{rule_name}': over_quota.used_header requires include_used: true"
        )
        .into());
    }
    Ok(())
}

/// Reject static/dynamic `over_quota` names that collide with each other or
/// with S1 inject-tier headers (last-write-wins would hide the conflict).
fn reject_over_quota_name_collisions(
    rule_name: &str,
    headers: &[(HeaderName, http::HeaderValue)],
    remaining_header: &Option<HeaderName>,
    used_header: &Option<HeaderName>,
    inject_header_names: &[HeaderName],
) -> Result<(), FilterError> {
    let mut seen: Vec<&HeaderName> = Vec::new();
    for (name, _) in headers {
        push_unique_over_quota_name(rule_name, &mut seen, name)?;
    }
    if remaining_header.is_some() && remaining_header == used_header {
        return Err(
            format!("token_rate_limit: rule '{rule_name}': remaining_header and used_header must differ").into(),
        );
    }
    for optional in [remaining_header, used_header].into_iter().flatten() {
        push_unique_over_quota_name(rule_name, &mut seen, optional)?;
    }
    for name in &seen {
        if inject_header_names.contains(name) {
            return Err(format!(
                "token_rate_limit: rule '{rule_name}': over_quota header '{}' collides with \
                 an S1 inject-tier header",
                name.as_str()
            )
            .into());
        }
    }
    Ok(())
}

/// Push `name` into `seen`, or error if it already appears.
fn push_unique_over_quota_name<'a>(
    rule_name: &str,
    seen: &mut Vec<&'a HeaderName>,
    name: &'a HeaderName,
) -> Result<(), FilterError> {
    if seen.contains(&name) {
        return Err(format!(
            "token_rate_limit: rule '{rule_name}': duplicate over_quota header '{}'",
            name.as_str()
        )
        .into());
    }
    seen.push(name);
    Ok(())
}

/// Compile an optional remaining/used metadata header name.
fn optional_quota_header(
    rule_name: &str,
    loc: &str,
    enabled: bool,
    configured: Option<&str>,
    default_name: &str,
) -> Result<Option<HeaderName>, FilterError> {
    if !enabled {
        return Ok(None);
    }
    Ok(Some(compile_single_header_name(
        rule_name,
        loc,
        configured.unwrap_or(default_name),
    )?))
}

/// Soft enforcement cannot host a graduated `deny` tier — that tier never
/// fires once the algorithm already denied and soft forwards.
fn reject_deny_tier_with_soft_enforcement(
    rule_name: &str,
    enforcement: EnforcementMode,
    tiers: &[CompiledTier],
) -> Result<(), FilterError> {
    if enforcement != EnforcementMode::Soft {
        return Ok(());
    }
    if tiers.iter().any(|tier| matches!(tier.action, CompiledAction::Deny)) {
        return Err(format!(
            "token_rate_limit: rule '{rule_name}': deny tiers are incompatible with \
             enforcement soft (deny never runs on the over-quota forward path)"
        )
        .into());
    }
    Ok(())
}

/// Bounded accounting `outcome` label for a hard denial reason.
fn denial_reason_outcome(reason: DenialReason) -> &'static str {
    match reason {
        DenialReason::InvalidKey => "invalid_key",
        DenialReason::KeyCapacity => "key_capacity",
        DenialReason::WindowCapacity => "budget_exhausted",
        DenialReason::ReservationCapacity => "reservation_capacity",
    }
}

/// Names that must be stripped on every match, not only the denied path,
/// so a client cannot spoof over-quota headers on admitted requests.
fn collect_over_quota_strip_names(
    headers: &[(HeaderName, http::HeaderValue)],
    remaining_header: &Option<HeaderName>,
    used_header: &Option<HeaderName>,
) -> Vec<HeaderName> {
    let mut strip_names: Vec<HeaderName> = headers.iter().map(|(name, _)| name.clone()).collect();
    for optional in [remaining_header, used_header].into_iter().flatten() {
        if !strip_names.contains(optional) {
            strip_names.push(optional.clone());
        }
    }
    strip_names
}

/// Parse one optional metadata header name for over-quota annotation.
fn compile_single_header_name(rule_name: &str, loc: &str, name: &str) -> Result<HeaderName, FilterError> {
    let header_name = HeaderName::try_from(name).map_err(|error| {
        FilterError::from(format!(
            "token_rate_limit: rule '{rule_name}': invalid {loc} '{name}': {error}"
        ))
    })?;
    reject_reserved_request_header(rule_name, loc, &header_name)?;
    Ok(header_name)
}

/// Compile one YAML `rules:` entry into a [`CompiledRule`], validating
/// and constructing its backend.
///
/// # Errors
///
/// Returns [`FilterError`] if `capacity` is zero, `reserved_tokens` is
/// zero or exceeds `capacity`, `window`/`reservation_timeout` aren't
/// valid durations, a `match` header name is invalid, a weight is
/// negative or non-finite, or the rule's backend fails to construct
/// (see [`build_rule_backend`]).
#[expect(
    clippy::too_many_lines,
    reason = "rule compilation keeps the validation and compiled-rule assembly together"
)]
fn compile_rule(
    rule: RuleConfig,
    backend: &BackendResource,
    filter_defaults: TokenWeights,
    max_keys: usize,
    key_fingerprint: &str,
) -> Result<CompiledRule, FilterError> {
    let capacity = rule.algorithm.capacity();
    let reservation_timeout_ms = validate_rule_bounds(&rule, capacity)?;
    let estimation = compile_estimation(&rule.name, rule.reserved_tokens, rule.estimation, capacity)?;
    let loc = format!("rule '{}'", rule.name);
    let weights = filter_defaults.overlay(&rule.weights, &loc)?;
    let accounting = AccountingPolicy {
        estimation,
        weights,
        key_fingerprint: key_fingerprint.to_owned(),
    };
    let backend = build_rule_backend(
        &rule.algorithm,
        backend,
        &rule.name,
        reservation_timeout_ms,
        max_keys,
        &accounting,
    )?;
    let matcher = compile_matcher(&rule.name, rule.r#match)?;
    let tiers = compile_tiers(&rule.name, rule.tiers, capacity)?;
    reject_deny_tier_with_soft_enforcement(&rule.name, rule.enforcement, &tiers)?;
    let mut inject_header_names = collect_inject_header_names(&tiers);
    let within_quota = compile_within_quota(&rule.name, rule.within_quota, &inject_header_names)?;
    let over_quota = compile_over_quota(&rule.name, rule.enforcement, rule.over_quota, &inject_header_names)?;
    if let Some(over_quota) = &over_quota {
        for name in &over_quota.strip_names {
            if !inject_header_names.contains(name) {
                inject_header_names.push(name.clone());
            }
        }
    }
    Ok(CompiledRule {
        name: rule.name,
        matcher,
        backend,
        estimation: accounting.estimation,
        weights: accounting.weights,
        tiers,
        inject_header_names,
        enforcement: rule.enforcement,
        within_quota,
        over_quota,
    })
}

/// Compile optional headers written when a reservation is admitted.
///
/// The same header name may also appear in `over_quota`, because those
/// paths are mutually exclusive. A name shared with an S1 inject tier is
/// rejected: both would write it on admission.
fn compile_within_quota(
    rule_name: &str,
    within_quota: Option<config::WithinQuotaConfig>,
    tier_header_names: &[HeaderName],
) -> Result<Vec<(HeaderName, http::HeaderValue)>, FilterError> {
    let Some(cfg) = within_quota else {
        return Ok(Vec::new());
    };
    if cfg.headers.is_empty() {
        return Err(format!("token_rate_limit: rule '{rule_name}': within_quota must set at least one header").into());
    }
    let headers = compile_request_headers(rule_name, "within_quota", &cfg.headers)?;
    for (name, _) in &headers {
        if tier_header_names.contains(name) {
            return Err(format!(
                "token_rate_limit: rule '{rule_name}': within_quota header '{name}' \
                 collides with an inject tier header"
            )
            .into());
        }
    }
    Ok(headers)
}

// -----------------------------------------------------------------------------
// TokenRateLimitFilter
// -----------------------------------------------------------------------------

/// Token-denominated rate limiter: reserves an estimated cost at
/// admission, reconciles against actual usage after the response
/// completes. Evaluates an ordered list of rules, each with its own
/// optional match condition, algorithm choice, and budget.
///
/// # YAML configuration
///
/// ```yaml
/// filter: token_rate_limit
/// key:                               # optional: defaults to one shared bucket per rule
///   - authenticated_subject          # global | authenticated_subject | ip | model | header: NAME
///   - model                          # header first (x-model); body only if already buffered
/// # key:                             # IP via a forwarding header (right-most hop after trusted_hops)
/// #   ip:
/// #     header: x-forwarded-for
/// #     trusted_hops: 1
/// #     ipv6_prefix: 64
/// # key:                             # named header, fail-open when absent
/// #   header: x-tenant-id
/// #   missing: fallback
/// max_keys: 100000                   # optional: per-rule cap on distinct budget keys
/// backend:                           # required; one explicit backend shared by every rule
///   kind: valkey                      # memory | redis | valkey
///   url: "${TOKEN_RATE_LIMIT_VALKEY_URL}" # redis/valkey only
///   namespace: praxis:token_rate_limit    # redis/valkey only
/// default_weights:                   # optional: omitted types default to 1.0
///   input: 1.0
///   output: 1.0
///   cached_input: 0.1                # prompt-cache hits (token.cache_read)
///   cache_write: 1.25                # prompt-cache writes (token.cache_write)
///   reasoning: 0.9                   # thinking tokens (token.reasoning)
/// # use_token_quota: true            # alternatively consume PPE quota output;
///                                    # mutually exclusive with all weights
/// rules:
///   - name: team-alpha                 # human-readable, unique per filter instance
///     match:                           # optional: omit for a catch-all rule
///       headers:
///         x-app-id: alpha
///     algorithm: sliding_window        # sliding_window | token_bucket
///     window: 1h                       # sliding_window only: window duration
///     capacity: 100000                 # max tokens admitted (sliding_window) or held (token_bucket)
///     estimation:                      # M3: configurable estimation strategy
///       strategy: max_tokens           # fixed | max_tokens | input_plus_max_tokens | model_scaled
///       multiplier: 1.2                # optional safety margin (default: 1.0)
///       fallback_estimate: 500         # used when max_tokens absent from request
///     weights:                         # optional per-rule overlay on default_weights
///       cached_input: 0.05
///   - name: team-beta
///     match:
///       headers:
///         x-app-id: beta
///     algorithm: token_bucket
///     capacity: 50000
///     refill_rate: 50                  # token_bucket only: tokens refilled per second
///     reserved_tokens: 200             # legacy: equivalent to estimation: { strategy: fixed, fallback_estimate: 200 }
/// ```
///
/// Rules are evaluated in order; the first whose `match` is satisfied
/// (or which has no `match` at all) applies. A request satisfying no
/// rule's `match` is **not** rate limited by this filter instance --
/// add a trailing rule with no `match` for a catch-all budget instead.
pub struct TokenRateLimitFilter {
    /// Compiled rules, evaluated in configured order.
    rules: Vec<CompiledRule>,

    /// Whether any rule uses a body-dependent estimation strategy.
    /// Model key dimensions prefer the `x-model` header and do not
    /// themselves force `StreamBuffer`; the JSON `model` field is only
    /// consulted when a request is already buffered for estimation.
    needs_body: bool,

    /// Compiled budget-key spec (ai#123). Partition every matching
    /// rule's budget by the configured dimensions.
    key_spec: CompiledKeySpec,

    /// In-process ledgers use monotonic elapsed time; Valkey replicas need
    /// comparable wall-clock timestamps for their shared counters and TTLs.
    epoch: Instant,
    /// Whether timestamps must be shared across replicas.
    valkey_clock: bool,

    /// Optional compiled hierarchy levels (org, team, user).
    hierarchy: Option<Vec<CompiledHierarchyLevel>>,

    /// Authoritative source for the response-phase reconciliation charge.
    reconciliation_source: ReconciliationSource,

    /// Expected shared-backend failure behavior for admission.
    on_failure: BackendOnFailure,
}

impl TokenRateLimitFilter {
    /// Check whether this limiter consumes the selected public model during admission.
    ///
    /// # Errors
    /// Rejects malformed config, a model key that reads the wrong header, or a
    /// selected-model consumer whose body-dependent rule would move admission into pre-read.
    pub fn validate_model_admission(
        config: &serde_yaml::Value,
        selected_header: &str,
        conditioned_on_model: bool,
        overlaps_chat: bool,
    ) -> Result<bool, FilterError> {
        let cfg: TokenRateLimitConfig = parse_filter_config("token_rate_limit", config)?;
        let mut consumes_model = compile_key_spec(cfg.key)?.reads_selected_model(selected_header, overlaps_chat)?;
        consumes_model |= conditioned_on_model
            || cfg.rules.iter().any(|rule| {
                rule.r#match.as_ref().is_some_and(|matcher| {
                    matcher
                        .headers
                        .keys()
                        .any(|name| name.eq_ignore_ascii_case(selected_header))
                })
            });
        if consumes_model {
            for rule in cfg.rules {
                let estimate = compile_estimation(
                    &rule.name,
                    rule.reserved_tokens,
                    rule.estimation,
                    rule.algorithm.capacity(),
                )?;
                if estimate.needs_body() {
                    return Err(
                        "token_rate_limit that consumes the selected model requires fixed reservations for every rule"
                            .into(),
                    );
                }
            }
        }
        Ok(consumes_model)
    }

    /// Create a filter from parsed YAML config.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the YAML config is invalid, `rules` is
    /// empty, two rules share a `name`, or any individual rule fails to
    /// compile (see `compile_rule`).
    #[expect(
        clippy::too_many_lines,
        reason = "filter construction validates names, keys, rules, and the optional hierarchy together"
    )]
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: TokenRateLimitConfig = parse_filter_config("token_rate_limit", config)?;
        if cfg.rules.is_empty() {
            return Err("token_rate_limit: at least one rule is required".into());
        }
        let mut seen_names = HashSet::with_capacity(cfg.rules.len());
        for rule in &cfg.rules {
            if !seen_names.insert(rule.name.clone()) {
                return Err(format!("token_rate_limit: duplicate rule name '{}'", rule.name).into());
            }
        }
        if cfg.use_token_quota
            && (!cfg.default_weights.is_empty() || cfg.rules.iter().any(|rule| !rule.weights.is_empty()))
        {
            return Err(
                "token_rate_limit: use_token_quota cannot be combined with default_weights or per-rule weights".into(),
            );
        }
        if cfg.use_token_quota && !cfg!(feature = "token-quota-filter") {
            return Err("token_rate_limit: use_token_quota requires the token-quota-filter feature".into());
        }

        let backend = build_backend_resource(&cfg.backend)?;
        let filter_defaults = TokenWeights::UNITY.overlay(&cfg.default_weights, "default_weights")?;
        let max_keys = cfg.max_keys;
        if max_keys == 0 {
            return Err("token_rate_limit: max_keys must be greater than 0".into());
        }
        if let Some(levels) = cfg.hierarchy.as_deref() {
            validate_hierarchy_applies_to_every_request(&cfg.rules)?;
            validate_rule_estimates_fit_hierarchy(&cfg.rules, levels)?;
        }
        let key_spec = compile_key_spec(cfg.key)?;
        let mut key_fingerprint = key_spec.config_fingerprint();
        if cfg.use_token_quota {
            key_fingerprint.push_str(":quota");
        }
        let rules = cfg
            .rules
            .into_iter()
            .map(|rule| compile_rule(rule, &backend, filter_defaults, max_keys, &key_fingerprint))
            .collect::<Result<Vec<_>, _>>()?;

        let needs_body = rules.iter().any(|r| r.estimation.needs_body());

        let hierarchy = cfg
            .hierarchy
            .as_deref()
            .map(|levels| compile_hierarchy(levels, &backend, max_keys, &key_fingerprint))
            .transpose()?;

        Ok(Box::new(Self {
            rules,
            needs_body,
            key_spec,
            epoch: Instant::now(),
            valkey_clock: matches!(backend, BackendResource::Shared { .. }),
            hierarchy,
            reconciliation_source: if cfg.use_token_quota {
                ReconciliationSource::SharedQuota
            } else {
                ReconciliationSource::LegacyWeights
            },
            on_failure: cfg.backend.on_failure,
        }))
    }

    /// Current time in milliseconds for the configured backend.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "millis since Unix epoch fit u64 until year ~292 million"
    )]
    fn now_ms(&self) -> u64 {
        let millis = if self.valkey_clock {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis()
        } else {
            self.epoch.elapsed().as_millis()
        };
        millis.min(u128::from(u64::MAX)) as u64
    }

    /// The first rule (in configured order) whose `match` is satisfied
    /// by `headers`, alongside its index for reconciliation.
    fn matching_rule(&self, headers: &http::HeaderMap) -> Option<(usize, &CompiledRule)> {
        self.rules.iter().enumerate().find(|(_, rule)| rule.matches(headers))
    }

    /// Resolve the final per-request quota charge from the configured source.
    fn actual_cost(&self, ctx: &HttpFilterContext<'_>, rule: &CompiledRule) -> Option<u64> {
        if self.reconciliation_source == ReconciliationSource::SharedQuota {
            #[cfg(feature = "token-quota-filter")]
            {
                return crate::token_quota::decision(ctx).and_then(shared_quota_cost);
            }
            #[cfg(not(feature = "token-quota-filter"))]
            return None;
        }
        weighted_cost(UsageCounts::from_context(ctx), rule.weights)
    }

    /// Resolve an opaque backend bucket key from request state.
    fn resolve_key(&self, ctx: &HttpFilterContext<'_>, body_probe: Option<&BodyProbe>) -> KeyDecision {
        self.key_spec.resolve(&KeyInputs {
            subject: ctx
                .extensions
                .get::<AuthenticatedIdentity>()
                .map(AuthenticatedIdentity::subject_id),
            client_addr: ctx.client_addr,
            headers: &ctx.request.headers,
            body_probe,
        })
    }

    /// Resolve the budget key, recording a fail-closed miss.
    fn resolve_key_or_record_rejection(
        &self,
        ctx: &HttpFilterContext<'_>,
        rule: &CompiledRule,
        estimate: u64,
        body_probe: Option<&BodyProbe>,
    ) -> Result<String, u16> {
        match self.resolve_key(ctx, body_probe) {
            KeyDecision::Admit(key) => Ok(key),
            KeyDecision::Reject { status, reason } => {
                tracing::info!(
                    rule = rule.name,
                    reason,
                    status,
                    "token_rate_limit: rejecting request, key dimension missing"
                );
                if status == 401 {
                    record_unauthenticated_metric(&rule.name);
                }
                record_accounting_admission(rule, "denied", estimate, reason);
                Err(status)
            },
        }
    }

    /// Record a fail-closed key miss and reject before provider contact.
    fn reject_missing_key(
        ctx: &mut HttpFilterContext<'_>,
        rule: &CompiledRule,
        estimate: u64,
        status: u16,
    ) -> FilterAction {
        record_admission_span(
            ctx,
            rule,
            estimate,
            if status == 401 { "unauthenticated" } else { "denied" },
        );
        FilterAction::Reject(Rejection::status(status))
    }

    /// Reserve org, then team, then user when hierarchy is configured.
    ///
    /// `Ok(true)` means those reservations are stashed or hierarchy is
    /// absent. `Ok(false)` means explicit fail-open bypass after any earlier
    /// hierarchy holds were released.
    /// `Err` is the rejection to return immediately.
    async fn reserve_hierarchy(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        estimate: u64,
        now_ms: u64,
    ) -> Result<bool, FilterAction> {
        let Some(hierarchy) = &self.hierarchy else {
            return Ok(true);
        };
        let keys = match resolve_hierarchy_keys(hierarchy, ctx) {
            Ok(keys) => keys,
            Err(level_name) => {
                return Err(reject_missing_hierarchy_identity(ctx, hierarchy, level_name, estimate));
            },
        };
        if estimate == 0 {
            tracing::info!("token_rate_limit: hierarchy estimate is zero, returning 400");
            return Err(FilterAction::Reject(Rejection::status(400)));
        }
        match admit_hierarchy(hierarchy, &keys, estimate, now_ms, ctx, self.on_failure).await {
            Ok(Some(held)) => {
                if let Some(holds) = ExchangeHolds::of(ctx) {
                    holds.hierarchy = held;
                }
                Ok(true)
            },
            Ok(None) => Ok(false),
            Err(action) => Err(action),
        }
    }

    /// Release hierarchy reservations taken earlier in this admission.
    fn release_hierarchy(&self, ctx: &mut HttpFilterContext<'_>, now_ms: u64) {
        let Some(hierarchy) = &self.hierarchy else {
            return;
        };
        let held = ctx
            .get_filter_state_mut::<ExchangeHolds>()
            .map(|holds| std::mem::take(&mut holds.hierarchy))
            .unwrap_or_default();
        rollback_hierarchy_sync(hierarchy, &held, now_ms);
    }

    /// Drop hierarchy holds on a rule denial. A soft forward keeps them and
    /// records the rule index when the rule itself stored no reservation.
    ///
    /// Admitted and reserved counters run only when the holds stay. A rule
    /// denial rolls them back, so counting earlier would over-report.
    #[expect(
        clippy::too_many_arguments,
        reason = "the rule index, estimate, and action are all needed to finish one admission"
    )]
    fn finish_hierarchy_after_rule(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        rule_index: usize,
        estimate: u64,
        now_ms: u64,
        action: &FilterAction,
    ) {
        if self.hierarchy.is_none() {
            return;
        }
        if ctx
            .get_filter_state::<ExchangeHolds>()
            .is_some_and(|holds| holds.fail_open.is_some())
        {
            self.release_hierarchy(ctx, now_ms);
            return;
        }
        match action {
            FilterAction::Reject(_) => self.release_hierarchy(ctx, now_ms),
            FilterAction::Continue => {
                if let Some(holds) = ExchangeHolds::of(ctx) {
                    holds.rule_index.get_or_insert(rule_index);
                }
                if let Some(hierarchy) = &self.hierarchy {
                    for level in hierarchy {
                        record_hierarchy_admission(level, estimate);
                    }
                }
            },
            _ => {},
        }
    }

    /// Reserve the matched rule. A missing key releases any hierarchy holds
    /// taken earlier in this admission.
    #[expect(
        clippy::too_many_arguments,
        reason = "the rule reservation needs the same admission context as hierarchy"
    )]
    async fn reserve_matched_rule(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        rule_index: usize,
        rule: &CompiledRule,
        estimate: u64,
        now_ms: u64,
        body_probe: Option<&BodyProbe>,
    ) -> FilterAction {
        let key = match self.resolve_key_or_record_rejection(ctx, rule, estimate, body_probe) {
            Ok(key) => key,
            Err(status) => {
                self.release_hierarchy(ctx, now_ms);
                return Self::reject_missing_key(ctx, rule, estimate, status);
            },
        };
        let outcome = rule
            .backend
            .reserve(ReserveRequest {
                key: key.clone(),
                estimate,
                now_ms,
            })
            .await;
        Self::handle_reserve_outcome(
            ctx,
            rule_index,
            rule,
            PendingReservation {
                key,
                request_estimate: estimate,
            },
            outcome,
            self.on_failure,
        )
    }

    /// Run hierarchy admission when configured, then the rule reservation.
    ///
    /// Hard and soft rule enforcement stay on [`Self::handle_reserve_outcome`].
    #[expect(
        clippy::too_many_arguments,
        reason = "admission needs rule context, estimate, clock, and optional body probe for keying"
    )]
    async fn admit_estimated(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        rule_index: usize,
        rule: &CompiledRule,
        estimate: u64,
        now_ms: u64,
        body_probe: Option<&BodyProbe>,
    ) -> FilterAction {
        match self.reserve_hierarchy(ctx, estimate, now_ms).await {
            Err(action) => return action,
            Ok(false) => return FilterAction::Continue,
            Ok(true) => {},
        }
        let action = self
            .reserve_matched_rule(ctx, rule_index, rule, estimate, now_ms, body_probe)
            .await;
        self.finish_hierarchy_after_rule(ctx, rule_index, estimate, now_ms, &action);
        action
    }

    /// Reclaim idle/orphaned in-process state for one rule and publish
    /// its gauges.
    ///
    /// No-ops for a Valkey backend (`cleanup()` returns `None`): Valkey
    /// state expires by TTLs and deadline-scored trims, and the one key
    /// without a TTL, each namespace's id sequence, never grows.
    fn cleanup_and_record_state(rule: &CompiledRule, now_ms: u64) {
        let Some(report) = rule.backend.cleanup(now_ms, CLEANUP_SCAN_LIMIT) else {
            return;
        };
        record_cleanup_metrics(&rule.name, report);
    }

    /// Reclaim idle state on each hierarchy backend. Same scan as a rule:
    /// in-process ledgers drop expired reservations, Valkey returns `None`.
    fn cleanup_hierarchy(&self, now_ms: u64) {
        let Some(hierarchy) = &self.hierarchy else {
            return;
        };
        for level in hierarchy {
            let Some(report) = level.backend.cleanup(now_ms, CLEANUP_SCAN_LIMIT) else {
                continue;
            };
            record_cleanup_metrics(level.metric_rule, report);
        }
    }

    /// Record metrics and holds for an admitted reservation.
    fn record_admission(
        ctx: &mut HttpFilterContext<'_>,
        rule_index: usize,
        rule: &CompiledRule,
        admitted: AdmittedReservation,
    ) {
        record_request_metric(&rule.name, "admitted");
        record_reserved_metric(&rule.name, admitted.estimate);
        record_state_metrics(&rule.name, rule.backend.as_ref());
        record_accounting_admission(rule, "admitted", admitted.estimate, "reserved");
        // Spoofable inject / over_quota names are stripped once at match time
        // in `on_request` / `on_request_body` before estimation can return early.
        if let Some(holds) = ExchangeHolds::of(ctx) {
            holds.reservation = Some((admitted.reservation_id, admitted.key));
            holds.rule_index = Some(rule_index);
        }
    }

    /// Build the 429 rejection for a denied reservation, including the
    /// token-denominated rate limit headers.
    fn denied_action(rule: &CompiledRule, estimate: u64, retry_after_ms: u64, outcome: &'static str) -> FilterAction {
        record_request_metric(&rule.name, "denied");
        record_state_metrics(&rule.name, rule.backend.as_ref());
        record_accounting_admission(rule, "denied", estimate, outcome);
        let retry_secs = retry_after_ms.saturating_add(999) / 1000;
        let retry_secs = retry_secs.max(1);
        FilterAction::Reject(
            Rejection::status(429)
                .with_header("Retry-After", retry_secs.to_string())
                .with_header(HEADER_RATELIMIT_LIMIT_TOKENS, rule.backend.limit().to_string())
                .with_header(HEADER_RATELIMIT_REMAINING_TOKENS, "0")
                .with_header(HEADER_RATELIMIT_RESET, retry_secs.to_string()),
        )
    }

    /// Turn a completed `reserve()` call into the `on_request` result:
    /// record admission metadata/metrics, evaluate graduated tiers and
    /// inject headers (S1), hard-reject / soft-annotate
    /// on denial, or fail closed (503) on a backend error.
    #[expect(
        clippy::too_many_arguments,
        reason = "admission outcome needs rule, pending request, backend result, and policy"
    )]
    fn handle_reserve_outcome(
        ctx: &mut HttpFilterContext<'_>,
        rule_index: usize,
        rule: &CompiledRule,
        pending: PendingReservation,
        outcome: Result<BackendReserve, BackendError>,
        on_failure: BackendOnFailure,
    ) -> FilterAction {
        match outcome {
            Ok(BackendReserve::Admitted {
                reservation_id,
                estimate,
                usage_after,
                ..
            }) => Self::finish_admission(ctx, rule_index, rule, pending, reservation_id, estimate, usage_after),
            Ok(BackendReserve::Denied {
                retry_after_ms,
                reason,
                remaining,
            }) => Self::handle_denied_reservation(
                ctx,
                rule,
                &pending,
                &DeniedReservation {
                    retry_after_ms,
                    reason,
                    remaining,
                },
            ),
            Err(error) => Self::handle_reserve_backend_error(ctx, rule, pending.request_estimate, &error, on_failure),
        }
    }

    /// Record admission metadata/metrics and evaluate S1 tiers.
    #[expect(
        clippy::too_many_arguments,
        reason = "admission finish needs rule context, pending key/estimate, and backend admit fields"
    )]
    fn finish_admission(
        ctx: &mut HttpFilterContext<'_>,
        rule_index: usize,
        rule: &CompiledRule,
        pending: PendingReservation,
        reservation_id: u64,
        estimate: u64,
        usage_after: u64,
    ) -> FilterAction {
        let request_estimate = pending.request_estimate;
        Self::record_admission(
            ctx,
            rule_index,
            rule,
            AdmittedReservation {
                key: pending.key,
                reservation_id,
                estimate,
            },
        );
        ctx.record_ai_metadata(META_ESTIMATE, request_estimate.to_string());
        Self::evaluate_tiers(ctx, rule, usage_after);
        let ordered = !ctx.pre_read_mutations.is_empty();
        Self::queue_tier_headers(ctx, &rule.within_quota, ordered);
        record_admission_span(ctx, rule, request_estimate, "admitted");
        FilterAction::Continue
    }

    /// Fail closed when the admission backend errors.
    fn handle_reserve_backend_error(
        ctx: &mut HttpFilterContext<'_>,
        rule: &CompiledRule,
        estimate: u64,
        error: &BackendError,
        on_failure: BackendOnFailure,
    ) -> FilterAction {
        record_accounting_failure(rule, "reserve", error);
        if let BackendOnFailure::Open = on_failure
            && let Some(outcome) = fail_open_outcome(error)
        {
            record_fail_open_metric(rule, outcome);
            record_fail_open_accounting(rule, estimate, outcome, error);
            record_admission_span(ctx, rule, estimate, outcome);
            if let Some(holds) = ExchangeHolds::of(ctx) {
                holds.fail_open = Some(outcome);
            }
            tracing::warn!(
                rule = rule.name,
                outcome,
                "token_rate_limit: admission backend failure, forwarding without confirmed reservation"
            );
            return FilterAction::Continue;
        }
        record_backend_error_metric(&rule.name, rule.backend.backend_name(), error);
        record_admission_span(ctx, rule, estimate, "error");
        tracing::error!(
            error = backend_error_kind(error),
            rule = rule.name,
            "token_rate_limit: admission backend failed, failing closed"
        );
        FilterAction::Reject(Rejection::status(503))
    }

    /// Apply hard / soft enforcement when the algorithm denies a
    /// reservation (`ai#1241`).
    ///
    /// Soft only applies to [`DenialReason::WindowCapacity`] (token budget
    /// exhaustion). Protective denials (`InvalidKey`, `KeyCapacity`,
    /// `ReservationCapacity`) always hard-reject with 429 so soft cannot
    /// bypass those guards.
    fn handle_denied_reservation(
        ctx: &mut HttpFilterContext<'_>,
        rule: &CompiledRule,
        pending: &PendingReservation,
        denied: &DeniedReservation,
    ) -> FilterAction {
        let hard_outcome = denial_reason_outcome(denied.reason);
        let soft_eligible = denied.reason == DenialReason::WindowCapacity;
        let (result, message) = match (rule.enforcement, soft_eligible) {
            (EnforcementMode::Hard, _) | (_, false) => ("denied", "token_rate_limit: rejecting request (429)"),
            (EnforcementMode::Soft, true) => (
                "soft_over_quota",
                "token_rate_limit: soft over-quota, forwarding with annotation",
            ),
        };
        Self::log_denied_path(pending, rule, message);
        record_admission_span(ctx, rule, pending.request_estimate, result);
        if result == "denied" {
            return Self::denied_action(rule, pending.request_estimate, denied.retry_after_ms, hard_outcome);
        }
        // Soft forward without a reservation: the over-quota request is not
        // charged against the ledger and is not reconciled later.
        Self::soft_over_quota_action(ctx, rule, pending.request_estimate, denied.remaining, result)
    }

    /// Shared operational log line for a denied-reservation path.
    fn log_denied_path(pending: &PendingReservation, rule: &CompiledRule, message: &'static str) {
        tracing::info!(
            estimate = pending.request_estimate,
            key = %pending.key,
            rule = rule.name,
            "{message}"
        );
    }

    /// Forward an over-budget request under soft enforcement and annotate
    /// the upstream request. No reservation is stored, so response-phase
    /// reconciliation is a no-op and the forwarded traffic is not charged
    /// against the window.
    fn soft_over_quota_action(
        ctx: &mut HttpFilterContext<'_>,
        rule: &CompiledRule,
        estimate: u64,
        remaining: u64,
        result: &'static str,
    ) -> FilterAction {
        record_request_metric(&rule.name, result);
        record_state_metrics(&rule.name, rule.backend.as_ref());
        record_accounting_admission(rule, result, estimate, "budget_exhausted");

        // Spoofable inject / over_quota names were already stripped at match time.
        let ordered = !ctx.pre_read_mutations.is_empty();
        if let Some(over_quota) = &rule.over_quota {
            Self::annotate_over_quota(ctx, rule, over_quota, remaining, ordered);
        }
        FilterAction::Continue
    }

    /// Remaining/used values come from the denial snapshot, not static
    /// limit/zero placeholders.
    fn annotate_over_quota(
        ctx: &mut HttpFilterContext<'_>,
        rule: &CompiledRule,
        over_quota: &CompiledOverQuota,
        remaining: u64,
        ordered: bool,
    ) {
        Self::queue_tier_headers(ctx, &over_quota.headers, ordered);

        let used = rule.backend.limit().saturating_sub(remaining);
        if let Some(name) = &over_quota.remaining_header {
            Self::queue_dynamic_header(ctx, name, remaining, ordered);
        }
        if let Some(name) = &over_quota.used_header {
            Self::queue_dynamic_header(ctx, name, used, ordered);
        }
    }

    /// Queue removal of request header names (spoof stripping).
    fn strip_request_headers(ctx: &mut HttpFilterContext<'_>, names: &[HeaderName], ordered: bool) {
        for name in names {
            ctx.request_headers_to_remove.push(name.clone());
            if ordered {
                ctx.pre_read_mutations.push(TrustedHeaderMutation::Remove(name.clone()));
            }
        }
    }

    /// Strip spoofable inject / `over_quota` header names once a rule matches,
    /// before estimation can return early without reservation.
    fn strip_spoofable_headers(&self, ctx: &mut HttpFilterContext<'_>, rule: &CompiledRule) {
        let mut names = rule.inject_header_names.clone();
        for configured_rule in &self.rules {
            for (name, _) in &configured_rule.within_quota {
                if !names.contains(name) {
                    names.push(name.clone());
                }
            }
        }
        let ordered = !ctx.pre_read_mutations.is_empty();
        Self::strip_request_headers(ctx, &names, ordered);
    }

    /// Queue one dynamically computed request header (remaining/used).
    fn queue_dynamic_header(ctx: &mut HttpFilterContext<'_>, name: &HeaderName, value: u64, ordered: bool) {
        Self::queue_tier_headers(ctx, &[(name.clone(), http::HeaderValue::from(value))], ordered);
    }

    /// Evaluate graduated soft-limit tiers (proposal S1) and inject
    /// headers for every breached `inject` tier.
    ///
    /// Tiers are sorted by ascending `capacity` at compile time. We walk
    /// from lowest to highest, injecting headers for every tier whose
    /// threshold is at or below the current `usage_after`. The last tier
    /// pushed for a given header name wins (Rust's `request_headers_to_set`
    /// semantics), so a higher tier's header value naturally overrides a
    /// lower one for the same name — exactly the behavior the proposal
    /// specifies for overlapping header names across tiers.
    ///
    /// ## Client header stripping
    ///
    /// Spoofable inject header names are removed once at rule-match time
    /// (before estimation), so a client below threshold cannot spoof tier
    /// signals even when estimation returns early.
    ///
    /// ## Body-phase ordered mutations
    ///
    /// When the filter runs from `on_request_body` (body-dependent
    /// estimation strategies) and an earlier filter already activated
    /// the ordered `pre_read_mutations` log, injected headers are also
    /// pushed there so Core's pre-read replay applies them. This
    /// mirrors `state_owner_headers::queue_projection` and
    /// `agentic_loop::queue_continuation_header`.
    fn evaluate_tiers(ctx: &mut HttpFilterContext<'_>, rule: &CompiledRule, usage_after: u64) {
        if rule.tiers.is_empty() {
            return;
        }

        let ordered = !ctx.pre_read_mutations.is_empty();

        for tier in &rule.tiers {
            if usage_after < tier.capacity {
                break;
            }
            if let CompiledAction::Inject { headers } = &tier.action {
                counter!(
                    "praxis_trl_soft_tier_activations_total",
                    "rule" => rule.name.clone(),
                    "capacity" => tier.capacity.to_string(),
                )
                .increment(1);
                Self::queue_tier_headers(ctx, headers, ordered);
            }
        }
    }

    /// Push inject-tier headers into the grouped queue and, when the
    /// ordered pre-read mutation log is active, into that log as well.
    fn queue_tier_headers(ctx: &mut HttpFilterContext<'_>, headers: &[(HeaderName, http::HeaderValue)], ordered: bool) {
        for (name, value) in headers {
            ctx.request_headers_to_set.push((name.clone(), value.clone()));
            if ordered {
                ctx.pre_read_mutations
                    .push(TrustedHeaderMutation::Set(name.clone(), value.clone()));
            }
        }
    }

    /// Build the settlement for the rule reservation `on_request` held for
    /// this exchange, if there is one and its rule index still resolves --
    /// the shared precondition for [`Self::reconcile`].
    fn reconciliation_context(
        &self,
        ctx: &HttpFilterContext<'_>,
        holds: ExchangeHolds,
    ) -> Option<(ReconcileRequest, &CompiledRule)> {
        let (reservation_id, key) = holds.reservation?;
        let rule = holds.rule_index.and_then(|index| self.rules.get(index))?;
        let actual = self.actual_cost(ctx, rule);
        if actual.is_none() {
            tracing::trace!("token_rate_limit: no usable token usage metadata at end of stream, charging at estimate");
        }
        let request = ReconcileRequest {
            key,
            reservation_id,
            actual,
            now_ms: self.now_ms(),
        };
        Some((request, rule))
    }

    /// Record a missing shared-quota decision once for any response that has
    /// a rule or hierarchy reservation to reconcile. Soft rule denials can
    /// retain hierarchy reservations without retaining a rule reservation, so
    /// this check must run before [`Self::reconciliation_context`] returns.
    #[cfg(feature = "token-quota-filter")]
    fn record_missing_quota_decision(&self, ctx: &HttpFilterContext<'_>, holds: &ExchangeHolds) {
        if self.reconciliation_source != ReconciliationSource::SharedQuota
            || crate::token_quota::decision(ctx).is_some()
        {
            return;
        }
        let has_rule_reservation = holds.reservation.is_some();
        let has_hierarchy_reservation = !holds.hierarchy.is_empty();
        if !has_rule_reservation && !has_hierarchy_reservation {
            return;
        }
        let rule_name = holds
            .rule_index
            .and_then(|index| self.rules.get(index))
            .map_or("unknown", |rule| rule.name.as_str());
        tracing::warn!(
            rule = rule_name,
            "token_rate_limit: token quota policy produced no decision"
        );
        counter!("praxis_trl_quota_source_missing_total", "rule" => rule_name.to_owned()).increment(1);
    }

    /// Reconcile a prior reservation against actual usage, if known.
    ///
    /// No-ops if `holds` has no reservation or originating rule index --
    /// reservation stands as final rather than guessing.
    ///
    /// In-process state reconciles synchronously and immediately (cheap,
    /// no I/O). A Valkey backend instead enqueues the reconciliation onto
    /// a background worker (see `valkey::ValkeySlidingWindowBackend`/
    /// `valkey::ValkeyTokenBucketBackend`) so the response is never held
    /// up on a network round-trip that has no bearing on whether *this*
    /// request was admitted.
    fn reconcile(&self, ctx: &HttpFilterContext<'_>, holds: ExchangeHolds) {
        let Some((request, rule)) = self.reconciliation_context(ctx, holds) else {
            return;
        };
        if let Some(actual) = request.actual {
            record_actual_cost(ctx, actual);
        }

        if let Some(settlement) = rule.backend.reconcile_sync(&request) {
            record_settlement_metrics(&rule.name, &settlement);
            record_state_metrics(&rule.name, rule.backend.as_ref());
            record_accounting_settlement(&rule.name, rule.backend.as_ref(), &settlement);
            tracing::debug!(
                ?settlement,
                rule = rule.name,
                "token_rate_limit: reconciled reservation against actual usage"
            );
            return;
        }
        if let Err(error) = rule.backend.enqueue_reconcile(request) {
            record_backend_error_metric(&rule.name, rule.backend.backend_name(), &error);
            record_accounting_failure(rule, "enqueue_reconcile", &error);
            tracing::error!(%error, rule = rule.name, "token_rate_limit: failed to enqueue reconciliation");
        }
    }
}

/// Accept only successfully evaluated PPE quota decisions.
#[cfg(feature = "token-quota-filter")]
fn shared_quota_cost(decision: crate::token_quota::TokenQuotaDecision) -> Option<u64> {
    if decision.status != TokenQuotaResultStatus::Evaluated {
        tracing::trace!(
            status = decision.status.as_str(),
            "token_rate_limit: token quota decision was not evaluated"
        );
    }
    (decision.status == TokenQuotaResultStatus::Evaluated)
        .then_some(decision.value)
        .flatten()
}

/// Denial details from a completed `reserve()`, bundled so
/// [`TokenRateLimitFilter::handle_denied_reservation`] stays within
/// clippy's argument-count budget.
#[derive(Clone, Copy)]
struct DeniedReservation {
    /// Conservative delay before another admission attempt.
    retry_after_ms: u64,
    /// Why admission failed.
    reason: DenialReason,
    /// Remaining token balance at denial time.
    remaining: u64,
}

/// Bundle for the budget key and computed estimate awaiting a backend
/// `reserve()` call, keeping [`TokenRateLimitFilter::handle_reserve_outcome`]
/// within clippy's argument-count budget.
struct PendingReservation {
    /// The budget key this reservation will use.
    key: String,
    /// The computed token estimate for this request.
    request_estimate: u64,
}

/// The bucket key, reservation ID, and estimate an admitted
/// [`BackendReserve::Admitted`] carries, bundled so
/// [`TokenRateLimitFilter::record_admission`] stays within clippy's
/// argument-count budget.
struct AdmittedReservation {
    /// The budget key this reservation was admitted under.
    key: String,
    /// The backend-issued reservation ID, stashed for later reconciliation.
    reservation_id: u64,
    /// Tokens reserved at admission (the rule's computed estimate, echoed
    /// back by the backend).
    estimate: u64,
}

/// What this filter instance holds for the current exchange, kept in
/// `filter_state` from admission until the response completes, when it is
/// settled and dropped.
#[derive(Debug, Default)]
struct ExchangeHolds {
    /// The admitting rule's reservation, as (reservation ID, bucket key).
    reservation: Option<(u64, String)>,
    /// Index into the filter's rules of the rule that admitted the request,
    /// whose weights price actual usage for every hold. Also set without a
    /// reservation when a request forwarded without one keeps its hierarchy
    /// holds.
    rule_index: Option<usize>,
    /// Hierarchy reservations, as (reservation ID, bucket key), in level
    /// order (org, team, user).
    hierarchy: Vec<(u64, String)>,
    /// Outcome of an explicit fail-open admission (`bypassed` or
    /// `unconfirmed`), which holds no reservation.
    fail_open: Option<&'static str>,
}

impl ExchangeHolds {
    /// This exchange's holds, created empty on first use. `None` only
    /// outside a pipeline, where the context has no filter ID to key state by.
    fn of<'a>(ctx: &'a mut HttpFilterContext<'_>) -> Option<&'a mut Self> {
        if ctx.get_filter_state::<Self>().is_none() {
            ctx.insert_filter_state(Self::default());
        }
        ctx.get_filter_state_mut::<Self>()
    }
}

/// Count an admission outcome using the issue #883 bounded label contract.
fn record_request_metric(rule_name: &str, result: &'static str) {
    counter!(
        "praxis_trl_requests_total",
        "result" => result,
        "rule" => rule_name.to_owned(),
    )
    .increment(1);
}

/// Count one request rejected before admission because no trusted
/// subject could be resolved; `praxis_trl_requests_total` describes
/// budget decisions only.
fn record_unauthenticated_metric(rule_name: &str) {
    counter!("praxis_trl_unauthenticated_total", "rule" => rule_name.to_owned()).increment(1);
}

/// Count tokens reserved at admission.
fn record_reserved_metric(rule_name: &str, estimate: u64) {
    counter!("praxis_trl_tokens_reserved_total", "rule" => rule_name.to_owned()).increment(estimate);
}

/// Map backend failures to the bounded Prometheus label vocabulary.
fn backend_error_kind(error: &BackendError) -> &'static str {
    match error {
        BackendError::Unavailable(_) => "unavailable",
        BackendError::Unconfirmed(_) => "unconfirmed",
        BackendError::InvalidResponse => "invalid_response",
        BackendError::ConfigurationMismatch => "configuration_mismatch",
    }
}

/// Classify an expected backend failure without claiming that a dispatched
/// mutation was not applied. Only connection/pool failures that occur before
/// dispatch are bypassed; malformed or ambiguous replies remain unconfirmed.
fn fail_open_outcome(error: &BackendError) -> Option<&'static str> {
    match error {
        BackendError::Unavailable(_) => Some("bypassed"),
        BackendError::Unconfirmed(_) | BackendError::InvalidResponse => Some("unconfirmed"),
        BackendError::ConfigurationMismatch => None,
    }
}

/// Count an explicit fail-open admission with bounded labels.
fn record_fail_open_metric(rule: &CompiledRule, outcome: &'static str) {
    counter!(
        "praxis_trl_fail_open_admissions_total",
        "backend" => rule.backend.backend_name(),
        "outcome" => outcome,
        "rule" => rule.name.clone(),
    )
    .increment(1);
}

/// Emit a privacy-safe accounting record for a fail-open admission.
fn record_fail_open_accounting(rule: &CompiledRule, estimate: u64, outcome: &'static str, error: &BackendError) {
    tracing::warn!(
        target: "praxis_ai::token_rate_limit::accounting",
        phase = "admission",
        rule = rule.name,
        algorithm = rule.backend.algorithm_name(),
        backend = rule.backend.backend_name(),
        result = outcome,
        outcome,
        error = backend_error_kind(error),
        estimate,
        "token rate limit fail-open admission"
    );
}

/// Emit a privacy-safe fail-open accounting record for a hierarchy level.
fn record_hierarchy_fail_open(
    level: &CompiledHierarchyLevel,
    estimate: u64,
    outcome: &'static str,
    error: &BackendError,
) {
    counter!(
        "praxis_trl_fail_open_admissions_total",
        "backend" => level.backend.backend_name(),
        "outcome" => outcome,
        "rule" => level.metric_rule,
    )
    .increment(1);
    tracing::warn!(
        target: "praxis_ai::token_rate_limit::accounting",
        phase = "hierarchy_admission",
        rule = level.metric_rule,
        level = level.name,
        algorithm = level.backend.algorithm_name(),
        backend = level.backend.backend_name(),
        result = outcome,
        outcome,
        error = backend_error_kind(error),
        estimate,
        "token rate limit hierarchy fail-open admission"
    );
}

/// Count one bounded backend failure.
fn record_backend_error_metric(rule_name: &str, backend: &'static str, error: &BackendError) {
    counter!(
        "praxis_trl_backend_errors_total",
        "backend" => backend,
        "error" => backend_error_kind(error),
        "rule" => rule_name.to_owned(),
    )
    .increment(1);
}

/// Emit gauges/counters for one rule's cleanup pass.
fn record_cleanup_metrics(rule_name: &str, report: CleanupReport) {
    if report.orphaned > 0 {
        counter!("praxis_trl_reservations_total", "result" => "orphaned", "rule" => rule_name.to_owned())
            .increment(report.orphaned as u64);
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "metrics gauges use f64, bounded by config caps in practice"
    )]
    {
        gauge!("praxis_trl_reservations_active", "rule" => rule_name.to_owned()).set(report.active_reservations as f64);
        gauge!("praxis_trl_active_keys", "rule" => rule_name.to_owned()).set(report.active_keys as f64);
    }
}

/// Emit counters for a completed synchronous (in-process) reconciliation.
fn record_settlement_metrics(rule_name: &str, settlement: &BackendSettlement) {
    if let BackendSettlement::Applied {
        actual,
        refund,
        overage,
    } = *settlement
    {
        counter!("praxis_trl_reservations_total", "result" => "reconciled", "rule" => rule_name.to_owned())
            .increment(1);
        counter!("praxis_trl_tokens_reconciled_total", "rule" => rule_name.to_owned()).increment(actual);
        counter!("praxis_trl_tokens_refunded_total", "rule" => rule_name.to_owned()).increment(refund);
        counter!("praxis_trl_tokens_overage_total", "rule" => rule_name.to_owned()).increment(overage);
    }
}

/// Publish the latest rule-level gauges without backend I/O.
fn record_state_metrics(rule_name: &str, backend: &dyn TokenRateLimitStateBackend) {
    let snapshot = backend.snapshot();
    #[expect(
        clippy::cast_precision_loss,
        reason = "metrics gauges use f64; configured capacities and reservation counts are bounded"
    )]
    {
        gauge!(
            "praxis_trl_budget_remaining",
            "algorithm" => backend.algorithm_name(),
            "rule" => rule_name.to_owned(),
        )
        .set(snapshot.budget_remaining as f64);
        gauge!("praxis_trl_reservations_active", "rule" => rule_name.to_owned())
            .set(snapshot.active_reservations as f64);
        gauge!("praxis_trl_active_keys", "rule" => rule_name.to_owned()).set(snapshot.active_keys as f64);
    }
}

/// Emit one bounded admission accounting record on its dedicated target.
fn record_accounting_admission(rule: &CompiledRule, result: &'static str, estimate: u64, outcome: &'static str) {
    tracing::info!(
        target: "praxis_ai::token_rate_limit::accounting",
        phase = "admission",
        rule = rule.name,
        algorithm = rule.backend.algorithm_name(),
        backend = rule.backend.backend_name(),
        result,
        estimate,
        outcome,
        "token rate limit accounting"
    );
}

/// Emit one bounded synchronous-settlement accounting record.
fn record_accounting_settlement(
    rule_name: &str,
    backend: &dyn TokenRateLimitStateBackend,
    settlement: &BackendSettlement,
) {
    if let BackendSettlement::Applied {
        actual,
        refund,
        overage,
    } = *settlement
    {
        tracing::info!(
            target: "praxis_ai::token_rate_limit::accounting",
            phase = "reconciliation",
            rule = rule_name,
            algorithm = backend.algorithm_name(),
            backend = backend.backend_name(),
            result = "applied",
            actual,
            refund,
            overage,
            "token rate limit accounting"
        );
    }
}

/// Emit a bounded accounting failure without request or user identifiers.
fn record_accounting_failure(rule: &CompiledRule, operation: &'static str, error: &BackendError) {
    tracing::warn!(
        target: "praxis_ai::token_rate_limit::accounting",
        phase = operation,
        rule = rule.name,
        algorithm = rule.backend.algorithm_name(),
        backend = rule.backend.backend_name(),
        result = "failed",
        error = backend_error_kind(error),
        "token rate limit accounting"
    );
}

/// Emit counters, gauges, and the accounting line for one hierarchy settlement.
fn record_hierarchy_settlement(level: &CompiledHierarchyLevel, settlement: &BackendSettlement) {
    record_settlement_metrics(level.metric_rule, settlement);
    record_state_metrics(level.metric_rule, level.backend.as_ref());
    record_accounting_settlement(level.metric_rule, level.backend.as_ref(), settlement);
    tracing::debug!(
        ?settlement,
        level = level.name,
        "token_rate_limit: hierarchy reconciled"
    );
}

/// Attach the bounded admission decision to this request's trace.
#[cfg(feature = "opentelemetry")]
fn record_admission_span(ctx: &mut HttpFilterContext<'_>, rule: &CompiledRule, estimate: u64, decision: &'static str) {
    record_named_admission_span(ctx, &rule.name, rule.backend.algorithm_name(), estimate, decision);
}

/// Attach a hierarchy or rule admission decision to this request's trace.
#[cfg(feature = "opentelemetry")]
fn record_named_admission_span(
    ctx: &mut HttpFilterContext<'_>,
    rule_name: &str,
    algorithm: &'static str,
    estimate: u64,
    decision: &'static str,
) {
    ctx.extensions.insert(crate::opentelemetry::token_rate_limit_span(
        rule_name, algorithm, estimate, decision,
    ));
}

/// No-op when semantic tracing is not compiled in.
#[cfg(not(feature = "opentelemetry"))]
fn record_admission_span(
    _ctx: &mut HttpFilterContext<'_>,
    _rule: &CompiledRule,
    _estimate: u64,
    _decision: &'static str,
) {
}

/// No-op when semantic tracing is not compiled in.
#[cfg(not(feature = "opentelemetry"))]
fn record_named_admission_span(
    _ctx: &mut HttpFilterContext<'_>,
    _rule_name: &str,
    _algorithm: &'static str,
    _estimate: u64,
    _decision: &'static str,
) {
}

/// Complete the request span with actual cost when provider usage exists.
#[cfg(feature = "opentelemetry")]
fn record_actual_cost(ctx: &HttpFilterContext<'_>, actual: u64) {
    if let Some(span) = ctx.extensions.get::<crate::opentelemetry::TokenRateLimitSpan>() {
        span.record_actual(actual);
    }
}

/// No-op when semantic tracing is not compiled in.
#[cfg(not(feature = "opentelemetry"))]
fn record_actual_cost(_ctx: &HttpFilterContext<'_>, _actual: u64) {}

#[async_trait]
impl HttpFilter for TokenRateLimitFilter {
    fn name(&self) -> &'static str {
        "token_rate_limit"
    }

    fn request_body_access(&self) -> BodyAccess {
        if self.needs_body {
            BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
        } else {
            BodyAccess::None
        }
    }

    fn request_body_mode(&self) -> BodyMode {
        if self.needs_body {
            BodyMode::StreamBuffer {
                max_bytes: Some(MAX_ESTIMATION_BODY_BYTES),
            }
        } else {
            BodyMode::Stream
        }
    }

    fn response_body_access(&self) -> BodyAccess {
        BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
    }

    fn response_body_mode(&self) -> BodyMode {
        BodyMode::Stream
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if self.needs_body {
            return Ok(FilterAction::Continue);
        }
        let now_ms = self.now_ms();
        let Some((rule_index, rule)) = self.matching_rule(&ctx.request.headers) else {
            return Ok(FilterAction::Continue);
        };
        // Strip before estimation so a fallback-free early Continue cannot
        // forward client-spoofed inject / over_quota headers.
        self.strip_spoofable_headers(ctx, rule);
        Self::cleanup_and_record_state(rule, now_ms);
        self.cleanup_hierarchy(now_ms);
        let Some(estimate) = rule.estimation.estimate(&ctx.request.headers, None) else {
            return Ok(FilterAction::Continue);
        };
        Ok(self
            .admit_estimated(ctx, rule_index, rule, estimate, now_ms, None)
            .await)
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream || !self.needs_body {
            return Ok(FilterAction::Continue);
        }
        let now_ms = self.now_ms();
        let Some((rule_index, rule)) = self.matching_rule(&ctx.request.headers) else {
            return Ok(FilterAction::Continue);
        };
        // Strip before estimation so a fallback-free early Continue cannot
        // forward client-spoofed inject / over_quota headers.
        self.strip_spoofable_headers(ctx, rule);
        Self::cleanup_and_record_state(rule, now_ms);
        self.cleanup_hierarchy(now_ms);
        let body_probe = parse_body_probe(body);
        let Some(estimate) = rule.estimation.estimate(&ctx.request.headers, body_probe.as_ref()) else {
            return Ok(FilterAction::Continue);
        };
        Ok(self
            .admit_estimated(ctx, rule_index, rule, estimate, now_ms, body_probe.as_ref())
            .await)
    }

    async fn on_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        _body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if end_of_stream {
            if let Some(mut holds) = ctx.remove_filter_state::<ExchangeHolds>() {
                #[cfg(feature = "token-quota-filter")]
                self.record_missing_quota_decision(ctx, &holds);
                if let Some(hierarchy) = &self.hierarchy {
                    let rule = holds.rule_index.and_then(|index| self.rules.get(index));
                    let actual = rule.and_then(|rule| self.actual_cost(ctx, rule));
                    reconcile_hierarchy(hierarchy, std::mem::take(&mut holds.hierarchy), actual, self.now_ms());
                }
                self.reconcile(ctx, holds);
            }
            ctx.filter_metadata.remove(META_ESTIMATE);
            #[cfg(feature = "opentelemetry")]
            ctx.extensions.remove::<crate::opentelemetry::TokenRateLimitSpan>();
        }
        Ok(FilterAction::Continue)
    }
}

/// Convert a verified subject into a fixed-size, non-identifying backend key.
#[cfg(test)]
fn subject_bucket_key(subject: &str) -> String {
    keys::opaque_part("subject", subject.as_bytes())
}

/// Parse the bounded request body fields used by estimation strategies.
fn parse_body_probe(body: &Option<Bytes>) -> Option<BodyProbe> {
    body.as_ref().and_then(|raw| serde_json::from_slice(raw).ok())
}

/// Expand one `${ENV_VAR}` reference in a backend URL, if present.
///
/// Takes an explicit lookup function (rather than calling
/// [`std::env::var`] directly) so tests can exercise both branches
/// without mutating real process-global environment state.
fn expand_backend_url_with(
    url: &str,
    lookup: impl Fn(&str) -> Result<String, std::env::VarError>,
) -> Result<String, FilterError> {
    let Some(start) = url.find("${") else {
        return Ok(url.to_owned());
    };
    let Some(name) = url.strip_prefix("${").and_then(|value| value.strip_suffix('}')) else {
        return Err("token_rate_limit: backend.url supports one complete ${ENV_VAR} reference".into());
    };
    if start != 0 || name.contains("${") {
        return Err("token_rate_limit: backend.url supports one complete ${ENV_VAR} reference".into());
    }
    if name.is_empty()
        || !name
            .bytes()
            .enumerate()
            .all(|(index, byte)| byte == b'_' || byte.is_ascii_uppercase() || (index > 0 && byte.is_ascii_digit()))
    {
        return Err("token_rate_limit: backend.url contains an invalid environment variable reference".into());
    }
    lookup(name).map_err(|_error| "token_rate_limit: backend.url environment variable is not set".into())
}

/// Parse a simple `<number><unit>` duration (`ms`, `s`, `m`, `h`) into
/// milliseconds, as used by `window` and `reservation_timeout`.
fn parse_duration_ms(value: &str) -> Result<u64, FilterError> {
    let value = value.trim();
    let (number, multiplier) = if let Some(value) = value.strip_suffix("ms") {
        (value, 1_u64)
    } else if let Some(value) = value.strip_suffix('s') {
        (value, 1_000_u64)
    } else if let Some(value) = value.strip_suffix('m') {
        (value, 60_000_u64)
    } else if let Some(value) = value.strip_suffix('h') {
        (value, 3_600_000_u64)
    } else {
        return Err(format!("token_rate_limit: invalid duration '{value}'").into());
    };
    let amount = number
        .parse::<u64>()
        .map_err(|error| format!("token_rate_limit: invalid duration '{value}': {error}"))?;
    let millis = amount
        .checked_mul(multiplier)
        .ok_or("token_rate_limit: duration overflow")?;
    if millis == 0 {
        return Err("token_rate_limit: duration must be positive".into());
    }
    Ok(millis)
}

/// Parse one finite backend timeout and keep all network work bounded.
fn parse_backend_timeout(
    value: Option<&str>,
    name: &str,
    default: std::time::Duration,
) -> Result<std::time::Duration, FilterError> {
    let Some(value) = value else {
        return Ok(default);
    };
    let millis = parse_duration_ms(value).map_err(|error| format!("token_rate_limit: backend.{name}: {error}"))?;
    if millis > 60_000 {
        return Err(format!("token_rate_limit: backend.{name} must not exceed 60s").into());
    }
    Ok(std::time::Duration::from_millis(millis))
}

impl std::fmt::Debug for TokenRateLimitFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenRateLimitFilter")
            .field("rules", &self.rules.iter().map(|rule| &rule.name).collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

/// White-box tests that construct a [`CompiledRule`] directly with a
/// purpose-built [`backend::TokenRateLimitStateBackend`], for behavior
/// unreachable through [`TokenRateLimitFilter::from_config`] with any
/// real backend. Kept separate from `tests.rs`, which deliberately only
/// drives the filter through its public `HttpFilter` surface.
#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, reason = "tests")]
mod backend_injection_tests {
    use praxis_filter::HttpFilter as _;

    use super::{
        CompiledEstimation, CompiledRule, TokenRateLimitFilter,
        backend::{
            BackendError, BackendReserve, BackendSettlement, BackendSnapshot, ReconcileRequest, ReserveRequest,
            TokenRateLimitStateBackend,
        },
        backend_error_kind, record_backend_error_metric, record_fail_open_metric, record_request_metric,
        record_reserved_metric, record_settlement_metrics, record_state_metrics, record_unauthenticated_metric,
    };

    #[test]
    fn in_process_clock_uses_elapsed_time_and_valkey_clock_uses_unix_time() {
        let mut filter = TokenRateLimitFilter {
            rules: Vec::new(),
            needs_body: false,
            key_spec: super::CompiledKeySpec::global(),
            epoch: std::time::Instant::now() - std::time::Duration::from_secs(5),
            valkey_clock: false,
            hierarchy: None,
            reconciliation_source: super::ReconciliationSource::LegacyWeights,
            on_failure: super::config::BackendOnFailure::Closed,
        };
        assert!(
            (5_000..6_000).contains(&filter.now_ms()),
            "local ledgers use a monotonic elapsed clock"
        );
        filter.valkey_clock = true;
        assert!(
            filter.now_ms() > 1_000_000_000_000,
            "shared Valkey timestamps use Unix time"
        );
    }

    #[test]
    fn backend_error_metric_kind_uses_only_bounded_values() {
        assert_eq!(
            backend_error_kind(&BackendError::Unavailable("backend detail".to_owned())),
            "unavailable",
            "unavailable backend errors map to the unavailable label"
        );
        assert_eq!(
            backend_error_kind(&BackendError::Unconfirmed("reply was lost".to_owned())),
            "unconfirmed",
            "ambiguous dispatched operations map to the unconfirmed label"
        );
        assert_eq!(
            backend_error_kind(&BackendError::InvalidResponse),
            "invalid_response",
            "invalid backend responses map to the invalid_response label"
        );
        assert_eq!(
            backend_error_kind(&BackendError::ConfigurationMismatch),
            "configuration_mismatch",
            "configuration mismatches map to the configuration_mismatch label"
        );
    }

    /// A backend that admits every reservation but always fails to
    /// enqueue its reconciliation -- the one way
    /// [`TokenRateLimitFilter::reconcile`]'s enqueue-failure log line is
    /// reachable in production (a real Valkey-backed rule's
    /// background-worker channel saturated or its receiver gone), and
    /// impractical to drive there for real without either exhausting a
    /// live worker's 1024-deep channel or tearing down its receiver
    /// mid-test.
    struct EnqueueAlwaysFailsBackend;

    #[async_trait::async_trait]
    impl TokenRateLimitStateBackend for EnqueueAlwaysFailsBackend {
        async fn reserve(&self, _request: ReserveRequest) -> Result<BackendReserve, BackendError> {
            Ok(BackendReserve::Admitted {
                reservation_id: 1,
                estimate: 1,
                usage_after: 1,
                remaining: 0,
            })
        }

        async fn reconcile(&self, _request: ReconcileRequest) -> Result<BackendSettlement, BackendError> {
            panic!("not exercised by this test")
        }

        fn enqueue_reconcile(&self, _request: ReconcileRequest) -> Result<(), BackendError> {
            Err(BackendError::Unavailable("enqueue failed (test)".into()))
        }

        fn limit(&self) -> u64 {
            1
        }

        fn snapshot(&self) -> BackendSnapshot {
            BackendSnapshot {
                budget_remaining: 73,
                active_reservations: 2,
                active_keys: 3,
            }
        }

        fn backend_name(&self) -> &'static str {
            "test"
        }

        fn algorithm_name(&self) -> &'static str {
            "test"
        }
    }

    /// A fixed-estimate rule over [`EnqueueAlwaysFailsBackend`].
    fn enqueue_always_fails_rule(name: &str) -> CompiledRule {
        CompiledRule {
            name: name.to_owned(),
            matcher: None,
            backend: std::sync::Arc::new(EnqueueAlwaysFailsBackend),
            estimation: CompiledEstimation::Fixed { estimate: 1 },
            weights: super::TokenWeights::UNITY,
            tiers: Vec::new(),
            inject_header_names: Vec::new(),
            enforcement: super::EnforcementMode::Hard,
            within_quota: Vec::new(),
            over_quota: None,
        }
    }

    /// [`TokenRateLimitFilter::reconcile`] falls back to
    /// `enqueue_reconcile` when `reconcile_sync` returns `None` (the
    /// default, unimplemented by [`EnqueueAlwaysFailsBackend`]). When
    /// that enqueue itself fails, the error must be logged and
    /// swallowed, not propagated -- a reconciliation failure is never
    /// the inbound request's fault, so it must not affect the response
    /// already on its way out.
    #[tokio::test]
    async fn reconcile_logs_rather_than_propagates_an_enqueue_reconcile_failure() {
        let filter = TokenRateLimitFilter {
            rules: vec![enqueue_always_fails_rule("default")],
            needs_body: false,
            key_spec: super::CompiledKeySpec::global(),
            epoch: std::time::Instant::now(),
            valkey_clock: false,
            hierarchy: None,
            reconciliation_source: super::ReconciliationSource::LegacyWeights,
            on_failure: super::config::BackendOnFailure::Closed,
        };

        let req = crate::test_utils::make_request(http::Method::POST, "/v1/chat");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        // As in a pipeline, so the reservation held in `filter_state` reaches settlement.
        ctx.current_filter_id = Some(0);
        drop(filter.on_request(&mut ctx).await.unwrap());

        #[cfg(feature = "opentelemetry")]
        assert!(
            ctx.extensions
                .get::<crate::opentelemetry::TokenRateLimitSpan>()
                .is_some()
        );

        let mut body = None;
        drop(filter.on_response_body(&mut ctx, &mut body, true).await.unwrap());

        #[cfg(feature = "opentelemetry")]
        assert!(
            ctx.extensions
                .get::<crate::opentelemetry::TokenRateLimitSpan>()
                .is_none()
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one contract test verifies every metric family's label keys together"
    )]
    fn prometheus_contract_emits_all_issue_883_metric_families_with_bounded_labels() {
        let rule = enqueue_always_fails_rule("engineering");
        let recorder = metrics_util::debugging::DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        metrics::with_local_recorder(&recorder, || {
            record_request_metric(&rule.name, "admitted");
            record_request_metric(&rule.name, "denied");
            record_reserved_metric(&rule.name, 50);
            record_settlement_metrics(
                &rule.name,
                &BackendSettlement::Applied {
                    actual: 40,
                    refund: 10,
                    overage: 0,
                },
            );
            record_state_metrics(&rule.name, rule.backend.as_ref());
            record_backend_error_metric(
                &rule.name,
                rule.backend.backend_name(),
                &BackendError::Unavailable("test".to_owned()),
            );
            record_fail_open_metric(&rule, "bypassed");
            record_unauthenticated_metric(&rule.name);
        });

        let snapshot = snapshotter.snapshot().into_vec();
        let labels_for = |name: &str| {
            snapshot
                .iter()
                .filter(|(key, ..)| key.key().name() == name)
                .map(|(key, ..)| {
                    let mut labels = key
                        .key()
                        .labels()
                        .map(|label| label.key().to_owned())
                        .collect::<Vec<_>>();
                    labels.sort();
                    labels
                })
                .collect::<Vec<_>>()
        };

        assert_eq!(
            labels_for("praxis_trl_requests_total"),
            vec![vec!["result".to_owned(), "rule".to_owned()]; 2]
        );
        for name in [
            "praxis_trl_reservations_total",
            "praxis_trl_tokens_reserved_total",
            "praxis_trl_tokens_reconciled_total",
            "praxis_trl_tokens_refunded_total",
            "praxis_trl_tokens_overage_total",
            "praxis_trl_reservations_active",
            "praxis_trl_active_keys",
            "praxis_trl_unauthenticated_total",
        ] {
            assert_eq!(
                labels_for(name),
                if name == "praxis_trl_reservations_total" {
                    vec![vec!["result".to_owned(), "rule".to_owned()]]
                } else {
                    vec![vec!["rule".to_owned()]]
                },
                "wrong labels for {name}"
            );
        }
        assert_eq!(
            labels_for("praxis_trl_budget_remaining"),
            vec![vec!["algorithm".to_owned(), "rule".to_owned()]]
        );
        assert_eq!(
            labels_for("praxis_trl_backend_errors_total"),
            vec![vec!["backend".to_owned(), "error".to_owned(), "rule".to_owned()]]
        );
        assert_eq!(
            labels_for("praxis_trl_fail_open_admissions_total"),
            vec![vec!["backend".to_owned(), "outcome".to_owned(), "rule".to_owned()]]
        );
    }
}
