// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Forwarded identity headers for connector callouts, stable across agent-loop
//! rounds.

use std::{borrow::Cow, collections::HashMap, sync::Arc};

use http::{HeaderMap, HeaderName};
use praxis_filter::{HttpFilterContext, IterationState};

use super::tool_map::select_forward_headers;
use crate::callout_headers::effective_body_callout_headers;

/// Each connector's round-zero `forward_headers` selection, carried into every
/// later agent-loop round.
///
/// Core's `iterative_request_router` isolates headers on every transitioned
/// step ("every transitioned step begins with empty headers"), so the live
/// request view an MCP connector forwards is empty from round two on — yet the
/// `policy` filter in the connector's `outbound_chain` resolves identity only
/// from the headers of the callout child request, and must see the identity
/// verified on the inbound request on every round to decide and mint tokens.
/// These selections take the route `StateOwner` already uses: request
/// extensions carry them into each IRR step.
///
/// Each entry is keyed by the connector's own configured `forward_headers`
/// names and holds only that selection, so one connector never receives a
/// header outside its allowlist and nothing beyond configured names is
/// retained. Values are captured from the effective (post-trusted-mutation)
/// header view of the initial round — what ingress filters actually set, never
/// raw client input an earlier security filter removed or replaced. The model
/// cannot influence headers at all, on later rounds the client cannot inject
/// values because the step request is synthetic and its header map is empty,
/// and the map is request-scoped: it is never serialized into persisted
/// continuation state.
#[derive(Debug, Default)]
pub(crate) struct ForwardedCalloutHeaders(HashMap<Vec<HeaderName>, Arc<HeaderMap>>);

/// The enclosing agent loop's zero-indexed round, or `None` outside one.
#[must_use]
pub(crate) fn agent_iteration(ctx: &HttpFilterContext<'_>) -> Option<u32> {
    ctx.extensions.get::<IterationState>().map(IterationState::iteration)
}

/// Select this connector's configured forwarded headers, capturing the
/// round-zero selection and re-sending it on every later agent-loop round.
///
/// `iteration` is the enclosing loop's round ([`agent_iteration`]), or `None`
/// outside a loop. Only the caller's own operator-configured `forward_headers`
/// names are ever selected, so a pipeline running two connectors with different
/// lists never forwards a header outside the receiving connector's allowlist,
/// and an empty allowlist forwards — and retains — nothing. The selections are
/// keyed by configured names, so connectors never inherit each other's.
///
/// On round zero the live effective view is recomputed on every call and the
/// stored selection refreshed, so a filter ordered between two connectors can
/// still contribute headers. On later rounds the round-zero selection is
/// returned unchanged, so the outbound chain observes one stable identity view
/// across the whole loop and the connector's approval fingerprints cannot drift
/// between rounds. A later round with no round-zero capture falls back to the
/// live view without storing it, so an empty re-entry view cannot be pinned for
/// the rest of the loop. Outside a loop the live view never goes stale and is
/// used directly.
#[must_use]
pub(crate) fn forwarded_callout_headers(
    ctx: &mut HttpFilterContext<'_>,
    configured: &[HeaderName],
    iteration: Option<u32>,
) -> HeaderMap {
    let live = {
        let effective = effective_body_callout_headers(ctx, Cow::Borrowed(&ctx.request.headers));
        select_forward_headers(configured, &effective)
    };
    match iteration {
        // Outside a loop the live view cannot go stale; nothing to carry.
        None => live,
        // Round zero is the trust boundary: refresh the stored selection on
        // every call so a filter ordered after an earlier connector still
        // contributes headers to a later one.
        Some(0) => {
            if !configured.is_empty() {
                let selections = ctx.extensions.get_or_insert_with(ForwardedCalloutHeaders::default);
                selections.0.insert(policy_key(configured), Arc::new(live.clone()));
            }
            live
        },
        // Later rounds re-send the round-zero capture. A policy with no
        // round-zero capture (no connector ran there) falls back to the live
        // view without pinning it.
        Some(_) => {
            let key = policy_key(configured);
            ctx.extensions
                .get::<ForwardedCalloutHeaders>()
                .and_then(|selections| selections.0.get(&key))
                .map_or(live, |captured| (**captured).clone())
        },
    }
}

/// Stable map key for one connector's configured `forward_headers` names.
fn policy_key(configured: &[HeaderName]) -> Vec<HeaderName> {
    let mut key = configured.to_vec();
    key.sort_unstable_by(|left, right| left.as_str().cmp(right.as_str()));
    key.dedup();
    key
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
mod tests {
    use http::{HeaderValue, Method};
    use praxis_filter::{Request, TrustedHeaderMutation};

    use super::*;
    use crate::test_utils::{make_filter_context, make_request};

    const TENANT: HeaderName = HeaderName::from_static("x-tenant-id");
    const SUBJECT: HeaderName = HeaderName::from_static("x-user-id");

    fn configured() -> Vec<HeaderName> {
        vec![TENANT, SUBJECT]
    }

    fn request_with_headers() -> Request {
        let mut request = make_request(Method::POST, "/v1/responses");
        request.headers.insert(TENANT, HeaderValue::from_static("acme"));
        request.headers.insert(SUBJECT, HeaderValue::from_static("alice"));
        request.headers.insert(
            HeaderName::from_static("x-not-forwarded"),
            HeaderValue::from_static("secret"),
        );
        request
    }

    #[test]
    fn round_zero_captures_configured_headers_only() {
        let request = request_with_headers();
        let mut ctx = make_filter_context(&request);
        let selected = forwarded_callout_headers(&mut ctx, &configured(), Some(0));
        assert_eq!(selected.get(TENANT).unwrap(), "acme");
        assert_eq!(selected.get(SUBJECT).unwrap(), "alice");
        assert!(selected.get(HeaderName::from_static("x-not-forwarded")).is_none());
        let stored = ctx.extensions.get::<ForwardedCalloutHeaders>().unwrap();
        let entry = stored.0.get(&policy_key(&configured())).unwrap();
        assert_eq!(entry.get(TENANT).unwrap(), "acme");
    }

    #[test]
    fn capture_prefers_trusted_mutations_over_raw_client_input() {
        let request = request_with_headers();
        let mut ctx = make_filter_context(&request);
        // An earlier security filter replaced the raw ingress value; the
        // capture must record the trusted replacement, not the client value.
        ctx.pre_read_mutations.push(TrustedHeaderMutation::Set(
            TENANT,
            HeaderValue::from_static("trusted-tenant"),
        ));
        let selected = forwarded_callout_headers(&mut ctx, &configured(), Some(0));
        assert_eq!(selected.get(TENANT).unwrap(), "trusted-tenant");
    }

    #[test]
    fn round_zero_recomputes_so_later_filters_contribute() {
        // A filter ordered after the first connector's round-zero call can
        // still contribute headers to a later connector's round-zero call:
        // every round-zero call recomputes the live effective view.
        let request = request_with_headers();
        let mut ctx = make_filter_context(&request);
        let before = forwarded_callout_headers(&mut ctx, &[TENANT], Some(0));
        assert!(before.get(SUBJECT).is_none());

        ctx.pre_read_mutations.push(TrustedHeaderMutation::Set(
            SUBJECT,
            HeaderValue::from_static("late-alice"),
        ));
        let after = forwarded_callout_headers(&mut ctx, &configured(), Some(0));
        assert_eq!(after.get(SUBJECT).unwrap(), "late-alice");
        // The first policy's stored entry refreshes too, so it is not pinned
        // at its first round-zero value either.
        let stored = ctx.extensions.get::<ForwardedCalloutHeaders>().unwrap();
        assert_eq!(
            stored.0.get(&policy_key(&[TENANT])).unwrap().get(SUBJECT),
            None,
            "a policy retains only its own configured names"
        );
    }

    #[test]
    fn later_round_reuses_capture_when_step_headers_are_empty() {
        // Round zero: the initial step still carries the client headers.
        let initial = request_with_headers();
        let mut first_ctx = make_filter_context(&initial);
        let first = forwarded_callout_headers(&mut first_ctx, &configured(), Some(0));
        let carried = std::mem::take(&mut first_ctx.extensions);

        // Round one: the transitioned IRR step begins with empty headers, and
        // only the request extensions carry across.
        let empty_step = make_request(Method::POST, "/v1/responses");
        let mut second_ctx = make_filter_context(&empty_step);
        second_ctx.extensions = carried;
        let second = forwarded_callout_headers(&mut second_ctx, &configured(), Some(1));
        assert_eq!(first, second);
        assert_eq!(second.get(TENANT).unwrap(), "acme");
        assert_eq!(second.get(SUBJECT).unwrap(), "alice");
    }

    #[test]
    fn later_round_ignores_new_live_values() {
        // The capture is authoritative once round zero ends: values appearing
        // on a later step's request cannot replace the identity captured at
        // the trust boundary.
        let initial = request_with_headers();
        let mut first_ctx = make_filter_context(&initial);
        let first = forwarded_callout_headers(&mut first_ctx, &configured(), Some(0));
        let carried = std::mem::take(&mut first_ctx.extensions);

        let mut later = make_request(Method::POST, "/v1/responses");
        later.headers.insert(TENANT, HeaderValue::from_static("forged"));
        let mut second_ctx = make_filter_context(&later);
        second_ctx.extensions = carried;
        let second = forwarded_callout_headers(&mut second_ctx, &configured(), Some(1));
        assert_eq!(first, second);
    }

    #[test]
    fn each_connector_applies_its_own_allowlist() {
        // Two connector filters with different `forward_headers` store
        // independent selections; each selects only its own configured names.
        let request = request_with_headers();
        let mut ctx = make_filter_context(&request);

        let first = forwarded_callout_headers(&mut ctx, &[TENANT], Some(0));
        assert_eq!(first.keys().count(), 1);
        assert_eq!(first.get(TENANT).unwrap(), "acme");

        let second = forwarded_callout_headers(&mut ctx, &[SUBJECT], Some(0));
        assert_eq!(second.keys().count(), 1);
        assert_eq!(second.get(SUBJECT).unwrap(), "alice");
        assert!(
            second.get(TENANT).is_none(),
            "one connector's selection must not leak into another's"
        );

        // On a later round each still gets its own selection.
        let empty_step = make_request(Method::POST, "/v1/responses");
        let mut round_two = make_filter_context(&empty_step);
        round_two.extensions = std::mem::take(&mut ctx.extensions);
        let tenant = forwarded_callout_headers(&mut round_two, &[TENANT], Some(1));
        let subject = forwarded_callout_headers(&mut round_two, &[SUBJECT], Some(1));
        assert_eq!(tenant.get(TENANT).unwrap(), "acme");
        assert_eq!(subject.get(SUBJECT).unwrap(), "alice");
    }

    #[test]
    fn late_first_run_falls_back_to_live_without_pinning() {
        // A connector whose first run is a later round has no round-zero
        // capture: it reads the (empty) live view and must not pin that empty
        // selection for the rest of the loop.
        let empty_step = make_request(Method::POST, "/v1/responses");
        let mut ctx = make_filter_context(&empty_step);
        let late = forwarded_callout_headers(&mut ctx, &[SUBJECT], Some(1));
        assert!(late.is_empty());
        assert!(
            ctx.extensions.get::<ForwardedCalloutHeaders>().is_none(),
            "a late first run must not pin an empty selection"
        );
    }

    #[test]
    fn empty_allowlist_forwards_and_retains_nothing() {
        let request = request_with_headers();
        let mut ctx = make_filter_context(&request);
        assert!(forwarded_callout_headers(&mut ctx, &[], Some(0)).is_empty());
        // The trusted view is not retained on an empty allowlist, so no other
        // connector is affected either way: each captures its own selection.
        let selected = forwarded_callout_headers(&mut ctx, &[SUBJECT], Some(0));
        assert_eq!(selected.get(SUBJECT).unwrap(), "alice");
        let stored = ctx.extensions.get::<ForwardedCalloutHeaders>().unwrap();
        assert_eq!(stored.0.len(), 1, "only the non-empty policy is retained");
    }

    #[test]
    fn outside_a_loop_the_live_view_is_used_directly() {
        // Without an iterative router there are no rounds, so the live view
        // never goes stale and nothing is captured.
        let request = request_with_headers();
        let mut ctx = make_filter_context(&request);
        let selected = forwarded_callout_headers(&mut ctx, &configured(), None);
        assert_eq!(selected.get(TENANT).unwrap(), "acme");
        assert!(ctx.extensions.get::<ForwardedCalloutHeaders>().is_none());
    }
}
