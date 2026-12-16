// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Forwarded identity headers for connector callouts, stable across agent-loop
//! rounds.

use std::{borrow::Cow, sync::Arc};

use http::{HeaderMap, HeaderName};
use praxis_filter::HttpFilterContext;

use super::tool_map::select_forward_headers;
use crate::callout_headers::effective_body_callout_headers;

/// Snapshot of the operator-forwarded identity headers captured on the initial
/// agent-loop round and carried into every later round.
///
/// Core's `iterative_request_router` isolates headers on every transitioned
/// step ("every transitioned step begins with empty headers"), so the live
/// request view an MCP connector forwards is empty from round two on — yet the
/// `policy` filter in the connector's `outbound_chain` resolves identity only
/// from the headers of the callout child request, and must see the identity
/// verified on the inbound request on every round to decide and mint tokens.
/// This snapshot takes the route `StateOwner` already uses: request extensions
/// carry it into each IRR step.
///
/// Values are captured once from the effective (post-trusted-mutation) header
/// view of the initial round — what ingress filters actually set, never raw
/// client input an earlier security filter removed or replaced. The model
/// cannot influence headers at all, and on later rounds the client cannot
/// inject values because the step request is synthetic and its header map is
/// empty. The value is request-scoped and never serialized into persisted
/// continuation state.
#[derive(Debug, Clone)]
pub(crate) struct ForwardedCalloutHeaders(Arc<HeaderMap>);

/// Select the configured forwarded headers, capturing them on the first round
/// and reusing the capture on every later agent-loop round.
///
/// On the initial round this computes the effective trusted header view,
/// selects the operator-configured `forward_headers` names from it, and stores
/// the selection as the [`ForwardedCalloutHeaders`] request extension. On every
/// later round the stored selection is returned unchanged, so the outbound
/// chain observes one stable identity view across the whole loop and the
/// connector's approval fingerprints cannot drift between rounds.
#[must_use]
pub(crate) fn forwarded_callout_headers(ctx: &mut HttpFilterContext<'_>, configured: &[HeaderName]) -> HeaderMap {
    if let Some(captured) = ctx.extensions.get::<ForwardedCalloutHeaders>() {
        return (*captured.0).clone();
    }
    let effective = effective_body_callout_headers(ctx, Cow::Borrowed(&ctx.request.headers));
    let selected = select_forward_headers(configured, &effective);
    // The borrow of `ctx` ends with `effective`; the capture is stored before
    // the selection is returned so every later round reuses it.
    ctx.extensions
        .insert(ForwardedCalloutHeaders(Arc::new(selected.clone())));
    selected
}

#[cfg(test)]
#[expect(clippy::expect_used, clippy::unwrap_used, reason = "tests")]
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
    fn first_round_captures_configured_headers_only() {
        let request = request_with_headers();
        let mut ctx = make_filter_context(&request);
        let selected = forwarded_callout_headers(&mut ctx, &configured());
        assert_eq!(selected.get(TENANT).unwrap(), "acme");
        assert_eq!(selected.get(SUBJECT).unwrap(), "alice");
        assert!(selected.get(HeaderName::from_static("x-not-forwarded")).is_none());
        assert!(ctx.extensions.get::<ForwardedCalloutHeaders>().is_some());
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
        let selected = forwarded_callout_headers(&mut ctx, &configured());
        assert_eq!(selected.get(TENANT).unwrap(), "trusted-tenant");
    }

    #[test]
    fn later_round_reuses_capture_when_step_headers_are_empty() {
        // Round one: the initial step still carries the client headers.
        let initial = request_with_headers();
        let mut first_ctx = make_filter_context(&initial);
        let first = forwarded_callout_headers(&mut first_ctx, &configured());
        let carried = std::mem::take(&mut first_ctx.extensions);

        // Round two: the transitioned IRR step begins with empty headers, and
        // only the request extensions carry across.
        let empty_step = make_request(Method::POST, "/v1/responses");
        let mut second_ctx = make_filter_context(&empty_step);
        second_ctx.extensions = carried;
        let second = forwarded_callout_headers(&mut second_ctx, &configured());
        assert_eq!(first, second);
        assert_eq!(second.get(TENANT).unwrap(), "acme");
        assert_eq!(second.get(SUBJECT).unwrap(), "alice");
    }

    #[test]
    fn later_round_ignores_new_live_values() {
        // The capture is authoritative once made: values appearing on a later
        // step's request cannot replace the identity captured at the trust
        // boundary.
        let initial = request_with_headers();
        let mut first_ctx = make_filter_context(&initial);
        let first = forwarded_callout_headers(&mut first_ctx, &configured());
        let carried = std::mem::take(&mut first_ctx.extensions);

        let mut later = make_request(Method::POST, "/v1/responses");
        later.headers.insert(TENANT, HeaderValue::from_static("forged"));
        let mut second_ctx = make_filter_context(&later);
        second_ctx.extensions = carried;
        let second = forwarded_callout_headers(&mut second_ctx, &configured());
        assert_eq!(first, second);
    }
}
