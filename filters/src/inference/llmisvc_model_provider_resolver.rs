// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! `LLMISvc` model-provider resolver: rewrites publisher-ID body `model`
//! values to the short model name for `LLMISvc` / `KServe` routing while
//! leaving the routing header unchanged.

use async_trait::async_trait;
use bytes::Bytes;
use http::HeaderName;
use praxis_ai_apis::{RecordAiMetadata as _, json_body::replace_json_body};
use praxis_filter::{
    BodyAccess, BodyMode, FilterAction, FilterError, HttpFilter, HttpFilterContext, PendingHeaderResult, Rejection,
    builtins::http::payload_processing::config_validation::validate_max_body_bytes, parse_filter_config,
};
use serde::Deserialize;
use tracing::debug;

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Default header name for the routing model value (aligned with
/// [`super::ModelToHeaderFilter`]).
const DEFAULT_HEADER: &str = "X-Model";

/// Filter metadata key for the original publisher ID (for metering).
const META_PUBLISHER_ID: &str = "llmisvc_model_provider_resolver.publisher_id";

/// Prefix that identifies a `KServe` / `LLMISvc` publisher model ID.
const PUBLISHERS_PREFIX: &str = "publishers/";

/// Separator between the publisher path and the short model name.
const MODELS_SEPARATOR: &str = "/models/";

// -----------------------------------------------------------------------------
// Config
// -----------------------------------------------------------------------------

/// Deserialized YAML config for the `LLMISvc` model-provider resolver.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LlmisvcModelProviderResolverConfig {
    /// Request header that carries the publisher ID for `KServe` routing.
    ///
    /// Defaults to `X-Model` (same as `model_to_header`).
    #[serde(default = "default_header")]
    header: String,

    /// Optional hard request-body processing limit in bytes. Omit to inherit pipeline
    /// `max_request_bytes` and `max_buffer_bytes`; oversize bodies return HTTP 413 before parsing.
    #[serde(default)]
    max_body_bytes: Option<usize>,
}

/// Default header name.
fn default_header() -> String {
    DEFAULT_HEADER.to_owned()
}

// -----------------------------------------------------------------------------
// LlmisvcModelProviderResolverFilter
// -----------------------------------------------------------------------------

/// Rewrites publisher-ID body `model` values to the short model name for
/// `LLMISvc` / `KServe` routing; the routing header is left unchanged.
///
/// Reads the model name from the configured request header (default
/// `X-Model`, typically set by an earlier `model_to_header`). When that
/// value is a publisher ID (`publishers/.../models/<name>`), rewrite the
/// body `"model"` field to `<name>` only. The routing header is never
/// modified -- `KServe` routes on the publisher ID.
/// Pending trusted mutations override the original client header. Explicit
/// removals and ambiguous mutations never fall back to that client value.
///
/// If the header is absent/empty, or the body has no `"model"` field,
/// this filter is a no-op (it does not invent a body `"model"`). It relies on
/// an earlier validation owner to refuse repeated top-level `"model"` members,
/// so it rewrites a single, unambiguous field. `model_selection` supplies this
/// guarantee only for `POST /v1/chat/completions`. Other paths require
/// `model_to_header` or another documented validation owner.
///
/// Translation requires the entire body to parse as `serde_json::Value`.
/// Valid JSON with an out-of-range number such as an unrelated `1e400` is
/// forwarded unchanged. In a respect-client pipeline, selection accepts that
/// request, but the backend receives `publishers/ns/models/small` rather than
/// `small`; the routing header retains the public publisher ID.
///
/// Does **not** resolve `ExternalModel` / `ExternalProvider` CRDs, perform
/// weighted provider selection, rewrite `Host`, or inject credentials.
///
/// Request buffering inherits the pipeline's `max_request_bytes` and
/// `max_buffer_bytes`. Optional `max_body_bytes` is a hard processing limit:
/// bodies larger than it return HTTP 413 before parsing, independently of
/// other filters' buffer declarations. The limit applies to the body received
/// by this filter, before its own rewriting or enrichment.
///
/// Omitting the limit removes the former implicit 10 MiB filter cap; pipeline
/// limits still apply. Existing positive values remain valid and are now
/// enforced even when another filter requests a larger shared buffer. Zero
/// remains invalid; YAML `null` behaves like omission.
///
/// # YAML configuration
///
/// ```yaml
/// filter: llmisvc_model_provider_resolver
/// header: X-Model   # optional, defaults to X-Model
/// ```
///
/// # Example
///
/// ```ignore
/// use praxis_ai_filters::LlmisvcModelProviderResolverFilter;
///
/// let yaml = serde_yaml::Value::Null;
/// let filter = LlmisvcModelProviderResolverFilter::from_config(&yaml).unwrap();
/// assert_eq!(filter.name(), "llmisvc_model_provider_resolver");
/// ```
pub struct LlmisvcModelProviderResolverFilter {
    /// Header that carries the publisher ID used for `KServe` routing.
    header: HeaderName,

    /// Optional hard request-body processing limit, independent of shared buffering.
    max_body_bytes: Option<usize>,
}

impl LlmisvcModelProviderResolverFilter {
    /// Create from parsed YAML config.
    ///
    /// Accepts an optional `header` field (defaults to `X-Model`) and
    /// optional `max_body_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if config parsing fails, `header` is
    /// empty/invalid, or `max_body_bytes` is invalid.
    ///
    /// [`FilterError`]: praxis_filter::FilterError
    ///
    /// ```ignore
    /// use praxis_ai_filters::LlmisvcModelProviderResolverFilter;
    ///
    /// let yaml: serde_yaml::Value = serde_yaml::from_str("header: X-AI-Model").unwrap();
    /// let filter = LlmisvcModelProviderResolverFilter::from_config(&yaml).unwrap();
    /// assert_eq!(filter.name(), "llmisvc_model_provider_resolver");
    /// ```
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: LlmisvcModelProviderResolverConfig = parse_filter_config("llmisvc_model_provider_resolver", config)?;

        let header = cfg.header.trim();
        if header.is_empty() {
            return Err("llmisvc_model_provider_resolver: 'header' must not be empty".into());
        }
        let header: HeaderName = header
            .parse()
            .map_err(|e| format!("llmisvc_model_provider_resolver: invalid 'header' name: {e}"))?;
        if let Some(limit) = cfg.max_body_bytes {
            validate_max_body_bytes("llmisvc_model_provider_resolver", limit)?;
        }

        Ok(Box::new(Self {
            header,
            max_body_bytes: cfg.max_body_bytes,
        }))
    }

    /// Resolve model name from the routing header, rewrite publisher-ID
    /// body field when needed.
    fn rewrite_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<FilterAction, FilterError> {
        let Some(model_name) = header_model_name(ctx, &self.header) else {
            return Ok(FilterAction::Continue);
        };
        let Some(short_name) = llmisvc_short_model_name(&model_name) else {
            return Ok(FilterAction::Continue);
        };

        match rewrite_publisher_body_model(body, short_name, self.name())? {
            PublisherBodyRewrite::Noop => {},
            PublisherBodyRewrite::Matched { rewritten } => {
                ctx.record_ai_metadata(META_PUBLISHER_ID, model_name.as_str());
                if rewritten {
                    debug!(
                        original = %model_name,
                        rewritten = %short_name,
                        "LLMISvc: rewrote body model field for publisher ID"
                    );
                }
            },
        }

        Ok(FilterAction::Continue)
    }
}

#[async_trait]
impl HttpFilter for LlmisvcModelProviderResolverFilter {
    fn name(&self) -> &'static str {
        "llmisvc_model_provider_resolver"
    }

    async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer { max_bytes: None }
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }

        if self
            .max_body_bytes
            .is_some_and(|limit| body.as_ref().is_some_and(|raw| raw.len() > limit))
        {
            return Ok(FilterAction::Reject(Rejection::status(413)));
        }

        self.rewrite_body(ctx, body)
    }
}

// -----------------------------------------------------------------------------
// Private Utilities
// -----------------------------------------------------------------------------

/// Result of attempting to rewrite a publisher-ID body `"model"` field.
enum PublisherBodyRewrite {
    /// Body was not a JSON object with a `"model"` field.
    Noop,
    /// Body `"model"` matched the publisher ID; `rewritten` is `false`
    /// when the short name was already present.
    Matched {
        /// Whether the serialized body was updated.
        rewritten: bool,
    },
}

/// Rewrite an existing body `"model"` field to `short_name` when present.
fn rewrite_publisher_body_model(
    body: &mut Option<Bytes>,
    short_name: &str,
    filter_name: &'static str,
) -> Result<PublisherBodyRewrite, FilterError> {
    let Some(raw) = body.as_ref() else {
        return Ok(PublisherBodyRewrite::Noop);
    };

    let mut value: serde_json::Value = match serde_json::from_slice(raw) {
        Ok(v) => v,
        Err(_) => return Ok(PublisherBodyRewrite::Noop),
    };

    let Some(obj) = value.as_object_mut() else {
        return Ok(PublisherBodyRewrite::Noop);
    };

    if !obj.contains_key("model") {
        return Ok(PublisherBodyRewrite::Noop);
    }

    if obj.get("model").and_then(serde_json::Value::as_str) == Some(short_name) {
        return Ok(PublisherBodyRewrite::Matched { rewritten: false });
    }

    obj.insert("model".to_owned(), serde_json::Value::String(short_name.to_owned()));

    replace_json_body(body, &value, filter_name, "model").map_err(|e| -> FilterError {
        format!("{filter_name}: failed to re-serialize rewritten request body: {e}").into()
    })?;

    Ok(PublisherBodyRewrite::Matched { rewritten: true })
}

/// Resolve the routing identity after trusted mutations, before the client header.
fn header_model_name(ctx: &HttpFilterContext<'_>, header: &HeaderName) -> Option<String> {
    let value = match ctx.pending_header_value(header).ok()? {
        PendingHeaderResult::Value(value) => Some(value),
        PendingHeaderResult::Removed => None,
        PendingHeaderResult::Absent => {
            // Core's public resolver returns None for both absent and removed.
            // Only fall back to the client if no trusted mutation mentioned it.
            let touched = ctx
                .prior_pre_read_mutations
                .iter()
                .chain(&ctx.pre_read_mutations)
                .any(|mutation| mutation.matches_header(header));
            if touched {
                ctx.resolve_trusted_header(header).ok()?
            } else {
                ctx.request.headers.get(header)?.to_str().ok().map(str::to_owned)
            }
        },
    }?;
    let trimmed = value.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

/// Extract the short model name from a `KServe` publisher ID.
///
/// Require `publishers/` prefix, then take the segment after the first
/// `/models/` when non-empty.
fn llmisvc_short_model_name(model_name: &str) -> Option<&str> {
    if !model_name.starts_with(PUBLISHERS_PREFIX) {
        return None;
    }
    let (_, short_name) = model_name.split_once(MODELS_SEPARATOR)?;
    if short_name.is_empty() { None } else { Some(short_name) }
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
mod tests {
    use std::borrow::Cow;

    use http::HeaderValue;

    use super::*;

    fn filter_default() -> Box<dyn HttpFilter> {
        LlmisvcModelProviderResolverFilter::from_config(&serde_yaml::Value::Null).unwrap()
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercise removal and ambiguity for both prior and current mutation logs"
    )]
    fn trusted_removal_or_ambiguity_masks_original_header() {
        use praxis_filter::TrustedHeaderMutation;

        let mut req = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
        let header = HeaderName::from_static("x-model");
        req.headers
            .insert(header.clone(), "publishers/ns/models/spoof".parse().unwrap());
        for prior in [false, true] {
            let mut ctx = crate::test_utils::make_filter_context(&req);
            let mutations = if prior {
                &mut ctx.prior_pre_read_mutations
            } else {
                &mut ctx.pre_read_mutations
            };
            mutations.push(TrustedHeaderMutation::Remove(header.clone()));
            assert_eq!(header_model_name(&ctx, &header), None, "removal masks original");
            let mutations = if prior {
                &mut ctx.prior_pre_read_mutations
            } else {
                &mut ctx.pre_read_mutations
            };
            mutations.push(TrustedHeaderMutation::Add(
                header.clone(),
                "publishers/ns/models/a".into(),
            ));
            mutations.push(TrustedHeaderMutation::Add(
                header.clone(),
                "publishers/ns/models/b".into(),
            ));
            assert_eq!(
                header_model_name(&ctx, &header),
                None,
                "ambiguity cannot recover client value"
            );
        }
    }

    #[test]
    fn pending_mutations_override_prior_selection_and_original_header() {
        use praxis_filter::TrustedHeaderMutation;

        let mut req = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
        let header = HeaderName::from_static("x-model");
        req.headers
            .insert(header.clone(), "publishers/ns/models/spoof".parse().unwrap());
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.prior_pre_read_mutations.push(TrustedHeaderMutation::Set(
            header.clone(),
            "publishers/ns/models/prior".parse().unwrap(),
        ));
        assert_eq!(
            header_model_name(&ctx, &header).as_deref(),
            Some("publishers/ns/models/prior")
        );
        ctx.request_headers_to_remove.push(header.clone());
        assert_eq!(header_model_name(&ctx, &header), None);
        ctx.request_headers_to_set
            .push((header.clone(), "publishers/ns/models/selected".parse().unwrap()));
        assert_eq!(
            header_model_name(&ctx, &header).as_deref(),
            Some("publishers/ns/models/selected")
        );
        ctx.extra_request_headers
            .push((header.to_string().into(), "ambiguous".into()));
        assert_eq!(header_model_name(&ctx, &header), None);
    }

    #[test]
    fn from_config_default_header() {
        let filter = filter_default();
        assert_eq!(
            filter.name(),
            "llmisvc_model_provider_resolver",
            "default config should produce llmisvc_model_provider_resolver"
        );
    }

    #[test]
    fn from_config_custom_header() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("header: X-AI-Model").unwrap();
        let filter = LlmisvcModelProviderResolverFilter::from_config(&yaml).unwrap();
        assert_eq!(
            filter.name(),
            "llmisvc_model_provider_resolver",
            "custom header config should parse"
        );
    }

    #[test]
    fn from_config_rejects_empty_header() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("header: \"\"").unwrap();
        match LlmisvcModelProviderResolverFilter::from_config(&yaml) {
            Err(err) => assert!(
                err.to_string().contains("header"),
                "empty header should be rejected: {err}"
            ),
            Ok(_) => panic!("empty header should be rejected"),
        }
    }

    #[test]
    fn from_config_rejects_zero_max_body_bytes() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("max_body_bytes: 0").unwrap();
        match LlmisvcModelProviderResolverFilter::from_config(&yaml) {
            Err(err) => assert!(
                err.to_string().contains("max_body_bytes"),
                "zero max_body_bytes should be rejected: {err}"
            ),
            Ok(_) => panic!("zero max_body_bytes should be rejected"),
        }
    }

    #[test]
    fn from_config_rejects_unknown_fields() {
        let yaml: serde_yaml::Value = serde_yaml::from_str(
            r#"
header: "X-Model"
bogus_field: true
"#,
        )
        .unwrap();
        assert!(
            LlmisvcModelProviderResolverFilter::from_config(&yaml).is_err(),
            "unknown fields should be rejected"
        );
    }

    #[test]
    fn from_config_rejects_invalid_header_name() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("header: \"@\"").unwrap();
        match LlmisvcModelProviderResolverFilter::from_config(&yaml) {
            Err(err) => assert!(
                err.to_string().contains("header"),
                "invalid header name should be rejected: {err}"
            ),
            Ok(_) => panic!("invalid header name should be rejected"),
        }
    }

    #[test]
    fn body_access_is_read_write_stream_buffer() {
        let filter = filter_default();
        assert_eq!(
            filter.request_body_access(),
            BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional),
            "must mutate the request body"
        );
        assert!(
            matches!(filter.request_body_mode(), BodyMode::StreamBuffer { max_bytes: None }),
            "body buffering must inherit pipeline limits"
        );
    }


    #[tokio::test]
    async fn explicit_body_limit_rejects_before_parsing_invalid_json() {
        let yaml = serde_yaml::from_str("max_body_bytes: 32").unwrap();
        let filter = LlmisvcModelProviderResolverFilter::from_config(&yaml).unwrap();
        assert!(matches!(
            filter.request_body_mode(),
            BodyMode::StreamBuffer { max_bytes: None }
        ));
        let request = crate::test_utils::make_request(http::Method::POST, "/v1/messages");
        let mut ctx = crate::test_utils::make_filter_context(&request);
        for size in [32, 33] {
            let mut body = Some(Bytes::from(vec![b'x'; size]));
            let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
            if size == 32 {
                assert!(matches!(action, FilterAction::Continue));
            } else {
                assert!(matches!(action, FilterAction::Reject(r) if r.status == 413));
            }
            assert_eq!(body.as_ref().unwrap().as_ref(), vec![b'x'; size]);
        }
    }

    #[test]
    fn short_model_name_extracts_after_models() {
        assert_eq!(
            llmisvc_short_model_name("publishers/ns/models/granite-3.1-8b"),
            Some("granite-3.1-8b")
        );
        assert_eq!(
            llmisvc_short_model_name("publishers/ns/models/a/b"),
            Some("a/b"),
            "split_once keeps remainder after first /models/"
        );
        assert_eq!(llmisvc_short_model_name("publishers/ns/models/"), None);
        assert_eq!(llmisvc_short_model_name("publishers/ns/foo"), None);
        assert_eq!(llmisvc_short_model_name("granite-3.1-8b"), None);
        assert_eq!(llmisvc_short_model_name("other/models/foo"), None);
    }

    #[tokio::test]
    async fn rewrites_body_model_from_header_publisher_id() {
        let filter = filter_default();
        let mut req = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
        req.headers.insert(
            "X-Model",
            HeaderValue::from_static("publishers/rhoai/models/granite-3.1-8b"),
        );
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let mut body = Some(Bytes::from_static(
            br#"{"model":"publishers/rhoai/models/granite-3.1-8b","messages":[]}"#,
        ));

        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
        assert!(matches!(action, FilterAction::Continue), "rewrite should continue");

        let parsed: serde_json::Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
        assert_eq!(parsed["model"].as_str(), Some("granite-3.1-8b"));
        assert_eq!(
            ctx.filter_metadata.get(META_PUBLISHER_ID),
            Some("publishers/rhoai/models/granite-3.1-8b"),
        );
        assert!(ctx.extra_request_headers.is_empty());
        assert!(ctx.request_headers_to_set.is_empty());
        assert!(ctx.request_headers_to_remove.is_empty());
    }

    #[tokio::test]
    async fn noops_when_header_absent() {
        let filter = filter_default();
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let json = br#"{"model":"publishers/ns/models/mistral","prompt":"hi"}"#;
        let mut body = Some(Bytes::from_static(json));
        let original = body.clone();

        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(body, original, "missing routing header must not rewrite body");
        assert!(
            !ctx.filter_metadata.contains_key(META_PUBLISHER_ID),
            "no rewrite means no publisher metadata"
        );
    }

    #[tokio::test]
    async fn leaves_body_unchanged_when_header_publisher_id_but_no_body_model() {
        let filter = filter_default();
        let mut req = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
        req.headers.insert(
            "X-Model",
            HeaderValue::from_static("publishers/rhoai/models/granite-3.1-8b"),
        );
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let json = br#"{"messages":[]}"#;
        let mut body = Some(Bytes::from_static(json));
        let original = body.clone();

        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(body, original, "must not invent a body model field");
        assert!(
            !ctx.filter_metadata.contains_key(META_PUBLISHER_ID),
            "no rewrite means no publisher metadata"
        );
    }

    #[tokio::test]
    async fn prefers_header_over_body_model() {
        let filter = filter_default();
        let mut req = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
        req.headers
            .insert("X-Model", HeaderValue::from_static("publishers/ns/models/from-header"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let json = br#"{"model":"publishers/ns/models/from-body"}"#;
        let mut body = Some(Bytes::from_static(json));

        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));

        let parsed: serde_json::Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
        assert_eq!(parsed["model"].as_str(), Some("from-header"));
        assert_eq!(
            ctx.filter_metadata.get(META_PUBLISHER_ID),
            Some("publishers/ns/models/from-header"),
        );
    }

    #[tokio::test]
    async fn composes_with_model_to_header_at_end_of_stream() {
        use crate::inference::ModelToHeaderFilter;

        let model_to_header = ModelToHeaderFilter::from_config(&serde_yaml::Value::Null).unwrap();
        let llmisvc = filter_default();
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let json = br#"{"model":"publishers/rhoai/models/granite-3.1-8b","messages":[]}"#;
        let mut body = Some(Bytes::from_static(json));

        let action = model_to_header
            .on_request_body(&mut ctx, &mut body, true)
            .await
            .unwrap();
        assert!(matches!(action, FilterAction::BodyDone));

        let action = llmisvc.on_request_body(&mut ctx, &mut body, true).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));

        let parsed: serde_json::Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
        assert_eq!(parsed["model"].as_str(), Some("granite-3.1-8b"));
    }

    #[tokio::test]
    async fn reads_pending_extra_request_headers() {
        let filter = filter_default();
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.extra_request_headers
            .push((Cow::Borrowed("X-Model"), "publishers/ns/models/via-extra".to_owned()));

        let json = br#"{"model":"publishers/ns/models/via-extra"}"#;
        let mut body = Some(Bytes::from_static(json));

        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));

        let parsed: serde_json::Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
        assert_eq!(parsed["model"].as_str(), Some("via-extra"));
        assert_eq!(
            ctx.extra_request_headers.len(),
            1,
            "extra header from model_to_header must remain"
        );
        assert_eq!(ctx.extra_request_headers[0].1, "publishers/ns/models/via-extra");
    }

    #[tokio::test]
    async fn leaves_non_publisher_model_unchanged() {
        let filter = filter_default();
        let mut req = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
        req.headers
            .insert("X-Model", HeaderValue::from_static("mistral-large-latest"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let json = br#"{"model":"mistral-large-latest"}"#;
        let mut body = Some(Bytes::from_static(json));
        let original = body.clone();

        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(body, original, "non-publisher body must not be rewritten");
        assert!(
            !ctx.filter_metadata.contains_key(META_PUBLISHER_ID),
            "no publisher metadata for non-publisher models"
        );
    }

    #[tokio::test]
    async fn continues_when_model_absent() {
        let filter = filter_default();
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let json = br#"{"messages":[]}"#;
        let mut body = Some(Bytes::from_static(json));
        let original = body.clone();

        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(body, original);
    }

    #[tokio::test]
    async fn continues_on_invalid_json() {
        let filter = filter_default();
        let mut req = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
        req.headers
            .insert("X-Model", HeaderValue::from_static("publishers/ns/models/granite"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let mut body = Some(Bytes::from_static(b"not-json"));
        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(body.as_deref(), Some(b"not-json".as_slice()));
    }

    #[tokio::test]
    async fn custom_header_name_used() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("header: X-AI-Model").unwrap();
        let filter = LlmisvcModelProviderResolverFilter::from_config(&yaml).unwrap();
        let mut req = crate::test_utils::make_request(http::Method::POST, "/v1/chat");
        req.headers
            .insert("X-AI-Model", HeaderValue::from_static("publishers/ns/models/custom"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let json = br#"{"model":"publishers/ns/models/custom"}"#;
        let mut body = Some(Bytes::from_static(json));

        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));

        let parsed: serde_json::Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
        assert_eq!(parsed["model"].as_str(), Some("custom"));
    }

    #[tokio::test]
    async fn on_request_is_noop() {
        let filter = filter_default();
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/chat");
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
    }

    #[tokio::test]
    async fn waits_for_end_of_stream() {
        let filter = filter_default();
        let mut req = crate::test_utils::make_request(http::Method::POST, "/v1/chat");
        req.headers
            .insert("X-Model", HeaderValue::from_static("publishers/ns/models/granite"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let json = br#"{"model":"publishers/ns/models/granite"}"#;
        let mut body = Some(Bytes::from_static(json));
        let original = body.clone();

        let action = filter.on_request_body(&mut ctx, &mut body, false).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(body, original, "must not rewrite before end_of_stream");
    }
}
