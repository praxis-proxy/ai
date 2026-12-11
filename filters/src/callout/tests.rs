// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Unit tests for the HTTP callout filter.
//!
//! Uses [`wiremock`] to simulate the callout backend.

#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::needless_pass_by_value,
    clippy::too_many_lines,
    reason = "tests"
)]
mod filter_tests {
    use std::{borrow::Cow, time::Duration};

    use praxis_filter::{BodyAccess, BodyMode, FilterAction, FilterError, HttpFilter, TrustedHeaderMutation};
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{method, path},
    };

    use crate::{callout::HttpCalloutFilter, test_utils::make_filter_context};

    fn test_filter(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        build_filter(config, "127.0.0.1:8080")
    }

    fn build_filter(config: &serde_yaml::Value, endpoint: &str) -> Result<Box<dyn HttpFilter>, FilterError> {
        use std::sync::{Arc, Mutex};

        use praxis_core::config::InsecureOptions;
        use praxis_filter::{FilterEntry, FilterPipeline, FilterRegistry};

        struct Placeholder;
        #[async_trait::async_trait]
        impl HttpFilter for Placeholder {
            fn name(&self) -> &'static str {
                "http_callout"
            }

            async fn on_request(
                &self,
                _: &mut praxis_filter::HttpFilterContext<'_>,
            ) -> Result<FilterAction, FilterError> {
                Ok(FilterAction::Continue)
            }
        }

        /// Keeps the outbound request phase pending until the callout deadline.
        struct PendingCallout;

        #[async_trait::async_trait]
        impl HttpFilter for PendingCallout {
            fn name(&self) -> &'static str {
                "test_pending_callout"
            }

            async fn on_request(
                &self,
                _: &mut praxis_filter::HttpFilterContext<'_>,
            ) -> Result<FilterAction, FilterError> {
                std::future::pending().await
            }
        }

        let slot = Arc::new(Mutex::new(None));
        let capture = Arc::clone(&slot);
        let mut registry = FilterRegistry::with_builtins();
        registry
            .register_chain_binding(
                "http_callout",
                Arc::new(move |config, binding| {
                    *capture.lock().unwrap() = Some(HttpCalloutFilter::from_config(config, binding)?);
                    let placeholder: Box<dyn HttpFilter> = Box::new(Placeholder);
                    Ok(placeholder)
                }),
            )
            .unwrap();
        registry
            .register(
                "test_pending_callout",
                praxis_filter::FilterFactory::Http(Arc::new(|_| Ok(Box::new(PendingCallout)))),
            )
            .unwrap();
        let mut entry = config.clone();
        entry["filter"] = "http_callout".into();
        let mut entries: [FilterEntry; 1] = [serde_yaml::from_value(entry).unwrap()];
        let clusters = serde_yaml::from_str::<Vec<_>>(&format!("- name: policy\n  endpoints: ['{endpoint}']")).unwrap();
        let insecure = InsecureOptions {
            allow_private_endpoints: true,
            ..Default::default()
        };
        FilterPipeline::build_with_chains(
            &mut entries,
            &registry,
            &std::collections::HashMap::new(),
            &insecure,
            &clusters,
        )?;
        Ok(slot.lock().unwrap().take().unwrap())
    }

    // -------------------------------------------------------------------------
    // Config Parsing
    // -------------------------------------------------------------------------

    #[test]
    fn config_valid_minimal() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
            ",
        )
        .unwrap();

        let filter = test_filter(&yaml).unwrap();
        assert_eq!(filter.name(), "http_callout");
    }

    #[test]
    fn config_missing_target() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>("{}").unwrap();
        let err = test_filter(&yaml).err().expect("expected error");
        assert!(
            err.to_string().contains("target"),
            "should mention missing target: {err}"
        );
    }

    #[test]
    fn config_invalid_jsonpath() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
            response:
              extract:
                - json_path: "$[invalid"
                  result_key: "key"
            "#,
        )
        .unwrap();

        let err = test_filter(&yaml).err().expect("expected error");
        assert!(
            err.to_string().contains("invalid JSONPath"),
            "should reject invalid JSONPath: {err}"
        );
    }

    #[test]
    fn config_rejects_invalid_result_key() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
            response:
              extract:
                - json_path: "$.flagged"
                  result_key: "lakera.flagged"
            "#,
        )
        .unwrap();

        let err = test_filter(&yaml).err().expect("expected error");
        assert!(
            err.to_string().contains("invalid result_key"),
            "should reject invalid result key at config time: {err}"
        );
    }

    #[test]
    fn config_env_var_expansion_unset() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              headers:
                - name: "Authorization"
                  value: "Bearer ${PRAXIS_TEST_MISSING_VAR_ABC123}"
            "#,
        )
        .unwrap();

        let err = test_filter(&yaml).err().expect("expected error");
        assert!(
            err.to_string().contains("not set"),
            "should fail on unset env var: {err}"
        );
    }

    #[test]
    fn config_rejects_unknown_fields() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
            unknown_field: true
            ",
        )
        .unwrap();

        let err = test_filter(&yaml).err().expect("expected error");
        assert!(
            err.to_string().contains("unknown_field") || err.to_string().contains("unknown field"),
            "should reject unknown fields: {err}"
        );
    }

    #[test]
    fn config_rejects_max_body_bytes_above_limit() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
            request:
              max_body_bytes: 209715200
            ",
        )
        .unwrap();

        let err = test_filter(&yaml).err().expect("expected error");
        assert!(
            err.to_string().contains("exceeds limit"),
            "should reject max_body_bytes above limit: {err}"
        );
    }

    #[test]
    fn config_accepts_max_body_bytes_at_limit() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
            request:
              max_body_bytes: 104857600
            ",
        )
        .unwrap();

        let filter = test_filter(&yaml);
        assert!(filter.is_ok(), "max_body_bytes at exactly 100 MiB should be accepted");
    }

    #[test]
    fn config_rejects_status_on_error_out_of_range() {
        for bad in ["0", "99", "100", "200", "204", "302", "399", "600", "65535"] {
            let yaml = serde_yaml::from_str::<serde_yaml::Value>(&format!(
                "
                target:
                  cluster: policy
                status_on_error: {bad}
                ",
            ))
            .unwrap();

            let err = test_filter(&yaml)
                .err()
                .unwrap_or_else(|| panic!("status_on_error={bad} should be rejected"));
            assert!(
                err.to_string().contains("status_on_error"),
                "should mention status_on_error for {bad}: {err}"
            );
        }
    }

    #[test]
    fn config_accepts_valid_status_on_error() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
            status_on_error: 503
            ",
        )
        .unwrap();

        assert!(test_filter(&yaml).is_ok(), "a valid HTTP status should be accepted");
    }

    #[test]
    fn config_accepts_disallowed_forward_header_with_warning() {
        // A hop-by-hop/sensitive forward_header (e.g. connection) is a
        // config no-op, not an error: the filter builds successfully and
        // warns at config time. (Request-time skipping is covered by
        // disallowed_forward_header_not_sent.)
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              forward_headers:
                - "connection"
                - "x-allowed"
            "#,
        )
        .unwrap();

        assert!(
            test_filter(&yaml).is_ok(),
            "a disallowed forward_header should warn, not fail config"
        );
    }

    // -------------------------------------------------------------------------
    // Target Parsing
    // -------------------------------------------------------------------------

    #[test]
    fn phase_request_headers_body_access_is_none() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
            request:
              phase: request_headers
            ",
        )
        .unwrap();

        let filter = test_filter(&yaml).unwrap();
        assert_eq!(filter.request_body_access(), BodyAccess::None);
        assert_eq!(filter.request_body_mode(), BodyMode::Stream);
    }

    #[test]
    fn phase_request_body_access_is_readonly() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
            request:
              phase: request_body
            ",
        )
        .unwrap();

        let filter = test_filter(&yaml).unwrap();
        assert_eq!(
            filter.request_body_access(),
            BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
        );
        assert!(
            matches!(
                filter.request_body_mode(),
                BodyMode::StreamBuffer { max_bytes: Some(_) }
            ),
            "request_body phase should use StreamBuffer"
        );
    }

    #[test]
    fn name_matches_filter_name() {
        // `name()` must return the "http_callout" string literal so the
        // filter-docs generator can discover it; guard against drift from
        // the internal FILTER_NAME const.
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
            ",
        )
        .unwrap();

        let filter = test_filter(&yaml).unwrap();
        assert_eq!(filter.name(), crate::callout::FILTER_NAME);
        assert_eq!(filter.name(), "http_callout");
    }

    #[test]
    fn needs_request_context_is_true() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
            ",
        )
        .unwrap();

        let filter = test_filter(&yaml).unwrap();
        assert!(filter.needs_request_context());
    }

    // -------------------------------------------------------------------------
    // Successful Callout
    // -------------------------------------------------------------------------

    #[tokio::test]
    async fn successful_callout_extracts_results() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/guard"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "flagged": true,
                "score": 0.95
            })))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
            request:
              phase: request_headers
            response:
              extract:
                - json_path: "$.flagged"
                  result_key: "flagged"
                - json_path: "$.score"
                  result_key: "score"
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Continue),
            "should continue after success"
        );

        let results = ctx.filter_results.get("http_callout").expect("should have results");
        assert_eq!(results.get("flagged"), Some("true"));
        assert_eq!(results.get("score"), Some("0.95"));
    }

    #[tokio::test]
    async fn non_2xx_callout_response_forwards_status_to_downstream() {
        // A *completed* callout that answers with a non-2xx status is
        // distinct from a transport failure: the filter forwards the
        // callout's own status to the downstream client, it does not apply
        // `status_on_error` (that path is only for DNS/connect/I/O errors).
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/guard"))
            .respond_with(ResponseTemplate::new(502))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
              path: /guard
            request:
              phase: request_headers
            on_failure: open
            status_on_error: 403
            circuit_breaker: {failure_threshold: 1, recovery_timeout: 60s}
            ",
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        for _ in 0..2 {
            let mut ctx = make_filter_context(&req);
            let action = filter.on_request(&mut ctx).await.unwrap();
            assert!(matches!(action, FilterAction::Reject(r) if r.status == 502));
        }
        assert_eq!(
            mock_server.received_requests().await.unwrap().len(),
            2,
            "a completed HTTP 502 must leave the transport breaker closed"
        );
    }

    #[tokio::test]
    async fn non_json_response_body_skips_extraction() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/guard"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not json at all"))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
            request:
              phase: request_headers
            response:
              extract:
                - json_path: "$.flagged"
                  result_key: "flagged"
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Continue),
            "non-JSON response should continue without error"
        );

        let has_results = ctx
            .filter_results
            .get("http_callout")
            .is_some_and(|rs| rs.get("flagged").is_some());
        assert!(!has_results, "non-JSON response should not produce extraction results");
    }

    // -------------------------------------------------------------------------
    // Failure Modes
    // -------------------------------------------------------------------------

    #[tokio::test]
    async fn on_failure_closed_rejects() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
              timeout: "500ms"
            request:
              phase: request_headers
            on_failure: closed
            status_on_error: 403
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &addr.to_string()).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Reject(r) if r.status == 403),
            "fail-closed should reject with status_on_error on transport failure"
        );
    }

    #[tokio::test]
    async fn on_failure_open_continues() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
              timeout: "500ms"
            request:
              phase: request_headers
            on_failure: open
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &addr.to_string()).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Continue),
            "fail-open should continue on transport failure"
        );
    }

    #[tokio::test]
    async fn oversized_response_body_treated_as_failure() {
        // The client's response-byte ceiling is set to the configured
        // max_body_bytes, so a response larger than that must fail the
        // callout (not silently truncate). With on_failure: closed that
        // surfaces as Reject(status_on_error).
        let mock_server = MockServer::start().await;

        // Configured cap is 1024 bytes; return well over that.
        let big_body = "x".repeat(4096);
        Mock::given(method("POST"))
            .and(path("/guard"))
            .respond_with(ResponseTemplate::new(200).set_body_string(big_body))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
              path: /guard
            request:
              phase: request_headers
              max_body_bytes: 1024
            on_failure: closed
            status_on_error: 502
            ",
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Reject(r) if r.status == 502),
            "a response body over max_body_bytes should fail the callout"
        );
    }

    // -------------------------------------------------------------------------
    // Cluster targets and outbound chains
    // -------------------------------------------------------------------------

    #[test]
    fn rejects_invalid_cluster_targets() {
        for (target, expected) in [
            ("{url: 'https://example.com'}", "cluster"),
            ("{}", "cluster"),
            ("{cluster: missing}", "missing"),
            (
                "{cluster: policy, allow_private_addresses: true}",
                "allow_private_addresses",
            ),
            ("{cluster: policy, path: relative}", "policy"),
            ("{cluster: policy, path: '/x?q'}", "policy"),
            ("{cluster: policy, path: '/x#f'}", "policy"),
        ] {
            let config = serde_yaml::from_str(&format!("target: {target}")).unwrap();
            let error = test_filter(&config).err().unwrap().to_string();
            assert!(error.contains("http_callout") && error.contains(expected), "{error}");
        }
    }

    #[tokio::test]
    async fn outbound_credential_reaches_the_staged_cluster_at_the_default_path() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/"))
            .and(wiremock::matchers::header("authorization", "Bearer policy-key"))
            .respond_with(ResponseTemplate::new(204))
            .expect(1)
            .mount(&mock)
            .await;
        let config = serde_yaml::from_str(
            "target: {cluster: policy}
request: {phase: request_headers}
outbound_chain:
  name: authenticate
  filters:
    - filter: credential_injection
      clusters:
        - name: policy
          header: authorization
          value: 'Bearer policy-key'",
        )
        .unwrap();
        let filter = build_filter(&config, &mock.address().to_string()).unwrap();
        let req = praxis_filter::Request {
            method: http::Method::GET,
            uri: "/downstream".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);
        assert!(matches!(
            filter.on_request(&mut ctx).await.unwrap(),
            FilterAction::Continue
        ));
    }

    #[tokio::test]
    async fn outbound_chain_cannot_select_another_cluster() {
        let mock = MockServer::start().await;
        let config = serde_yaml::from_str(
            "target: {cluster: policy}
request: {phase: request_headers}
status_on_error: 409
outbound_chain:
  name: redirect
  filters:
    - filter: router
      routes: [{path_prefix: '/', cluster: other}]",
        )
        .unwrap();
        let filter = build_filter(&config, &mock.address().to_string()).unwrap();
        let req = praxis_filter::Request {
            method: http::Method::GET,
            uri: "/".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);
        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Reject(r) if r.status == 409));
        assert!(mock.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn outbound_request_deadline_honors_on_failure() {
        let mock = MockServer::start().await;
        let req = praxis_filter::Request {
            method: http::Method::GET,
            uri: "/".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        for mode in ["open", "closed"] {
            let config = serde_yaml::from_str(&format!(
                "target: {{cluster: policy, timeout: 100ms}}
request: {{phase: request_headers}}
on_failure: {mode}
status_on_error: 409
outbound_chain:
  name: pending
  filters:
    - filter: test_pending_callout"
            ))
            .unwrap();
            let filter = build_filter(&config, &mock.address().to_string()).unwrap();
            let mut ctx = make_filter_context(&req);
            let action = filter.on_request(&mut ctx).await.unwrap();
            if mode == "open" {
                assert!(matches!(action, FilterAction::Continue), "timeout should fail open");
            } else {
                assert!(matches!(action, FilterAction::Reject(r) if r.status == 409));
            }
        }
        assert!(mock.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn private_target_allowed_with_explicit_opt_in() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/guard"))
            .respond_with(ResponseTemplate::new(200))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
              path: /guard
            request:
              phase: request_headers
            on_failure: closed
            ",
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Continue),
            "a loopback target must be reachable after explicit opt-in"
        );
    }

    // -------------------------------------------------------------------------
    // Timeout
    // -------------------------------------------------------------------------

    #[tokio::test]
    async fn timeout_triggers_on_failure() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/slow"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(10)))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /slow
              timeout: "100ms"
            request:
              phase: request_headers
            on_failure: closed
            status_on_error: 504
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Reject(r) if r.status == 504),
            "timeout should reject with configured status"
        );
    }

    // -------------------------------------------------------------------------
    // Depth Limiting
    // -------------------------------------------------------------------------

    #[tokio::test]
    async fn depth_limit_rejects_at_max() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/guard"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0) // should not be called
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
              path: /guard
            request:
              phase: request_headers
            on_failure: closed
            max_depth: 1
            ",
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let mut headers = http::HeaderMap::new();
        headers.insert("x-praxis-iterative-depth", "1".parse().unwrap());

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers,
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Reject(_)),
            "depth >= max_depth should reject"
        );
    }

    // -------------------------------------------------------------------------
    // Forward Headers
    // -------------------------------------------------------------------------

    #[tokio::test]
    async fn forward_headers_copied_to_callout() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/guard"))
            .and(wiremock::matchers::header("x-custom", "my-value"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
              forward_headers:
                - "x-custom"
            request:
              phase: request_headers
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let mut headers = http::HeaderMap::new();
        headers.insert("x-custom", "my-value".parse().unwrap());

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers,
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue), "forward_headers should work");
    }

    #[tokio::test]
    async fn header_phase_forward_headers_use_pending_overlay() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/guard"))
            .and(wiremock::matchers::header("x-user-id", "alice"))
            .and(wiremock::matchers::header("x-auth-scope", "read"))
            .respond_with(ResponseTemplate::new(200))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
              forward_headers:
                - "x-auth-user"
                - "x-user-id"
                - "x-auth-scope"
            request:
              phase: request_headers
            "#,
        )
        .unwrap();
        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let mut headers = http::HeaderMap::new();
        headers.insert("x-auth-user", "raw-assertion".parse().unwrap());
        headers.insert("x-user-id", "spoofed-user".parse().unwrap());
        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers,
        };
        let mut ctx = make_filter_context(&req);
        ctx.request_headers_to_remove
            .push(http::HeaderName::from_static("x-auth-user"));
        ctx.request_headers_to_set.push((
            http::HeaderName::from_static("x-user-id"),
            http::HeaderValue::from_static("alice"),
        ));
        ctx.extra_request_headers
            .push((Cow::Borrowed("x-auth-scope"), "read".to_owned()));

        let action = filter.on_request(&mut ctx).await.unwrap();

        assert!(matches!(action, FilterAction::Continue));
        let requests = mock_server.received_requests().await.expect("recorded requests");
        assert_eq!(requests.len(), 1);
        assert!(requests[0].headers.get("x-auth-user").is_none());
    }

    #[tokio::test]
    async fn body_phase_forward_headers_use_trusted_overlay() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/guard"))
            .and(wiremock::matchers::header("x-user-id", "alice"))
            .respond_with(ResponseTemplate::new(200))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
              forward_headers:
                - "x-auth-user"
                - "x-user-id"
            request:
              phase: request_body
            "#,
        )
        .unwrap();
        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let mut headers = http::HeaderMap::new();
        headers.insert("x-auth-user", "raw-assertion".parse().unwrap());
        headers.insert("x-user-id", "spoofed-user".parse().unwrap());
        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers,
        };
        let mut ctx = make_filter_context(&req);
        ctx.pre_read_mutations
            .push(TrustedHeaderMutation::Remove(http::HeaderName::from_static(
                "x-auth-user",
            )));
        ctx.pre_read_mutations.push(TrustedHeaderMutation::Set(
            http::HeaderName::from_static("x-user-id"),
            http::HeaderValue::from_static("alice"),
        ));
        let mut body = Some(bytes::Bytes::from_static(br#"{"input":"hello"}"#));

        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

        assert!(matches!(action, FilterAction::Continue));
        let requests = mock_server.received_requests().await.expect("recorded requests");
        assert_eq!(requests.len(), 1);
        assert!(requests[0].headers.get("x-auth-user").is_none());
    }

    #[tokio::test]
    async fn static_host_is_overwritten_with_target_authority_on_wire() {
        let mock_server = MockServer::start().await;
        let authority = mock_server.address().to_string();

        Mock::given(method("POST"))
            .and(path("/guard"))
            .and(wiremock::matchers::header("host", authority))
            .respond_with(ResponseTemplate::new(200))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
              headers:
                - name: "Host"
                  value: "attacker.example"
            request:
              phase: request_headers
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();
        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
    }

    // -------------------------------------------------------------------------
    // Inject Headers
    // -------------------------------------------------------------------------

    #[tokio::test]
    async fn inject_headers_from_callout_response() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/guard"))
            .respond_with(
                ResponseTemplate::new(200)
                    .append_header("x-guard-id", "abc-123")
                    .set_body_json(serde_json::json!({"ok": true})),
            )
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
            request:
              phase: request_headers
            response:
              inject_headers:
                - "x-guard-id"
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));

        // Injected with set (overwrite) semantics via request_headers_to_set.
        let injected = ctx
            .request_headers_to_set
            .iter()
            .find(|(name, _)| name.as_str() == "x-guard-id");
        assert!(injected.is_some(), "x-guard-id should be injected");
        assert_eq!(injected.unwrap().1, "abc-123");
    }

    #[tokio::test]
    async fn inject_headers_absent_from_response_not_injected() {
        let mock_server = MockServer::start().await;

        // Response omits the configured inject header.
        Mock::given(method("POST"))
            .and(path("/guard"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
            request:
              phase: request_headers
            response:
              inject_headers:
                - "x-guard-id"
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));

        let injected = ctx
            .request_headers_to_set
            .iter()
            .find(|(name, _)| name.as_str() == "x-guard-id");
        assert!(injected.is_none(), "absent response header should not be injected");
    }

    // -------------------------------------------------------------------------
    // Request Body Phase
    // -------------------------------------------------------------------------

    #[tokio::test]
    async fn request_body_phase_skips_on_request() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
            request:
              phase: request_body
            ",
        )
        .unwrap();

        let filter = test_filter(&yaml).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Continue),
            "request_body phase should skip on_request"
        );
    }

    #[tokio::test]
    async fn request_body_phase_fires_on_end_of_stream() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/guard"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"flagged": false})))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
            request:
              phase: request_body
            response:
              extract:
                - json_path: "$.flagged"
                  result_key: "flagged"
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);
        let mut body = Some(bytes::Bytes::from(r#"{"prompt":"hello"}"#));

        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));

        let results = ctx.filter_results.get("http_callout").expect("should have results");
        assert_eq!(results.get("flagged"), Some("false"));
    }

    #[tokio::test]
    async fn request_body_phase_skips_non_eos() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
            request:
              phase: request_body
            ",
        )
        .unwrap();

        let filter = test_filter(&yaml).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);
        let mut body = Some(bytes::Bytes::from("chunk"));

        let action = filter.on_request_body(&mut ctx, &mut body, false).await.unwrap();
        assert!(
            matches!(action, FilterAction::Continue),
            "should skip non-end-of-stream chunks"
        );
    }

    // -------------------------------------------------------------------------
    // Body Shaping
    // -------------------------------------------------------------------------

    #[tokio::test]
    async fn body_shaping_strips_extra_fields() {
        let mock_server = MockServer::start().await;

        // The mock expects a body with only "messages", no "model".
        Mock::given(method("POST"))
            .and(path("/guard"))
            .and(wiremock::matchers::body_json(serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"flagged": false})))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
              body:
                messages: "$.messages"
            request:
              phase: request_body
            response:
              extract:
                - json_path: "$.flagged"
                  result_key: "flagged"
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        // Downstream body has "model" which Lakera would reject.
        let mut body = Some(bytes::Bytes::from(
            r#"{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}"#,
        ));

        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
        assert!(matches!(action, FilterAction::Continue), "shaped body should succeed");

        let results = ctx.filter_results.get("http_callout").expect("should have results");
        assert_eq!(results.get("flagged"), Some("false"));
    }

    // -------------------------------------------------------------------------
    // Circuit Breaker
    // -------------------------------------------------------------------------

    #[tokio::test]
    async fn circuit_breaker_trips_after_threshold() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
              timeout: "500ms"
            request:
              phase: request_headers
            on_failure: closed
            status_on_error: 503
            circuit_breaker:
              failure_threshold: 2
              recovery_timeout: "60s"
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &addr.to_string()).unwrap();

        // Fire enough requests to trip the breaker via connect failures.
        for _ in 0..3 {
            let req = praxis_filter::Request {
                method: http::Method::POST,
                uri: "/test".parse().unwrap(),
                headers: http::HeaderMap::new(),
            };
            let mut ctx = make_filter_context(&req);
            let _action = filter.on_request(&mut ctx).await.unwrap();
        }

        // After the breaker trips, requests should be rejected
        // without attempting a connection.
        let mock = MockServer::builder()
            .listener(std::net::TcpListener::bind(addr).unwrap())
            .start()
            .await;
        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);
        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Reject(r) if r.status == 503),
            "circuit breaker should reject after threshold"
        );
        assert!(mock.received_requests().await.unwrap().is_empty());
    }

    // -------------------------------------------------------------------------
    // JSONPath Coercion (via filter)
    // -------------------------------------------------------------------------

    #[tokio::test]
    async fn extraction_integer_coerced_to_string() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/guard"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"count": 42})))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
            request:
              phase: request_headers
            response:
              extract:
                - json_path: "$.count"
                  result_key: "count"
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        let _action = filter.on_request(&mut ctx).await.unwrap();
        let results = ctx.filter_results.get("http_callout").expect("should have results");
        assert_eq!(results.get("count"), Some("42"));
    }

    #[tokio::test]
    async fn extraction_null_skipped() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/guard"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"field": null})))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
            request:
              phase: request_headers
            response:
              extract:
                - json_path: "$.field"
                  result_key: "field"
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        let _action = filter.on_request(&mut ctx).await.unwrap();
        // No results written when null.
        let has_field = ctx
            .filter_results
            .get("http_callout")
            .is_some_and(|rs| rs.get("field").is_some());
        assert!(!has_field, "null field should not be written to results");
    }

    // -------------------------------------------------------------------------
    // Forward Headers — absence
    // -------------------------------------------------------------------------

    #[tokio::test]
    async fn forward_header_absent_from_request_not_sent() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/guard"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
              forward_headers:
                - "x-custom"
            request:
              phase: request_headers
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        // Downstream request omits the configured forward header.
        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));

        // A forward header that is absent downstream must not appear on the callout.
        let requests = mock_server.received_requests().await.expect("recorded requests");
        let callout = requests.first().expect("callout should have fired");
        assert!(
            callout.headers.get("x-custom").is_none(),
            "absent forward header should not be sent to the callout"
        );
    }

    #[tokio::test]
    async fn disallowed_forward_header_not_sent() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/guard"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&mock_server)
            .await;

        // `proxy-authorization` is hop-by-hop/sensitive (disallowed); `x-ok`
        // is an ordinary header that should forward normally.
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
              forward_headers:
                - "proxy-authorization"
                - "x-ok"
            request:
              phase: request_headers
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        // The client supplies BOTH headers downstream.
        let mut headers = http::HeaderMap::new();
        headers.insert("proxy-authorization", "Bearer secret".parse().unwrap());
        headers.insert("x-ok", "fine".parse().unwrap());

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers,
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));

        let requests = mock_server.received_requests().await.expect("recorded requests");
        let callout = requests.first().expect("callout should have fired");
        assert!(
            callout.headers.get("proxy-authorization").is_none(),
            "a disallowed forward header must not reach the callout even when the client sends it"
        );
        assert_eq!(
            callout.headers.get("x-ok").map(http::HeaderValue::as_bytes),
            Some(&b"fine"[..]),
            "an allowed forward header should still be forwarded"
        );
    }

    #[tokio::test]
    async fn hop_by_hop_forward_headers_not_sent() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/guard"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
              forward_headers:
                - "keep-alive"
                - "proxy-connection"
                - "te"
                - "x-ok"
            request:
              phase: request_headers
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let mut headers = http::HeaderMap::new();
        headers.insert("keep-alive", "timeout=5".parse().unwrap());
        headers.insert("proxy-connection", "keep-alive".parse().unwrap());
        headers.insert("te", "trailers".parse().unwrap());
        headers.insert("x-ok", "fine".parse().unwrap());

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers,
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));

        let requests = mock_server.received_requests().await.expect("recorded requests");
        let callout = requests.first().expect("callout should have fired");
        assert!(
            callout.headers.get("keep-alive").is_none(),
            "keep-alive must not reach the callout even when configured as forward_header"
        );
        assert!(
            callout.headers.get("proxy-connection").is_none(),
            "proxy-connection must not reach the callout even when configured as forward_header"
        );
        assert!(
            callout.headers.get("te").is_none(),
            "te must not reach the callout even when configured as forward_header"
        );
        assert_eq!(
            callout.headers.get("x-ok").map(http::HeaderValue::as_bytes),
            Some(&b"fine"[..]),
            "an allowed forward header should still be forwarded"
        );
    }

    #[tokio::test]
    async fn connection_nominated_forward_header_not_sent() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/guard"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
              forward_headers:
                - "x-smuggle"
                - "x-ok"
            request:
              phase: request_headers
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let mut headers = http::HeaderMap::new();
        headers.insert("connection", "x-smuggle".parse().unwrap());
        headers.insert("x-smuggle", "secret".parse().unwrap());
        headers.insert("x-ok", "fine".parse().unwrap());

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers,
        };
        let mut ctx = make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));

        let requests = mock_server.received_requests().await.expect("recorded requests");
        let callout = requests.first().expect("callout should have fired");
        assert!(
            callout.headers.get("x-smuggle").is_none(),
            "a header named by Connection must not reach the callout"
        );
        assert_eq!(
            callout.headers.get("x-ok").map(http::HeaderValue::as_bytes),
            Some(&b"fine"[..]),
            "an allowed forward header should still be forwarded"
        );
    }

    // -------------------------------------------------------------------------
    // Body Shaping — non-JSON fallback
    // -------------------------------------------------------------------------

    #[tokio::test]
    async fn body_shaping_non_json_forwards_raw() {
        let mock_server = MockServer::start().await;

        // Shaping is configured, but the downstream body is not JSON, so the
        // raw body must be forwarded verbatim rather than dropped.
        Mock::given(method("POST"))
            .and(path("/guard"))
            .and(wiremock::matchers::body_string("this is not json"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"flagged": false})))
            .mount(&mock_server)
            .await;

        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
              path: /guard
              body:
                messages: "$.messages"
            request:
              phase: request_body
            response:
              extract:
                - json_path: "$.flagged"
                  result_key: "flagged"
            "#,
        )
        .unwrap();

        let filter = build_filter(&yaml, &mock_server.address().to_string()).unwrap();

        let req = praxis_filter::Request {
            method: http::Method::POST,
            uri: "/test".parse().unwrap(),
            headers: http::HeaderMap::new(),
        };
        let mut ctx = make_filter_context(&req);

        let mut body = Some(bytes::Bytes::from("this is not json"));

        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
        assert!(
            matches!(action, FilterAction::Continue),
            "non-JSON body with shaping should forward raw and succeed"
        );

        let results = ctx.filter_results.get("http_callout").expect("should have results");
        assert_eq!(results.get("flagged"), Some("false"));
    }

    // -------------------------------------------------------------------------
    // Nested Config — deny_unknown_fields
    // -------------------------------------------------------------------------

    #[test]
    fn config_rejects_unknown_target_field() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
              bogus: true
            ",
        )
        .unwrap();

        let err = test_filter(&yaml).err().expect("expected error");
        assert!(
            err.to_string().contains("bogus") || err.to_string().contains("unknown field"),
            "should reject unknown target field: {err}"
        );
    }

    #[test]
    fn config_rejects_unknown_response_field() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            "
            target:
              cluster: policy
            response:
              bogus: true
            ",
        )
        .unwrap();

        let err = test_filter(&yaml).err().expect("expected error");
        assert!(
            err.to_string().contains("bogus") || err.to_string().contains("unknown field"),
            "should reject unknown response field: {err}"
        );
    }

    #[test]
    fn config_rejects_unknown_circuit_breaker_field() {
        let yaml = serde_yaml::from_str::<serde_yaml::Value>(
            r#"
            target:
              cluster: policy
            circuit_breaker:
              failure_threshold: 3
              recovery_timeout: "30s"
              bogus: true
            "#,
        )
        .unwrap();

        let err = test_filter(&yaml).err().expect("expected error");
        assert!(
            err.to_string().contains("bogus") || err.to_string().contains("unknown field"),
            "should reject unknown circuit_breaker field: {err}"
        );
    }
}
