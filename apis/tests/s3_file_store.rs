// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Live `RustFS` contract tests for the public Files byte-store API.
//!
//! Run through `make test-s3-file-store`; live tests are ignored in ordinary
//! `cargo test` because they require a disposable `RustFS` bucket and AWS CLI.

#![allow(clippy::expect_used, clippy::panic, reason = "integration test assertions")]

#[cfg(test)]
mod tests {
    use std::{
        process::Command,
        sync::{Arc, Mutex, OnceLock},
        time::Duration,
    };

    use async_trait::async_trait;
    use axum::{
        Router,
        body::Body,
        extract::Request,
        response::{IntoResponse as _, Response},
        routing::{any, delete, get},
    };
    use bytes::Bytes;
    use futures::{StreamExt as _, stream};
    use http::{Method, StatusCode, header};
    use object_store::{
        ClientOptions, RetryConfig,
        aws::AmazonS3Builder,
        client::{HttpConnector as _, HttpErrorKind, HttpRequestBody},
    };
    use praxis_ai_apis::openai::files::{FileStore as _, FileStoreError, S3FileStore, SubRequestHttpConnector};
    use praxis_core::{
        config::{ChainRef, Cluster, InsecureOptions},
        connectivity::peer::resolve_address,
        subrequest::{SubRequestClient, SubRequestConnector},
    };
    use praxis_filter::{
        FilterAction, FilterError, FilterFactory, FilterPipeline, FilterRegistry, HttpFilter, HttpFilterContext,
    };
    use serde_json::Value;
    use tokio::{net::TcpListener, sync::Notify, time::timeout};

    const PART_BYTES: usize = 8 * 1024 * 1024;
    const RESPONSE_LIMIT_BYTES: usize = 1024;

    struct CheckOutboundCluster;

    #[async_trait]
    impl HttpFilter for CheckOutboundCluster {
        fn name(&self) -> &'static str {
            "check_outbound_s3_cluster"
        }

        async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
            assert_eq!(ctx.cluster_name(), Some("files-s3"));
            ctx.request_headers_to_set
                .push((header::HeaderName::from_static("x-test-outbound"), "ran".parse()?));
            Ok(FilterAction::Continue)
        }
    }

    struct BindS3(SubRequestHttpConnector);

    #[async_trait]
    impl HttpFilter for BindS3 {
        fn name(&self) -> &'static str {
            "bind_s3"
        }

        async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
            Ok(FilterAction::Continue)
        }

        fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
            self.0.visit_outbound_pipeline(visitor);
        }
    }

    fn s3_cluster(address: &str, authority: &str) -> Cluster {
        serde_yaml::from_str(&format!(
            "name: files-s3\nendpoints: ['{address}']\nhttp: {{ authority: '{authority}' }}"
        ))
        .expect("test cluster")
    }

    #[expect(
        clippy::too_many_lines,
        reason = "builds the real cluster and outbound chain together"
    )]
    fn bind_connector(cluster: Cluster, allow_private: bool) -> Result<SubRequestHttpConnector, FilterError> {
        static CLIENT: OnceLock<SubRequestClient> = OnceLock::new();
        let mut registry = FilterRegistry::with_builtins();
        registry.register(
            "check_outbound_s3_cluster",
            FilterFactory::Http(Arc::new(|_| Ok(Box::new(CheckOutboundCluster)))),
        )?;
        let output = Arc::new(Mutex::new(None));
        let capture = Arc::clone(&output);
        let cluster_name = Arc::clone(&cluster.name);
        registry.register_chain_binding(
            "bind_s3",
            Arc::new(move |_, ctx| {
                let chain = ChainRef::Inline {
                    name: "test_s3_outbound".to_owned(),
                    filters: vec![serde_yaml::from_str("filter: check_outbound_s3_cluster")?],
                };
                let client = CLIENT.get_or_init(|| {
                    praxis_tls::provider::install();
                    SubRequestClient::with_max_response_bytes(SubRequestConnector::new(4, None), RESPONSE_LIMIT_BYTES)
                });
                let connector = SubRequestHttpConnector::bind(ctx, client.clone(), &cluster_name, &chain)?;
                *capture.lock().expect("connector slot") = Some(connector.clone());
                Ok(Box::new(BindS3(connector)))
            }),
        )?;
        let mut pipeline = FilterPipeline::build_with_chains(
            &mut [serde_yaml::from_str("filter: bind_s3")?],
            &registry,
            &std::collections::HashMap::new(),
            &InsecureOptions {
                allow_private_endpoints: true,
                ..InsecureOptions::default()
            },
            &[cluster],
        )?;
        // The connector inherits listener policy via the nested pipeline visitor.
        pipeline.set_allow_private_upstreams(allow_private);
        Ok(output.lock().expect("connector slot").take().expect("S3 connector"))
    }

    fn test_store_builder(connector: SubRequestHttpConnector) -> AmazonS3Builder {
        let endpoint = connector.signing_endpoint().to_string();
        AmazonS3Builder::new()
            .with_bucket_name("test-bucket")
            .with_access_key_id("test-access-key")
            .with_secret_access_key("test-secret-key")
            .with_endpoint(endpoint)
            .with_allow_http(true)
            .with_disable_bulk_delete(true)
            .with_retry(RetryConfig {
                max_retries: 0,
                ..Default::default()
            })
            .with_http_connector(connector)
    }

    fn signed_test_store(address: &str, authority: &str) -> S3FileStore {
        let connector = bind_connector(s3_cluster(address, authority), true).expect("bind S3 connector");
        S3FileStore::new(test_store_builder(connector)).expect("build S3 client with test credentials")
    }

    const UPLOAD_CHUNK_BYTES: usize = 8192;
    const UPLOAD_BYTES: usize = 2 * UPLOAD_CHUNK_BYTES;

    #[expect(
        clippy::too_many_lines,
        reason = "asserts the HTTP contract for each operation in the S3 stub"
    )]
    async fn serve_signed_request(req: Request, host: String, release_tail: Arc<Notify>) -> Response {
        assert_eq!(req.uri().path(), "/test-bucket/files/key");
        assert_eq!(req.headers().get(header::HOST).expect("host header"), &host);
        assert_eq!(
            req.headers().get("x-test-outbound").expect("outbound chain marker"),
            "ran"
        );
        let authorization = req.headers().get(header::AUTHORIZATION).expect("signed request");
        assert!(
            authorization
                .as_bytes()
                .starts_with(b"AWS4-HMAC-SHA256 Credential=test-access-key/")
        );

        let response = Response::builder().header(header::ETAG, "\"test-object\"");
        match *req.method() {
            Method::PUT => {
                assert_eq!(
                    req.headers().get(header::CONTENT_LENGTH).expect("content length"),
                    &UPLOAD_BYTES.to_string()
                );
                assert!(!req.headers().contains_key(header::TRANSFER_ENCODING));
                let bytes = axum::body::to_bytes(req.into_body(), UPLOAD_BYTES)
                    .await
                    .expect("upload body");
                assert_eq!(bytes.len(), UPLOAD_BYTES);
                assert_eq!(
                    bytes.get(..UPLOAD_CHUNK_BYTES).expect("first segment"),
                    [b'a'; UPLOAD_CHUNK_BYTES]
                );
                assert_eq!(
                    bytes.get(UPLOAD_CHUNK_BYTES..).expect("second segment"),
                    [b'b'; UPLOAD_CHUNK_BYTES]
                );
                response.body(Body::empty()).expect("PUT response")
            },
            Method::GET => {
                let first = stream::iter([Ok::<_, std::io::Error>(Bytes::from_static(&[b'a'; UPLOAD_CHUNK_BYTES]))]);
                let tail = stream::once(async move {
                    release_tail.notified().await;
                    Ok(Bytes::from_static(&[b'b'; UPLOAD_CHUNK_BYTES]))
                });
                response
                    .header(header::LAST_MODIFIED, "Wed, 21 Oct 2015 07:28:00 GMT")
                    .header(header::CONTENT_LENGTH, UPLOAD_BYTES)
                    .body(Body::from_stream(first.chain(tail)))
                    .expect("GET response")
            },
            Method::DELETE => response
                .status(StatusCode::NO_CONTENT)
                .body(Body::empty())
                .expect("DELETE response"),
            _ => panic!("unexpected method"),
        }
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises the complete upload, download, and delete sequence"
    )]
    async fn signed_put_get_delete_run_through_the_staged_cluster() {
        const SIGNING_HOST: &str = "s3.test";
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind S3 stub");
        let address = listener.local_addr().expect("stub address").to_string();
        let release_tail = Arc::new(Notify::new());
        let router = Router::new().fallback(any({
            let release_tail = Arc::clone(&release_tail);
            move |req| serve_signed_request(req, SIGNING_HOST.to_owned(), Arc::clone(&release_tail))
        }));
        let server = tokio::spawn(async move { axum::serve(listener, router).await.expect("serve S3 stub") });

        let store = signed_test_store(&address, SIGNING_HOST);

        let mut upload = store
            .begin_write("files/key", u64::try_from(UPLOAD_BYTES).expect("upload length"))
            .await
            .expect("begin upload");
        upload
            .write_chunk(Bytes::from_static(&[b'a'; UPLOAD_CHUNK_BYTES]))
            .await
            .expect("write first segment");
        upload
            .write_chunk(Bytes::from_static(&[b'b'; UPLOAD_CHUNK_BYTES]))
            .await
            .expect("write second segment");
        assert_eq!(
            upload.finish().await.expect("commit upload"),
            u64::try_from(UPLOAD_BYTES).expect("upload length")
        );

        let mut read = timeout(Duration::from_secs(2), store.read("files/key"))
            .await
            .expect("response headers before EOF")
            .expect("open download");
        let prefix = timeout(Duration::from_secs(2), read.next())
            .await
            .expect("stream prefix before EOF")
            .expect("first chunk")
            .expect("read prefix");
        assert!(!prefix.is_empty() && prefix.iter().all(|byte| *byte == b'a'));
        release_tail.notify_one();
        let mut received = prefix.len();
        while let Some(chunk) = read.next().await {
            let chunk = chunk.expect("read streamed data");
            for (offset, byte) in chunk.iter().copied().enumerate() {
                let want = if received + offset < UPLOAD_CHUNK_BYTES {
                    b'a'
                } else {
                    b'b'
                };
                assert_eq!(byte, want);
            }
            received += chunk.len();
        }
        assert_eq!(received, UPLOAD_BYTES);
        store.delete("files/key").await.expect("send signed delete");
        server.abort();
    }

    #[derive(Default)]
    struct MultipartRequests {
        starts: usize,
        parts: usize,
        completions: Vec<Bytes>,
    }

    async fn serve_multipart(
        req: Request,
        requests: Arc<Mutex<MultipartRequests>>,
        replies: &'static [(StatusCode, &str)],
    ) -> Response {
        assert!(req.headers().contains_key(header::AUTHORIZATION));
        assert_eq!(req.headers().get("x-test-outbound").expect("outbound chain"), "ran");
        let (parts, body) = req.into_parts();
        let body = axum::body::to_bytes(body, PART_BYTES).await.expect("request body");
        let mut requests = requests.lock().expect("multipart requests");
        match (parts.method, parts.uri.query()) {
            (Method::POST, Some("uploads=")) => {
                requests.starts += 1;
                "<InitiateMultipartUploadResult><UploadId>abc</UploadId></InitiateMultipartUploadResult>"
                    .into_response()
            },
            (Method::PUT, Some("partNumber=1&uploadId=abc")) => {
                requests.parts += 1;
                assert_eq!(body.len(), PART_BYTES);
                ([(header::ETAG, "\"part-one\"")], ()).into_response()
            },
            (Method::POST, Some("uploadId=abc")) => {
                let reply = replies.get(requests.completions.len()).copied();
                requests.completions.push(body);
                reply
                    .unwrap_or((StatusCode::BAD_REQUEST, "unexpected retry"))
                    .into_response()
            },
            (Method::DELETE, _) => StatusCode::NO_CONTENT.into_response(),
            other => panic!("unexpected multipart request: {other:?}"),
        }
    }

    async fn finish_multipart(replies: &'static [(StatusCode, &str)]) -> Result<u64, FileStoreError> {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind S3 stub");
        let address = listener.local_addr().expect("stub address").to_string();
        let requests = Arc::new(Mutex::new(MultipartRequests::default()));
        let recorded = Arc::clone(&requests);
        let router = Router::new().route(
            "/test-bucket/files/key",
            any(move |req| serve_multipart(req, Arc::clone(&recorded), replies)),
        );
        let server = tokio::spawn(async move { axum::serve(listener, router).await.expect("serve S3 stub") });
        let store = signed_test_store(&address, "s3.test");
        let len = u64::try_from(PART_BYTES).expect("part length");
        let mut upload = store
            .begin_write("files/key", len)
            .await
            .expect("begin multipart upload");
        upload
            .write_chunk(Bytes::from(vec![b'x'; PART_BYTES]))
            .await
            .expect("upload part");
        let result = upload.finish().await;
        server.abort();

        let requests = requests.lock().expect("multipart requests");
        assert_eq!((requests.starts, requests.parts), (1, 1));
        assert_eq!(requests.completions.len(), replies.len());
        let first = requests.completions.first().expect("completion");
        assert!(std::str::from_utf8(first).expect("completion XML").contains("part-one"));
        assert!(requests.completions.iter().all(|body| body == first));
        result
    }

    const SLOW_DOWN: &str = "<Error><Code>SlowDown</Code></Error>";

    #[tokio::test]
    async fn embedded_s3_error_retries_only_multipart_completion() {
        const ERROR: &str = " \n<?xml version=\"1.0\"?><Error><Code>InternalError</Code></Error>";
        const SUCCESS: &str = "<CompleteMultipartUploadResult><ETag>object</ETag></CompleteMultipartUploadResult>";
        let len = finish_multipart(&[(StatusCode::OK, ERROR), (StatusCode::OK, SUCCESS)])
            .await
            .expect("commit after embedded error");
        assert_eq!(len, u64::try_from(PART_BYTES).expect("part length"));
    }

    #[tokio::test]
    async fn embedded_s3_error_retries_at_most_once() {
        let result = finish_multipart(&[(StatusCode::OK, SLOW_DOWN); 2]).await;
        assert!(matches!(result, Err(FileStoreError::Backend(_))));
    }

    #[tokio::test]
    async fn permanent_and_http_errors_do_not_trigger_completion_retries() {
        const INVALID: &str = "<Error><Code>InvalidPart</Code><Message>InternalError</Message></Error>";
        let permanent = finish_multipart(&[(StatusCode::OK, INVALID)]).await;
        assert!(matches!(permanent, Err(FileStoreError::Backend(_))));
        let unavailable = finish_multipart(&[(StatusCode::SERVICE_UNAVAILABLE, SLOW_DOWN)]).await;
        assert!(matches!(unavailable, Err(FileStoreError::Backend(_))));
    }

    fn paced_download(release: Arc<Notify>) -> Response {
        let chunks = stream::iter([b"a", b"b", b"c"]).then(move |chunk| {
            let release = Arc::clone(&release);
            async move {
                release.notified().await;
                Ok::<_, std::io::Error>(Bytes::from_static(chunk))
            }
        });
        Response::builder()
            .header(header::ETAG, "\"test-object\"")
            .header(header::LAST_MODIFIED, "Wed, 21 Oct 2015 07:28:00 GMT")
            .header(header::CONTENT_LENGTH, 3)
            .body(Body::from_stream(chunks))
            .expect("GET response")
    }

    /// Release `a`, `b`, `c` at 18, 36 and 54 seconds, below the per-read idle limit.
    /// Return only the bytes that arrive before the first deadline.
    async fn download_with_deadlines(options: ClientOptions, cluster_ms: u64) -> Vec<u8> {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind S3 stub");
        let address = listener.local_addr().expect("stub address").to_string();
        let release = Arc::new(Notify::new());
        let gate = Arc::clone(&release);
        let router = Router::new().fallback(get(move || async move { paced_download(gate) }));
        let server = tokio::spawn(async move { axum::serve(listener, router).await.expect("serve S3 stub") });
        let mut cluster = s3_cluster(&address, "s3.test");
        cluster.retry_policy.get_or_insert_default().request_timeout_ms = Some(cluster_ms);
        let connector = bind_connector(cluster, true).expect("bind S3 connector");
        let builder = test_store_builder(connector).with_client_options(options.with_allow_http(true));
        let store = S3FileStore::new(builder).expect("build S3 client");
        let mut read = store.read("files/key").await.expect("open download");
        let mut received = Vec::new();
        for _ in 0..3 {
            // Advance only between reads: real socket I/O must not auto-advance Tokio's clock.
            tokio::time::pause();
            tokio::time::advance(Duration::from_secs(18)).await;
            tokio::time::resume();
            release.notify_one();
            match read.next().await.expect("streamed chunk") {
                Ok(chunk) => received.extend_from_slice(&chunk),
                Err(FileStoreError::Backend(source)) if source.to_string().contains("S3 exchange interrupted") => break,
                Err(error) => panic!("unexpected stream error: {error:?}"),
            }
        }
        assert!(read.next().await.is_none());
        server.abort();
        received
    }

    #[tokio::test]
    async fn healthy_download_can_outlast_the_sdk_default() {
        let options = ClientOptions::new().with_timeout_disabled();
        assert_eq!(download_with_deadlines(options, 60_000).await, b"abc");
    }

    #[tokio::test]
    async fn cluster_deadline_still_bounds_the_stream_without_an_sdk_timeout() {
        let options = ClientOptions::new().with_timeout_disabled();
        assert_eq!(download_with_deadlines(options, 45_000).await, b"ab");
    }

    #[tokio::test]
    async fn sdk_default_limits_the_stream_for_direct_callers() {
        assert_eq!(download_with_deadlines(ClientOptions::new(), 60_000).await, b"a");
    }

    #[tokio::test]
    async fn explicit_sdk_timeout_can_shorten_the_cluster_deadline() {
        let options = ClientOptions::new().with_timeout(Duration::from_secs(45));
        assert_eq!(download_with_deadlines(options, 60_000).await, b"ab");
    }

    async fn assert_read_hits_response_ceiling(store: &S3FileStore, key: &str) {
        let Err(FileStoreError::Backend(source)) = store.read(key).await else {
            panic!("expected a backend error for {key}");
        };
        assert!(
            source.to_string().contains("S3 response exceeds byte limit"),
            "expected the response byte limit error, got {source}"
        );
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "checks both response modes against a single S3 stub"
    )]
    async fn error_and_non_download_bodies_obey_the_buffered_ceiling() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind S3 stub");
        let host = listener.local_addr().expect("stub address").to_string();
        let router = Router::new()
            .route(
                "/test-bucket/files/missing",
                get(|| async { (StatusCode::NOT_FOUND, [b'x'; RESPONSE_LIMIT_BYTES]) }),
            )
            .route(
                "/test-bucket/files/oversized-error",
                get(|| async {
                    let chunks = [
                        Bytes::from_static(&[b'x'; RESPONSE_LIMIT_BYTES]),
                        Bytes::from_static(b"x"),
                    ];
                    let stream = stream::iter(chunks.map(Ok::<_, std::io::Error>));
                    (StatusCode::NOT_FOUND, Body::from_stream(stream))
                }),
            )
            .route(
                "/test-bucket/files/oversized-delete",
                delete(|| async { (StatusCode::BAD_REQUEST, [b'x'; RESPONSE_LIMIT_BYTES + 1]) }),
            );
        let server = tokio::spawn(async move { axum::serve(listener, router).await.expect("serve S3 stub") });
        let store = signed_test_store(&host, &host);

        let Err(FileStoreError::Backend(source)) = store.read("files/missing").await else {
            panic!("expected an object-not-found error");
        };
        assert!(matches!(
            source.downcast_ref::<object_store::Error>(),
            Some(object_store::Error::NotFound { .. })
        ));
        assert_read_hits_response_ceiling(&store, "files/oversized-error").await;
        let Err(FileStoreError::Backend(source)) = store.delete("files/oversized-delete").await else {
            panic!("expected an oversized delete response error");
        };
        assert!(
            source.to_string().contains("S3 response exceeds byte limit"),
            "{source}"
        );
        server.abort();
    }

    #[tokio::test]
    async fn hostname_resolving_to_loopback_requires_private_upstream_permission() {
        // Bind Core's preferred address, but keep the hostname in the cluster:
        // literal IPs bypass the private DNS answer check.
        let loopback = resolve_address("localhost:0").await.expect("resolve localhost");
        assert!(loopback.ip().is_loopback());
        let listener = TcpListener::bind(loopback).await.expect("bind S3 stub");
        let port = listener.local_addr().expect("stub address").port();
        let address = format!("localhost:{port}");
        let connector = bind_connector(s3_cluster(&address, "s3.test"), false).expect("bind cluster");
        let denied = S3FileStore::new(test_store_builder(connector)).expect("build S3 client");
        let result = tokio::select! {
            _ = listener.accept() => panic!("blocked request reached the S3 stub"),
            result = denied.read("files/key") => result,
        };
        assert!(matches!(result, Err(FileStoreError::Backend(_))));

        let router = Router::new().route(
            "/test-bucket/files/key",
            get(|| async { ([(header::LAST_MODIFIED, "Wed, 21 Oct 2015 07:28:00 GMT")], "x") }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, router).await.expect("serve S3 stub") });
        let allowed = signed_test_store(&address, "s3.test");
        let mut read = allowed.read("files/key").await.expect("allow private upstream");
        assert_eq!(read.next().await.expect("stub body").expect("read body"), "x");
        server.abort();
    }

    #[tokio::test]
    async fn configured_user_agent_is_only_a_fallback() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind S3 stub");
        let address = listener.local_addr().expect("stub address").to_string();
        let router = Router::new().fallback(any(|req: Request| async move {
            let expected = match *req.method() {
                Method::DELETE => "files-client/1.0",
                Method::GET => "request-client/2.0",
                _ => panic!("unexpected method"),
            };
            let agents = req.headers().get_all(header::USER_AGENT);
            assert_eq!(agents.iter().collect::<Vec<_>>(), [expected]);
            StatusCode::NO_CONTENT
        }));
        let server = tokio::spawn(async move { axum::serve(listener, router).await.expect("serve S3 stub") });

        let connector = bind_connector(s3_cluster(&address, "s3.test"), true).expect("bind S3 connector");
        let options = ClientOptions::new()
            .with_allow_http(true)
            .with_user_agent(header::HeaderValue::from_static("files-client/1.0"));
        let client = connector.connect(&options).expect("build SDK HTTP client");
        let store =
            S3FileStore::new(test_store_builder(connector).with_client_options(options)).expect("build S3 client");
        store.delete("files/key").await.expect("send signed delete");

        let request = http::Request::get("http://s3.test/test-bucket/files/key")
            .header(header::AUTHORIZATION, "AWS4-HMAC-SHA256 test-signature")
            .header(header::USER_AGENT, "request-client/2.0")
            .body(HttpRequestBody::empty())
            .expect("signed request");
        client.execute(request).await.expect("send signed GET");
        server.abort();
    }

    #[tokio::test]
    async fn signing_origin_mismatch_and_credential_requests_fail_before_dial() {
        let connector = bind_connector(s3_cluster("127.0.0.1:9", "s3.test"), true).expect("bind S3 connector");
        let client = connector
            .connect(&ClientOptions::new().with_allow_http(true))
            .expect("build SDK HTTP client");
        let mismatch = http::Request::get("http://different.test/test-bucket/key")
            .header(header::AUTHORIZATION, "AWS4-HMAC-SHA256 test-signature")
            .body(HttpRequestBody::empty())
            .expect("signed request");
        let error = client
            .execute(mismatch)
            .await
            .expect_err("reject a different signing host");
        assert_eq!(error.kind(), HttpErrorKind::Unknown);
        assert!(error.to_string().contains("signing origin does not match the cluster"));

        let metadata = http::Request::put("http://s3.test/latest/api/token")
            .body(HttpRequestBody::empty())
            .expect("metadata request");
        let error = client
            .execute(metadata)
            .await
            .expect_err("reject a credential-provider call");
        assert_eq!(error.kind(), HttpErrorKind::Unknown);
        assert!(error.to_string().contains("require SigV4 authorization"));
    }

    #[test]
    fn signing_authority_and_base_path_are_validated_during_pipeline_build() {
        for (http, expected) in [
            ("", "requires a fixed http.authority"),
            ("authority: { from: endpoint }", "requires a fixed http.authority"),
            ("authority: 's3.test:80'", "requires a canonical host"),
            (
                "authority: 's3.test', base_path: '/prefix'",
                "cannot set http.base_path",
            ),
        ] {
            let cluster = serde_yaml::from_str(&format!(
                "name: files-s3\nendpoints: ['127.0.0.1:9000']\nhttp: {{ {http} }}"
            ))
            .expect("test cluster");
            let error = bind_connector(cluster, true).expect_err("reject invalid signing config");
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[test]
    fn plaintext_cluster_requires_http_opt_in() {
        let connector = bind_connector(s3_cluster("127.0.0.1:9000", "s3.test"), true).expect("bind S3 connector");
        for options in [ClientOptions::new(), ClientOptions::new().with_allow_http(false)] {
            let error = connector.connect(&options).expect_err("reject plaintext S3");
            assert!(error.to_string().contains("allow_http"), "{error}");
        }
        connector
            .connect(&ClientOptions::new().with_allow_http(true))
            .expect("explicitly allow plaintext S3");
    }

    #[test]
    fn resolved_tls_and_authority_supply_the_signing_endpoint() {
        let cluster = serde_yaml::from_str(
            "name: files-s3\nendpoints: ['127.0.0.1:9000']\nhttp: { authority: 's3.test:8443', base_path: '/' }\ntls: {}",
        )
        .expect("test cluster");
        let connector = bind_connector(cluster, true).expect("bind S3 connector");
        assert_eq!(connector.signing_endpoint(), "https://s3.test:8443/");
        connector
            .connect(&ClientOptions::new())
            .expect("TLS is allowed by default");
    }

    fn listing_keys(response: &Value, field: &str) -> Vec<String> {
        let listing = response.as_object().expect("AWS CLI listing must be a JSON object");
        let Some(entries) = listing.get(field) else {
            return Vec::new();
        };
        entries
            .as_array()
            .unwrap_or_else(|| panic!("AWS CLI {field} must be an array"))
            .iter()
            .map(|entry| {
                entry
                    .get("Key")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("AWS CLI {field} entry must have a string Key"))
                    .to_owned()
            })
            .collect()
    }

    struct RustFs {
        endpoint: String,
        region: String,
        bucket: String,
        access_key: String,
        secret_key: String,
    }

    impl RustFs {
        fn from_env() -> Self {
            fn required(name: &str) -> String {
                std::env::var(name)
                    .ok()
                    .filter(|value| !value.is_empty())
                    .unwrap_or_else(|| panic!("{name} is required for RustFS E2E tests"))
            }

            Self {
                endpoint: required("RUSTFS_S3_ENDPOINT"),
                region: required("RUSTFS_S3_REGION"),
                bucket: required("RUSTFS_S3_BUCKET"),
                access_key: required("AWS_ACCESS_KEY_ID"),
                secret_key: required("AWS_SECRET_ACCESS_KEY"),
            }
        }

        fn store(&self) -> S3FileStore {
            self.store_with_credentials(&self.access_key, &self.secret_key)
        }

        fn store_with_credentials(&self, access_key: &str, secret_key: &str) -> S3FileStore {
            let endpoint: http::Uri = self.endpoint.parse().expect("RustFS endpoint");
            let authority = endpoint.authority().expect("RustFS authority").as_str();
            let connector = bind_connector(s3_cluster(authority, authority), true).expect("bind RustFS");
            let builder = AmazonS3Builder::new()
                .with_endpoint(connector.signing_endpoint().to_string())
                .with_allow_http(true)
                .with_region(&self.region)
                .with_bucket_name(&self.bucket)
                .with_access_key_id(access_key)
                .with_secret_access_key(secret_key)
                .with_virtual_hosted_style_request(false)
                .with_retry(RetryConfig {
                    max_retries: 0,
                    ..RetryConfig::default()
                })
                .with_http_connector(connector);
            S3FileStore::new(builder).expect("build RustFS S3 client")
        }

        /// AWS CLI is deliberately independent of the `object_store` S3 client.
        fn s3api(&self, operation: &str, args: &[&str]) -> Value {
            let output = Command::new("aws")
                .args([
                    "--endpoint-url",
                    &self.endpoint,
                    "--region",
                    &self.region,
                    "s3api",
                    operation,
                ])
                .args(args)
                .args(["--output", "json", "--no-cli-pager"])
                .env("AWS_ACCESS_KEY_ID", &self.access_key)
                .env("AWS_SECRET_ACCESS_KEY", &self.secret_key)
                .env("AWS_EC2_METADATA_DISABLED", "true")
                .env("AWS_MAX_ATTEMPTS", "1")
                .output()
                .expect("run AWS CLI against RustFS");
            assert!(
                output.status.success(),
                "aws s3api {operation} failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            serde_json::from_slice(&output.stdout).expect("AWS CLI JSON response")
        }

        fn objects(&self) -> Vec<String> {
            listing_keys(&self.s3api("list-objects-v2", &["--bucket", &self.bucket]), "Contents")
        }

        fn uploads(&self) -> Vec<String> {
            // List the whole isolated bucket: RustFS excludes some prefix-filter
            // listing edge cases from its default compatibility gate.
            listing_keys(
                &self.s3api("list-multipart-uploads", &["--bucket", &self.bucket]),
                "Uploads",
            )
        }

        fn assert_no_object_or_upload(&self, key: &str) {
            assert!(
                !self.objects().iter().any(|object| object == key),
                "completed object remains: {key}"
            );
            assert!(self.uploads().is_empty(), "multipart uploads remain in test bucket");
        }
    }

    #[test]
    fn listing_keys_accepts_empty_and_rejects_malformed_cli_responses() {
        use serde_json::json;

        for field in ["Contents", "Uploads"] {
            assert!(listing_keys(&json!({}), field).is_empty());
        }
        assert!(listing_keys(&json!({"Contents": []}), "Contents").is_empty());
        assert!(listing_keys(&json!({"Uploads": []}), "Uploads").is_empty());
        assert_eq!(
            listing_keys(&json!({"Contents": [{"Key": "files/a"}]}), "Contents"),
            ["files/a"]
        );
        assert_eq!(
            listing_keys(&json!({"Uploads": [{"Key": "files/b"}]}), "Uploads"),
            ["files/b"]
        );

        for (response, field) in [
            (json!(null), "Contents"),
            (json!({"Contents": null}), "Contents"),
            (json!({"Contents": {}}), "Contents"),
            (json!({"Contents": [{}]}), "Contents"),
            (json!({"Contents": [{"Key": 42}]}), "Contents"),
            (json!({"Uploads": null}), "Uploads"),
            (json!({"Uploads": {}}), "Uploads"),
            (json!({"Uploads": [{}]}), "Uploads"),
            (json!({"Uploads": [{"Key": 42}]}), "Uploads"),
        ] {
            assert!(
                std::panic::catch_unwind(|| listing_keys(&response, field)).is_err(),
                "{field} should reject {response}"
            );
        }
    }

    #[tokio::test]
    #[ignore = "requires the dedicated RustFS E2E lane"]
    #[expect(clippy::too_many_lines, reason = "checks both empty and small object lifecycles")]
    async fn empty_and_small_uploads_stream_back_and_delete_physically() {
        let config = RustFs::from_env();
        let store = config.store();

        for (key, chunk, expected) in [
            ("files/empty", None, b"".as_slice()),
            (
                "files/small",
                Some(Bytes::from_static(b"small file")),
                b"small file".as_slice(),
            ),
        ] {
            let mut upload = store.begin_write(key, 64).await.expect("begin upload");
            if let Some(chunk) = chunk {
                upload.write_chunk(chunk).await.expect("write chunk");
            }
            let written = upload.finish().await.expect("finish upload");
            assert_eq!(written, u64::try_from(expected.len()).expect("test length"));
            assert!(
                config.objects().iter().any(|object| object == key),
                "object was not committed: {key}"
            );

            let mut read = store.read(key).await.expect("open stream");
            let mut received = Vec::new();
            while let Some(chunk) = read.next().await {
                received.extend_from_slice(&chunk.expect("read chunk"));
            }
            assert_eq!(received, expected);

            store.delete(key).await.expect("delete object");
            assert!(
                !config.objects().iter().any(|object| object == key),
                "physical delete failed: {key}"
            );
            store.delete(key).await.expect("repeated delete");
            assert!(matches!(store.read(key).await, Err(FileStoreError::Backend(_))));
        }
        assert!(config.uploads().is_empty());
    }

    #[tokio::test]
    #[ignore = "requires the dedicated RustFS E2E lane"]
    #[expect(
        clippy::too_many_lines,
        reason = "checks both S3 upload branches and exact reservation"
    )]
    async fn part_size_and_exact_reservation_boundaries() {
        let config = RustFs::from_env();
        let store = config.store();
        let cases: [(&str, &[usize], usize, bool); 3] = [
            ("files/part-below", &[PART_BYTES - 1], PART_BYTES, false),
            ("files/part-exact", &[PART_BYTES], PART_BYTES + 1, true),
            ("files/reservation-exact", &[PART_BYTES, 1], PART_BYTES + 1, true),
        ];

        for (key, chunks, reservation, multipart) in cases {
            let expected_len: usize = chunks.iter().sum();
            let mut upload = store
                .begin_write(key, u64::try_from(reservation).expect("test reservation"))
                .await
                .expect("begin boundary upload");
            for &len in chunks {
                upload
                    .write_chunk(Bytes::from(vec![b'x'; len]))
                    .await
                    .expect("write boundary chunk");
            }

            let uploads = config.uploads();
            if multipart {
                assert_eq!(uploads, [key], "expected multipart upload for {key}");
            } else {
                assert!(uploads.is_empty(), "unexpected multipart upload for {key}");
            }
            assert!(
                !config.objects().iter().any(|object| object == key),
                "object was visible before finish: {key}"
            );

            let written = upload.finish().await.expect("finish boundary upload");
            let expected_bytes = u64::try_from(expected_len).expect("test length");
            assert_eq!(written, expected_bytes, "{key}");
            assert!(config.uploads().is_empty(), "multipart upload remains: {key}");
            let head = config.s3api("head-object", &["--bucket", &config.bucket, "--key", key]);
            assert_eq!(head.get("ContentLength").and_then(Value::as_u64), Some(expected_bytes));

            let mut read = store.read(key).await.expect("open boundary stream");
            let mut received = 0;
            while let Some(chunk) = read.next().await {
                let chunk = chunk.expect("read boundary chunk");
                assert!(chunk.iter().all(|byte| *byte == b'x'), "incorrect bytes in {key}");
                received += chunk.len();
            }
            assert_eq!(received, expected_len, "{key}");

            store.delete(key).await.expect("delete boundary object");
            config.assert_no_object_or_upload(key);
        }
    }

    #[tokio::test]
    #[ignore = "requires the dedicated RustFS E2E lane"]
    #[expect(
        clippy::too_many_lines,
        clippy::indexing_slicing,
        reason = "verifies every byte without buffering the read"
    )]
    async fn multipart_upload_preserves_order_and_reports_actual_byte_count() {
        let config = RustFs::from_env();
        let store = config.store();
        let key = "files/multipart";
        // Send the bytes at the first part boundary and the file tail one byte at a time.
        let segments = [
            (b'a', PART_BYTES - 3, PART_BYTES),
            (b'b', 7, 1),
            (b'c', PART_BYTES + 5, PART_BYTES + 5),
            (b'd', 4, 1),
        ];
        let expected_len: usize = segments.iter().map(|(_, len, _)| len).sum();
        // Give a larger allowance so the return value must be the counted bytes.
        let mut upload = store.begin_write(key, u64::MAX).await.expect("begin multipart upload");
        for &(byte, len, fragment_bytes) in &segments {
            let mut data = Bytes::from(vec![byte; len]);
            while !data.is_empty() {
                let fragment = data.split_to(data.len().min(fragment_bytes));
                upload.write_chunk(fragment).await.expect("write multipart fragment");
            }
        }
        assert_eq!(
            config.uploads(),
            [key],
            "expected an active multipart upload before finish"
        );
        assert!(
            !config.objects().iter().any(|object| object == key),
            "multipart object was visible before finish: {key}"
        );

        let written = upload.finish().await.expect("finish multipart upload");
        assert_eq!(written, u64::try_from(expected_len).expect("test length"));
        assert!(config.uploads().is_empty(), "multipart upload remains after finish");

        let mut read = store.read(key).await.expect("open multipart stream");
        let mut offset = 0;
        while let Some(chunk) = read.next().await {
            let chunk = chunk.expect("multipart read chunk");
            let mut remaining = chunk.as_ref();
            while !remaining.is_empty() {
                let (expected_byte, segment_end) = segments
                    .iter()
                    .scan(0, |end, (byte, len, _)| {
                        *end += len;
                        Some((*byte, *end))
                    })
                    .find(|(_, end)| offset < *end)
                    .expect("read more bytes than uploaded");
                let take = remaining.len().min(segment_end - offset);
                assert!(remaining[..take].iter().all(|byte| *byte == expected_byte));
                remaining = &remaining[take..];
                offset += take;
            }
        }
        assert_eq!(offset, expected_len);
        store.delete(key).await.expect("delete multipart object");
        config.assert_no_object_or_upload(key);
    }

    #[tokio::test]
    #[ignore = "requires the dedicated RustFS E2E lane"]
    async fn explicit_abort_removes_started_multipart_upload() {
        let config = RustFs::from_env();
        let store = config.store();
        let key = "files/aborted";
        let mut upload = store.begin_write(key, u64::MAX).await.expect("begin upload");
        upload
            .write_chunk(Bytes::from(vec![b'x'; PART_BYTES + 1]))
            .await
            .expect("write multipart part");

        assert_eq!(config.uploads(), [key], "expected an active multipart upload");
        upload.abort().await.expect("abort multipart upload");
        config.assert_no_object_or_upload(key);
    }

    #[tokio::test]
    #[ignore = "requires the dedicated RustFS E2E lane"]
    async fn size_limit_failure_aborts_started_multipart_upload() {
        let config = RustFs::from_env();
        let store = config.store();
        let key = "files/size-failure";
        let mut upload = store
            .begin_write(key, u64::try_from(PART_BYTES + 1).expect("test length"))
            .await
            .expect("begin upload");
        upload
            .write_chunk(Bytes::from(vec![b'x'; PART_BYTES + 1]))
            .await
            .expect("write multipart part");

        assert_eq!(config.uploads(), [key], "expected an active multipart upload");
        let result = upload.write_chunk(Bytes::from_static(b"!")).await;
        assert!(matches!(result, Err(FileStoreError::UploadTooLarge)));
        upload.abort().await.expect("abort oversized upload");
        config.assert_no_object_or_upload(key);
    }

    #[tokio::test]
    #[ignore = "requires the dedicated RustFS E2E lane"]
    async fn missing_object_and_backend_failure_are_backend_errors() {
        let config = RustFs::from_env();
        let store = config.store();
        let missing_key = "files/missing";
        config.assert_no_object_or_upload(missing_key);
        assert!(matches!(store.read(missing_key).await, Err(FileStoreError::Backend(_))));

        let existing_key = "files/backend-auth";
        let mut upload = store.begin_write(existing_key, 7).await.expect("begin seed upload");
        upload
            .write_chunk(Bytes::from_static(b"present"))
            .await
            .expect("write seed chunk");
        upload.finish().await.expect("seed object for authentication failure");
        assert!(config.objects().iter().any(|object| object == existing_key));

        let invalid_credentials = config.store_with_credentials("wrong-access-key", "wrong-secret-key");
        assert!(matches!(
            invalid_credentials.read(existing_key).await,
            Err(FileStoreError::Backend(_))
        ));
        let denied_key = "files/backend-denied";
        let denied = invalid_credentials
            .begin_write(denied_key, 1)
            .await
            .expect("begin denied upload");
        assert!(matches!(denied.finish().await, Err(FileStoreError::Backend(_))));
        config.assert_no_object_or_upload(denied_key);
        store.delete(existing_key).await.expect("delete seeded object");
        config.assert_no_object_or_upload(existing_key);
    }
}
