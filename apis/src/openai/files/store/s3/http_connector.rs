// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Staged S3 callouts. The SDK endpoint supplies the `SigV4` authority, and the
//! bound cluster supplies the actual destination and connection policy.

use std::{
    fmt,
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use futures::{StreamExt as _, stream};
use http::{HeaderValue, Method, StatusCode, Uri, header};
use http_body::Frame;
use http_body_util::{BodyExt as _, StreamBody};
use object_store::{
    BackoffConfig, ClientConfigKey, ClientOptions,
    client::{
        HttpClient, HttpConnector, HttpError, HttpErrorKind, HttpRequest, HttpRequestBody, HttpResponse,
        HttpResponseBody, HttpService,
    },
};
use praxis_core::config::ChainRef;
use praxis_filter::{
    CalloutOutcome, CalloutResponse, CalloutResponseTooLarge, CalloutTransportFailure, ChainBindingContext,
    ClassifiedCallout, ClusterRef, FilterError, FilterPipeline, FilteredSubrequestExecutor, RequestExtensions,
    StagedCluster, StagedResponseMode, StreamingResponseBody, SubRequestResponseMode, SubrequestRuntime,
};
use sync_wrapper::SyncStream;

use crate::{
    openai::files::store::object_store_adapter::StreamFileDownload,
    subrequest::{SubRequest, SubRequestClient},
};

/// The executor needs a finite deadline even without an SDK timeout. Use the
/// largest `retry_policy.request_timeout_ms` Core accepts; the staged cluster
/// enforces any shorter deadline across retries and streaming delivery.
const MAX_CLUSTER_REQUEST_TIMEOUT: Duration = Duration::from_hours(1);

/// HTTP connector for S3 requests signed by `object_store` with explicit credentials.
///
/// Use [`Self::signing_endpoint`] for the SDK endpoint and pass this connector
/// to [`AmazonS3Builder::with_http_connector`](object_store::aws::AmazonS3Builder::with_http_connector).
/// The cluster supplies DNS, endpoint selection, TLS, and connection policy.
/// A cluster without TLS requires an explicit opt-in via [`ClientOptions::with_allow_http`].
/// The `User-Agent` from [`ClientOptions`] applies only when the request omits
/// it ([RFC 9110, Section 10.1.5](https://www.rfc-editor.org/rfc/rfc9110.html#section-10.1.5)).
/// Outbound filters must preserve the signed request's method, URI, headers,
/// and body. Leave transport retries to the cluster and disable SDK retries.
/// The connector retries `CompleteMultipartUpload` once if S3 returns HTTP 200
/// with a transient XML error.
///
/// [`ClientOptions::with_timeout`] limits the entire exchange, including the
/// response body (30 seconds by default). With [`ClientOptions::with_timeout_disabled`],
/// the cluster's `retry_policy.request_timeout_ms` applies, or one hour if unset.
///
/// On a buffered outbound chain, direct `AmazonS3` object reads fail if the
/// response exceeds the buffer limit. To stream file downloads, call
/// [`FileStore::read`](crate::openai::files::FileStore::read) on
/// [`S3FileStore`](crate::openai::files::S3FileStore).
#[derive(Clone)]
pub struct SubRequestHttpConnector {
    /// Shared executor transport.
    client: SubRequestClient,
    /// Cluster resolved against the active pipeline generation.
    cluster: ClusterRef,
    /// Signing origin derived from the resolved cluster at build time.
    endpoint: Uri,
    /// Shared with the owner so Core can install runtime resources before serving.
    outbound: Arc<Mutex<Arc<FilterPipeline>>>,
}

impl fmt::Debug for SubRequestHttpConnector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubRequestHttpConnector")
            .field("cluster", &self.cluster.name())
            .finish_non_exhaustive()
    }
}

impl SubRequestHttpConnector {
    /// Resolve a named cluster and outbound chain during pipeline construction.
    ///
    /// # Errors
    /// Returns a config error if the cluster or chain cannot be resolved, or
    /// if the cluster has no fixed signing authority or rewrites the path.
    pub fn bind(
        binding: &ChainBindingContext<'_>,
        client: SubRequestClient,
        cluster_name: &str,
        chain: &ChainRef,
    ) -> Result<Self, FilterError> {
        let cluster = binding.cluster(cluster_name)?;
        let endpoint = signing_endpoint(&cluster)?;
        Ok(Self {
            client,
            cluster,
            endpoint,
            outbound: Arc::new(Mutex::new(Arc::new(binding.bind_chain(chain)?))),
        })
    }

    /// The origin to sign against with the SDK, derived from `http.authority`.
    #[must_use]
    pub const fn signing_endpoint(&self) -> &Uri {
        &self.endpoint
    }

    /// Forward the owning filter's `visit_nested_pipelines` callback during
    /// pipeline configuration so Core can install cluster runtime policy.
    pub fn visit_outbound_pipeline(&self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
        let mut outbound = self.outbound.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pipeline) = Arc::get_mut(&mut outbound) {
            visitor(pipeline);
        } else {
            debug_assert!(false, "S3 outbound pipeline must be configured before serving");
        }
    }
}

/// Derive the SDK endpoint from the authority Core will send. The SDK
/// lowercases DNS names and removes default ports before signing.
fn signing_endpoint(cluster: &ClusterRef) -> Result<Uri, FilterError> {
    let authority = cluster.authority().ok_or_else(|| -> FilterError {
        format!("S3 cluster '{}' requires a fixed http.authority", cluster.name()).into()
    })?;
    if cluster.base_path().is_some() {
        return Err(format!("S3 cluster '{}' cannot set http.base_path", cluster.name()).into());
    }
    let scheme = if cluster.uses_tls() { "https" } else { "http" };
    let invalid_authority = || -> FilterError {
        format!(
            "S3 cluster '{}' requires a canonical host and optional non-default port in http.authority",
            cluster.name()
        )
        .into()
    };
    let endpoint = format!("{scheme}://{authority}/");
    let url = url::Url::parse(&endpoint).map_err(|_error| invalid_authority())?;
    if authority.contains('@') || &url[url::Position::BeforeHost..url::Position::AfterPort] != authority {
        return Err(invalid_authority());
    }
    endpoint.parse().map_err(|_error| invalid_authority())
}

impl HttpConnector for SubRequestHttpConnector {
    fn connect(&self, options: &ClientOptions) -> object_store::Result<HttpClient> {
        validate_options(&self.cluster, options)?;
        let timeout = option_duration(options, ClientConfigKey::Timeout)?.unwrap_or(MAX_CLUSTER_REQUEST_TIMEOUT);
        let user_agent = options
            .get_config_value(&ClientConfigKey::UserAgent)
            .map(HeaderValue::try_from)
            .transpose()
            .map_err(|_error| invalid_option(ClientConfigKey::UserAgent))?;
        Ok(HttpClient::new(SubRequestHttpService {
            connector: self.clone(),
            timeout,
            user_agent,
        }))
    }
}

/// Enforce the SDK's HTTPS policy and reject overrides of cluster connection settings.
fn validate_options(cluster: &ClusterRef, options: &ClientOptions) -> object_store::Result<()> {
    if !cluster.uses_tls() && !option_enabled(options, ClientConfigKey::AllowHttp)? {
        return Err(object_store::Error::NotSupported {
            source: format!(
                "S3 cluster '{}' requires TLS unless store.s3.allow_http is true",
                cluster.name()
            )
            .into(),
        });
    }
    let proxy_keys = [
        ClientConfigKey::ProxyUrl,
        ClientConfigKey::ProxyCaCertificate,
        ClientConfigKey::ProxyExcludes,
    ];
    if options.dns_resolver().is_some()
        || proxy_keys.iter().any(|key| options.get_config_value(key).is_some())
        || option_enabled(options, ClientConfigKey::AllowInvalidCertificates)?
        || option_enabled(options, ClientConfigKey::NoSystemCertificates)?
    {
        return Err(object_store::Error::NotSupported {
            source: "S3 DNS and TLS settings are supplied by the cluster and the connector uses direct connections"
                .into(),
        });
    }
    Ok(())
}

/// Parse a boolean from `object_store`'s string-valued client options.
fn option_enabled(options: &ClientOptions, key: ClientConfigKey) -> object_store::Result<bool> {
    let value = options.get_config_value(&key).unwrap_or_default();
    match value.to_ascii_lowercase().as_str() {
        "false" | "0" | "off" | "no" | "n" => Ok(false),
        "true" | "1" | "on" | "yes" | "y" => Ok(true),
        _ => Err(invalid_option(key)),
    }
}

/// Parse a timeout from `object_store`'s string-valued client options.
fn option_duration(options: &ClientOptions, key: ClientConfigKey) -> object_store::Result<Option<Duration>> {
    options
        .get_config_value(&key)
        .map(|value| humantime::parse_duration(&value).map_err(|_error| invalid_option(key)))
        .transpose()
}

/// Report only the setting name, which cannot contain credentials.
fn invalid_option(key: ClientConfigKey) -> object_store::Error {
    object_store::Error::Generic {
        store: "Praxis HTTP connector",
        source: format!("invalid {key:?} setting").into(),
    }
}

/// SDK-facing service operating on the configured S3 cluster.
#[derive(Debug)]
struct SubRequestHttpService {
    /// Binding shared by every exchange.
    connector: SubRequestHttpConnector,
    /// Deadline for one S3 exchange, including streaming delivery.
    timeout: Duration,
    /// Default identifier supplied by the SDK caller.
    user_agent: Option<HeaderValue>,
}

#[async_trait]
impl HttpService for SubRequestHttpService {
    async fn call(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
        require_signed_origin(&req, self.connector.signing_endpoint())?;
        let (mut parts, body) = req.into_parts();
        if let Some(user_agent) = &self.user_agent {
            parts
                .headers
                .entry(header::USER_AGENT)
                .or_insert_with(|| user_agent.clone());
        }
        let stream_download = parts.method == Method::GET && parts.extensions.get::<StreamFileDownload>().is_some();
        let request = SubRequest {
            method: parts.method,
            uri: Uri::from(
                parts
                    .uri
                    .into_parts()
                    .path_and_query
                    .unwrap_or(http::uri::PathAndQuery::from_static("/")),
            ),
            headers: parts.headers,
            body: request_bytes(body).await?,
        };
        self.send(&request, stream_download).await
    }
}

/// Reject unsigned SDK requests and signing origins outside this store's binding.
fn require_signed_origin(request: &HttpRequest, endpoint: &Uri) -> Result<(), HttpError> {
    let uri = request.uri();
    if uri.scheme() != endpoint.scheme()
        || uri.authority().map(http::uri::Authority::as_str) != endpoint.authority().map(http::uri::Authority::as_str)
    {
        return Err(http_error(
            HttpErrorKind::Unknown,
            "S3 signing origin does not match the cluster",
        ));
    }
    if !request
        .headers()
        .get(header::AUTHORIZATION)
        .is_some_and(|authorization| authorization.as_bytes().starts_with(b"AWS4-HMAC-SHA256 "))
    {
        return Err(http_error(
            HttpErrorKind::Unknown,
            "S3 cluster requests require SigV4 authorization",
        ));
    }
    Ok(())
}

impl SubRequestHttpService {
    /// Run the signed origin-form request through the cluster's outbound pipeline.
    #[expect(clippy::large_stack_frames, reason = "the executor future is boxed before polling")]
    async fn send(&self, request: &SubRequest, stream_download: bool) -> Result<HttpResponse, HttpError> {
        let now = Instant::now();
        let deadline = now
            .checked_add(self.timeout)
            .ok_or_else(|| http_error(HttpErrorKind::Unknown, "invalid S3 request timeout"))?;
        let buffered_limit = self.connector.client.max_response_bytes();
        let outbound = Arc::clone(&self.connector.outbound.lock().unwrap_or_else(PoisonError::into_inner));
        let executor = self.executor(now, buffered_limit);
        let completion = is_multipart_completion(request);
        let dispatch = async || {
            let mut extensions = RequestExtensions::default();
            extensions.insert(StagedCluster::new(&self.connector.cluster));
            if stream_download {
                extensions.insert(StagedResponseMode(SubRequestResponseMode::Streaming));
            } else if completion {
                extensions.insert(StagedResponseMode(SubRequestResponseMode::Buffered));
            }
            Box::pin(executor.run_classified_detailed(&outbound, request, extensions, deadline))
                .await
                .map_err(|_error| http_error(HttpErrorKind::Unknown, "S3 callout failed"))
        };
        let mut result = dispatch().await?;
        let backoff = BackoffConfig::default().init_backoff;
        if completion
            && transient_completion_error(&result)
            && deadline.saturating_duration_since(Instant::now()) > backoff
        {
            drop(result);
            tokio::time::sleep(backoff).await;
            result = dispatch().await?;
        }
        callout_response(result, buffered_limit)
    }

    /// Apply the same buffering and timeout limits to every callout.
    fn executor(&self, now: Instant, buffered_limit: usize) -> FilteredSubrequestExecutor {
        FilteredSubrequestExecutor::for_callout_with_limits(
            self.connector.client.clone(),
            SubrequestRuntime::new(None, false, None, now),
            0,
            buffered_limit,
            usize::MAX,
            self.timeout,
        )
    }
}

/// Only `CompleteMultipartUpload` uses POST with an upload ID. Part uploads
/// use PUT, and initiating an upload uses `?uploads` instead.
fn is_multipart_completion(request: &SubRequest) -> bool {
    request.method == Method::POST
        && request
            .uri
            .query()
            .is_some_and(|query| query.split('&').any(|param| param.starts_with("uploadId=")))
}

/// S3 can send 200 OK before committing the upload. Match the SDK's transient
/// error codes only under a root `Error`, never in a successful result's key.
fn transient_completion_error(result: &ClassifiedCallout) -> bool {
    #[derive(serde::Deserialize)]
    enum Completion<'a> {
        Error {
            #[serde(rename = "Code")]
            code: &'a str,
        },
    }

    let CalloutOutcome::Response(CalloutResponse::Buffered(response)) = &result.outcome else {
        return false;
    };
    if result.transport_failure.is_some() || response.status != StatusCode::OK {
        return false;
    }
    let Ok(xml) = std::str::from_utf8(&response.body) else {
        return false;
    };
    matches!(quick_xml::de::from_str::<Completion<'_>>(xml), Ok(Completion::Error { code })
        if matches!(code.trim(), "InternalError" | "SlowDown" | "ServiceUnavailable" | "RequestTimeout"))
}

/// Convert the executor's result back into an SDK response or transport error.
fn callout_response(result: ClassifiedCallout, buffered_limit: usize) -> Result<HttpResponse, HttpError> {
    if let Some(failure) = result.transport_failure {
        return Err(exchange_error(failure));
    }
    match result.outcome {
        CalloutOutcome::Response(CalloutResponse::Buffered(response)) => {
            response_parts(response, |_, body| body.into())
        },
        CalloutOutcome::Response(CalloutResponse::Streaming { response, body }) => {
            response_parts(response, |status, _| {
                let limit = if status.is_success() {
                    usize::MAX
                } else {
                    buffered_limit
                };
                stream_response(body, limit)
            })
        },
        CalloutOutcome::ResponseTooLarge { .. } => Err(response_too_large()),
        _ => Err(http_error(HttpErrorKind::Unknown, "S3 callout failed")),
    }
}

/// Preserve the executor's status, version, and headers for the SDK.
fn response_parts(
    response: praxis_filter::SubResponse,
    body: impl FnOnce(StatusCode, Bytes) -> HttpResponseBody,
) -> Result<HttpResponse, HttpError> {
    let status = StatusCode::from_u16(response.status)
        .map_err(|_error| http_error(HttpErrorKind::Decode, "invalid S3 response status"))?;
    let mut http_response = HttpResponse::new(body(status, response.body));
    *http_response.status_mut() = status;
    *http_response.version_mut() = response.version;
    *http_response.headers_mut() = response.headers;
    Ok(http_response)
}

/// Forward chunks as the SDK polls the body. The SDK collects error bodies, so
/// bound them independently of the download budget after seeing the status.
fn stream_response(body: Box<dyn StreamingResponseBody>, limit: usize) -> HttpResponseBody {
    let body = stream::try_unfold((body, 0_usize), move |(mut body, received)| async move {
        let chunk = body.next_chunk().await.map_err(|error| {
            if error.is::<CalloutResponseTooLarge>() {
                response_too_large()
            } else {
                http_error(HttpErrorKind::Interrupted, "S3 exchange interrupted")
            }
        })?;
        let Some(bytes) = chunk else { return Ok(None) };
        let received = received.saturating_add(bytes.len());
        if received > limit {
            body.cancel().await;
            return Err(response_too_large());
        }
        Ok(Some((Frame::data(bytes), (body, received))))
    });
    HttpResponseBody::new(StreamBody::new(SyncStream::new(body)))
}

/// Keep a single segment as-is. The pinned client requires contiguous bytes
/// for multi-segment PUTs. The Files store bounds the size of each part.
async fn request_bytes(body: HttpRequestBody) -> Result<Bytes, HttpError> {
    let len = body.content_length();
    let mut chunks = body.into_data_stream();
    let first = chunks.next().await.transpose()?.unwrap_or_default();
    if first.len() == len {
        return Ok(first);
    }
    let mut bytes = BytesMut::with_capacity(len);
    bytes.extend_from_slice(&first);
    while let Some(chunk) = chunks.next().await {
        bytes.extend_from_slice(&chunk?);
    }
    Ok(bytes.freeze())
}

/// Preserve transport classification without exposing SDK or transport details.
fn exchange_error(error: CalloutTransportFailure) -> HttpError {
    match error {
        CalloutTransportFailure::AdmissionTimeout | CalloutTransportFailure::DeadlineExceeded => {
            http_error(HttpErrorKind::Timeout, "S3 request timed out")
        },
        CalloutTransportFailure::Connect | CalloutTransportFailure::CircuitOpen => {
            http_error(HttpErrorKind::Connect, "S3 connection failed")
        },
        CalloutTransportFailure::Io => http_error(HttpErrorKind::Interrupted, "S3 exchange interrupted"),
        CalloutTransportFailure::ResponseTooLarge { .. } => response_too_large(),
        _ => http_error(HttpErrorKind::Unknown, "S3 exchange failed"),
    }
}

/// Translate the buffered or streamed size ceiling into the SDK transport error.
fn response_too_large() -> HttpError {
    http_error(HttpErrorKind::Unknown, "S3 response exceeds byte limit")
}

/// Construct an SDK transport error with a credential-safe message.
fn http_error(kind: HttpErrorKind, message: &'static str) -> HttpError {
    HttpError::new_boxed(kind, message.into())
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "test assertions")]
#[allow(clippy::unwrap_used, reason = "tests")]
mod tests {
    use futures::FutureExt as _;

    use super::*;

    #[tokio::test]
    async fn single_segment_payload_reuses_the_original_bytes() {
        let bytes = Bytes::from_static(b"upload data");
        let ptr = bytes.as_ptr();
        let payload = object_store::PutPayload::from(bytes);
        let request = request_bytes(payload.into()).await.unwrap();
        assert_eq!(request.as_ptr(), ptr);
        assert_eq!(request, "upload data");
    }

    #[test]
    fn joining_payload_segments_allocates_linearly() {
        const CHUNK: &[u8] = &[b'x'; 4096];
        for count in [2, 16, 128] {
            let payload: object_store::PutPayload = std::iter::repeat_n(Bytes::from_static(CHUNK), count).collect();
            let len = CHUNK.len() * count;
            let allocations = allocation_counter::measure(|| {
                let request = request_bytes(payload.into()).now_or_never().unwrap().unwrap();
                assert_eq!(request.len(), len);
                assert!(request.iter().all(|byte| *byte == b'x'));
            });
            assert_eq!(allocations.bytes_total, u64::try_from(len).unwrap());
        }
    }
}
