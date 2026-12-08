// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! `object_store` transport over the shared Praxis subrequest client.

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use futures::{StreamExt as _, stream};
use http::{Method, StatusCode, Uri, Version};
use http_body::Frame;
use http_body_util::{BodyExt as _, StreamBody};
use object_store::{
    ClientConfigKey, ClientOptions,
    client::{
        HttpClient, HttpConnector, HttpError, HttpErrorKind, HttpRequest, HttpRequestBody, HttpResponse,
        HttpResponseBody, HttpService,
    },
};
use praxis_core::{
    config::UpstreamHttpVersion,
    connectivity::{ConnectionOptions, PreparedSubrequest, UrlTargetError, prepare_url_target_with_policy},
    subrequest::{StreamLimits, StreamingSubResponse},
};
use sync_wrapper::SyncStream;
use tokio::time::Instant;

use crate::{
    callout_target::AddressPolicy,
    openai::files::store::object_store_adapter::StreamFileDownload,
    subrequest::{SubRequest, SubRequestClient, SubRequestError, UrlResolutionPolicy, address_policy_hook},
};

/// HTTP connector for `object_store` using the Praxis connection pool and TLS.
///
/// Pass it to [`AmazonS3Builder::with_http_connector`](object_store::aws::AmazonS3Builder::with_http_connector).
/// Targets come from the store's trusted configuration and credential providers.
/// The connector applies Praxis address policy to every resolved target and
/// returns redirects to `object_store`. Configure credentials explicitly when
/// the default credential chain would need a blocked metadata endpoint.
///
/// [`ClientOptions`] controls cleartext HTTP, timeouts, and HTTP/2-only mode.
/// Praxis supplies DNS, certificate verification, and pooling. The connector
/// uses a 30-second header and idle timeout when no timeout is configured.
/// Successful [`S3FileStore`](super::S3FileStore) downloads stream without the
/// client's buffered response ceiling. The ceiling applies to all other bodies.
#[derive(Debug)]
pub struct SubRequestHttpConnector {
    /// Shared transport supplied by the embedding application.
    client: SubRequestClient,
    /// Whether to allow private store endpoints.
    address_policy: AddressPolicy,
}

impl SubRequestHttpConnector {
    /// Use the supplied client with public addresses only.
    #[must_use]
    pub const fn new(client: SubRequestClient) -> Self {
        Self {
            client,
            address_policy: AddressPolicy::PublicOnly,
        }
    }

    /// Allow private addresses for stores on a trusted internal network.
    #[must_use]
    pub const fn with_allow_private_addresses(mut self, allow: bool) -> Self {
        self.address_policy = AddressPolicy::from_allow_private(allow);
        self
    }
}

impl HttpConnector for SubRequestHttpConnector {
    fn connect(&self, options: &ClientOptions) -> object_store::Result<HttpClient> {
        validate_options(options)?;
        let connect_timeout = option_duration(options, ClientConfigKey::ConnectTimeout)?;
        let http_version = if option_enabled(options, ClientConfigKey::Http2Only)? {
            UpstreamHttpVersion::H2
        } else {
            UpstreamHttpVersion::H1
        };
        Ok(HttpClient::new(SubRequestHttpService {
            client: self.client.clone(),
            address_policy: self.address_policy,
            allow_http: option_enabled(options, ClientConfigKey::AllowHttp)?,
            timeout: option_duration(options, ClientConfigKey::Timeout)?,
            connection: Arc::new(ConnectionOptions {
                connection_timeout: connect_timeout,
                total_connection_timeout: connect_timeout,
                read_timeout: option_duration(options, ClientConfigKey::ReadTimeout)?,
                http_version,
                ..ConnectionOptions::default()
            }),
        }))
    }
}

/// Reject settings that would replace Praxis DNS or TLS policy or add a proxy.
fn validate_options(options: &ClientOptions) -> object_store::Result<()> {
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
            source: "S3 DNS and TLS settings are supplied by Praxis and the connector uses direct connections".into(),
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

/// Connected service with the client options for this store or credential provider.
#[derive(Debug)]
struct SubRequestHttpService {
    /// Shared pool, admission limits, and TLS trust.
    client: SubRequestClient,
    /// Address validation for DNS results and address literals.
    address_policy: AddressPolicy,
    /// Whether the store opted into cleartext HTTP.
    allow_http: bool,
    /// Overall request timeout, including reading the response body.
    timeout: Option<Duration>,
    /// Connection and read timeouts for this service.
    connection: Arc<ConnectionOptions>,
}

/// A finite bound for the header exchange and stream idle time.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

#[async_trait]
impl HttpService for SubRequestHttpService {
    #[expect(
        clippy::large_stack_frames,
        reason = "boxed Praxis preparation and transport futures"
    )]
    async fn call(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
        let (parts, body) = req.into_parts();
        let stream_download = parts.method == Method::GET && parts.extensions.get::<StreamFileDownload>().is_some();
        let url = target_url(&parts.uri, self.allow_http)?;
        let deadline = Instant::now()
            .checked_add(self.timeout.unwrap_or(DEFAULT_TIMEOUT))
            .ok_or_else(|| http_error(HttpErrorKind::Unknown, "invalid S3 request timeout"))?;
        let target = Box::pin(prepare_url_target_with_policy(
            url.as_str(),
            deadline.into_std(),
            address_policy_hook(self.address_policy),
            UrlResolutionPolicy::OperatorCached,
        ))
        .await
        .map_err(|error| target_error(&error))?;
        let prepared = target.bind(SubRequest {
            method: parts.method,
            uri: parts.uri,
            headers: parts.headers,
            body: request_bytes(body).await?,
        });

        let response = Box::pin(self.send(&prepared, deadline)).await?;
        self.response(response, deadline, stream_download)
    }
}

impl SubRequestHttpService {
    /// Try another validated address only after a pre-send connection failure.
    #[expect(
        clippy::large_stack_frames,
        reason = "the large Praxis transport future is boxed before polling"
    )]
    async fn send(&self, prepared: &PreparedSubrequest, deadline: Instant) -> Result<StreamingSubResponse, HttpError> {
        let limits = StreamLimits {
            idle_timeout: self.connection.read_timeout.or(self.timeout).unwrap_or(DEFAULT_TIMEOUT),
            max_stream_duration: None,
            max_total_bytes: None,
        };
        for mut peer in prepared.peers() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(exchange_error(&SubRequestError::DeadlineExceeded));
            }
            peer.connection = Arc::clone(&self.connection);
            peer.trust_anchors = self.client.upstream_ca();
            match Box::pin(
                self.client
                    .send_streaming(&peer, prepared.request(), remaining, limits.clone(), None),
            )
            .await
            {
                Ok(response) => return Ok(response),
                Err(SubRequestError::Connect(_) | SubRequestError::CircuitOpen { .. }) => {},
                Err(error) => return Err(exchange_error(&error)),
            }
        }
        Err(http_error(HttpErrorKind::Connect, "S3 connection failed"))
    }

    /// Turn the pull-based Praxis response into an HTTP body, with no read-ahead.
    fn response(
        &self,
        mut response: StreamingSubResponse,
        deadline: Instant,
        stream_download: bool,
    ) -> Result<HttpResponse, HttpError> {
        if self.timeout.is_some() {
            response.body.cap_stream_deadline(deadline);
        }
        let status = StatusCode::from_u16(response.status)
            .map_err(|_error| http_error(HttpErrorKind::Decode, "invalid S3 response status"))?;
        // The SDK collects GET errors and credential responses into memory.
        let max_bytes = (!(stream_download && status.is_success())).then(|| self.client.max_response_bytes());
        let body = stream::try_unfold(Box::new(response.body), move |mut body| async move {
            let chunk = body.next_chunk().await.map_err(|error| exchange_error(&error))?;
            if max_bytes.is_some_and(|limit| body.received_bytes() > limit) {
                Box::pin(body.cancel()).await;
                return Err(http_error(HttpErrorKind::Unknown, "S3 response exceeds byte limit"));
            }
            Ok(chunk.map(|bytes| (Frame::data(bytes), body)))
        });
        // The SDK requires Sync. Polling the stream still takes exclusive access.
        let mut response_head = HttpResponse::new(HttpResponseBody::new(StreamBody::new(SyncStream::new(body))));
        *response_head.status_mut() = status;
        *response_head.headers_mut() = response.headers;
        if self.connection.http_version == UpstreamHttpVersion::H2 {
            *response_head.version_mut() = Version::HTTP_2;
        }
        Ok(response_head)
    }
}

/// Normalize the target just as the SDK's signer does for the Host header.
fn target_url(uri: &Uri, allow_http: bool) -> Result<url::Url, HttpError> {
    match uri.scheme_str() {
        Some("https") => {},
        Some("http") if allow_http => {},
        Some("http") => return Err(http_error(HttpErrorKind::Unknown, "S3 endpoint requires HTTPS")),
        _ => return Err(http_error(HttpErrorKind::Unknown, "invalid S3 endpoint scheme")),
    }
    if uri
        .authority()
        .is_some_and(|authority| authority.as_str().contains('@'))
    {
        return Err(http_error(HttpErrorKind::Unknown, "S3 endpoint contains userinfo"));
    }
    url::Url::parse(&uri.to_string()).map_err(|_error| http_error(HttpErrorKind::Unknown, "invalid S3 endpoint"))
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

/// Keep endpoint details out of SDK retry diagnostics.
fn target_error(error: &UrlTargetError) -> HttpError {
    match error {
        UrlTargetError::Resolve(_) => http_error(HttpErrorKind::Connect, "S3 address resolution failed"),
        UrlTargetError::DeadlineExceeded => exchange_error(&SubRequestError::DeadlineExceeded),
        _ => http_error(HttpErrorKind::Unknown, "S3 endpoint rejected"),
    }
}

/// Mark possible post-send failures as retryable only for idempotent requests.
fn exchange_error(error: &SubRequestError) -> HttpError {
    match error {
        SubRequestError::AdmissionTimeout { .. }
        | SubRequestError::DeadlineExceeded
        | SubRequestError::StreamIdleTimeout { .. } => http_error(HttpErrorKind::Timeout, "S3 request timed out"),
        SubRequestError::Io(_) => http_error(HttpErrorKind::Interrupted, "S3 exchange interrupted"),
        _ => http_error(HttpErrorKind::Unknown, "S3 exchange failed"),
    }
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

    #[tokio::test]
    async fn loopback_requires_a_private_address_opt_in() {
        let client = SubRequestHttpConnector::new(crate::subrequest::isolated_client(1))
            .connect(&ClientOptions::new().with_allow_http(true))
            .unwrap();
        let request = http::Request::get("http://127.0.0.1:9000/bucket/key")
            .body(HttpRequestBody::empty())
            .unwrap();
        let error = client.execute(request).await.unwrap_err();
        assert_eq!(error.kind(), HttpErrorKind::Unknown);
        assert_eq!(error.to_string(), "HTTP error: S3 endpoint rejected");
    }
}
