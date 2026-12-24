// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Shared mock llm-d `ext_proc` routing processor for integration tests.

use std::{
    collections::HashMap,
    net::SocketAddr,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU32, Ordering},
    },
};

use async_trait::async_trait;
use praxis_ai_llmd_ext_proc::proto::envoy::service::{
    common::v3::{HeaderValue, HeaderValueOption, HttpStatus, Metadata, header_value_option::HeaderAppendAction},
    ext_proc::v3::{
        BodyMutation, BodyResponse, CommonResponse, HeaderMutation, HeadersResponse, HttpHeaders, ImmediateResponse,
        ProcessingRequest, ProcessingResponse, StreamedBodyResponse, body_mutation,
        external_processor_server::{ExternalProcessor, ExternalProcessorServer},
        processing_request, processing_response,
    },
};
use tokio::sync::oneshot;
use tonic::transport::Server;

use super::wait_for_tcp;

/// Observations shared between the gRPC mock and its test owner.
#[derive(Default)]
struct ProcessorCapture {
    /// Number of streams accepted, including streams without headers.
    stream_count: AtomicU32,
    /// First headers message received on each stream that supplied one.
    request_headers: Mutex<Vec<HttpHeaders>>,
    /// Bytes received through request-body EOS, in wire order.
    request_bodies: Mutex<Vec<Vec<u8>>>,
}

const DESTINATION: &str = "x-gateway-destination-endpoint";
const LB_NAMESPACE: &str = "envoy.lb";
const SERVED: &str = "x-gateway-destination-endpoint-served";
struct MockRoutingProcessor {
    /// Reply to send after receiving the complete request, or stay pending.
    routing_response: Option<ProcessingResponse>,
    /// Reply that completes request-body processing.
    body_response: ProcessingResponse,
    /// Request observations reported to the test.
    capture: Arc<ProcessorCapture>,
}

#[async_trait]
impl ExternalProcessor for MockRoutingProcessor {
    type ProcessStream = Pin<Box<dyn futures::Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

    #[expect(clippy::too_many_lines, reason = "capture opening headers and body before replying")]
    async fn process(
        &self,
        request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
    ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
        self.capture.stream_count.fetch_add(1, Ordering::Relaxed);
        let routing_response = self.routing_response.clone();
        let body_response = self.body_response.clone();
        let capture = Arc::clone(&self.capture);
        let mut stream = request.into_inner();
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        tokio::spawn(async move {
            let first_request = stream
                .message()
                .await
                .ok()
                .flatten()
                .and_then(|message| message.request);
            let Some(processing_request::Request::RequestHeaders(headers)) = first_request else {
                panic!("first ext_proc message should be RequestHeaders");
            };
            capture
                .request_headers
                .lock()
                .expect("request headers lock poisoned")
                .push(headers);

            let Some(body) = read_request_body(&mut stream).await else {
                return;
            };
            capture
                .request_bodies
                .lock()
                .expect("request bodies lock poisoned")
                .push(body);
            let Some(routing_response) = routing_response else {
                tx.closed().await;
                return;
            };
            if tx.send(Ok(routing_response)).await.is_err() || tx.send(Ok(body_response)).await.is_err() {
                return;
            }

            let Some(response_headers) = stream.message().await.ok().flatten() else {
                return;
            };
            if !matches!(
                response_headers.request,
                Some(processing_request::Request::ResponseHeaders(_))
            ) {
                return;
            }
            if tx.send(Ok(response_headers_continue())).await.is_err() {
                return;
            }
            while let Ok(Some(message)) = stream.message().await {
                let Some(processing_request::Request::ResponseBody(body)) = message.request else {
                    return;
                };
                let response = if body.end_of_stream {
                    response_body_complete()
                } else {
                    response_body_continue()
                };
                if tx.send(Ok(response)).await.is_err() || body.end_of_stream {
                    return;
                }
            }
        });
        Ok(tonic::Response::new(Box::pin(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        )))
    }
}

/// Capture a complete body without silently accepting a stream that omits EOS.
async fn read_request_body(stream: &mut tonic::Streaming<ProcessingRequest>) -> Option<Vec<u8>> {
    let mut captured = Vec::new();
    while let Ok(Some(message)) = stream.message().await {
        if let Some(processing_request::Request::RequestBody(body)) = message.request {
            captured.extend_from_slice(&body.body);
            if body.end_of_stream {
                return Some(captured);
            }
        }
    }
    None
}

/// Running mock processor, invocation counter, and captured request headers.
pub struct MockProcessorGuard {
    /// Loopback address of the gRPC listener.
    addr: SocketAddr,
    /// Request observations from the server.
    capture: Arc<ProcessorCapture>,
    /// Dropping the sender shuts down the listener.
    _shutdown: oneshot::Sender<()>,
}

impl MockProcessorGuard {
    /// Bound processor address.
    #[must_use]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Bound processor port.
    #[must_use]
    pub fn port(&self) -> u16 {
        self.addr.port()
    }

    /// Number of processing streams accepted by the mock.
    #[must_use]
    pub fn stream_count(&self) -> u32 {
        self.capture.stream_count.load(Ordering::Relaxed)
    }

    /// Take the first `RequestHeaders` message received on each stream.
    ///
    /// # Panics
    /// Panics if the capture lock is poisoned.
    pub fn take_request_headers(&self) -> Vec<HttpHeaders> {
        std::mem::take(
            &mut *self
                .capture
                .request_headers
                .lock()
                .expect("request headers lock poisoned"),
        )
    }

    /// Take the complete bodies received by the processor.
    ///
    /// # Panics
    /// Panics if the capture lock is poisoned.
    pub fn take_request_bodies(&self) -> Vec<Vec<u8>> {
        std::mem::take(
            &mut *self
                .capture
                .request_bodies
                .lock()
                .expect("request bodies lock poisoned"),
        )
    }
}

/// Start a mock processor that selects `destination` for every request.
///
/// # Panics
/// Panics if the mock cannot start its listener or runtime.
#[must_use]
pub fn start_mock_routing_processor(destination: &str) -> MockProcessorGuard {
    start_mock_processor(
        Some(build_routing_response(Some(destination), None)),
        build_body_response(None),
    )
}

/// Start a routing mock whose reply also appends one request header.
///
/// # Panics
/// Panics if the mock cannot start its listener or runtime.
#[must_use]
pub fn start_mock_routing_processor_with_reply_header(destination: &str, header: (&str, &str)) -> MockProcessorGuard {
    start_mock_processor(
        Some(build_routing_response(
            Some(destination),
            Some(reply_header(
                header.0,
                header.1,
                HeaderAppendAction::AppendIfExistsOrAdd,
            )),
        )),
        build_body_response(None),
    )
}

/// Start a routing mock whose reply replaces one request header.
///
/// This models an EPP publishing one authoritative routing input, rather than
/// adding another client-controlled value for the same header.
///
/// # Panics
/// Panics if the mock cannot start its listener or runtime.
#[must_use]
pub fn start_mock_routing_processor_with_overwrite_reply_header(
    destination: &str,
    header: (&str, &str),
) -> MockProcessorGuard {
    start_mock_processor(
        Some(build_routing_response(
            Some(destination),
            Some(reply_header(
                header.0,
                header.1,
                HeaderAppendAction::OverwriteIfExistsOrAdd,
            )),
        )),
        build_body_response(None),
    )
}

/// Start a routing mock that also returns replacement request bytes.
///
/// # Panics
/// Panics if the mock cannot start its listener or runtime.
#[must_use]
pub fn start_mock_routing_processor_with_body_replacement(destination: &str, body: &[u8]) -> MockProcessorGuard {
    start_mock_processor(
        Some(build_routing_response(Some(destination), None)),
        build_body_response(Some(body)),
    )
}

/// Start a processor that completes the exchange without choosing a worker.
///
/// # Panics
/// Panics if the mock cannot start its listener or runtime.
#[must_use]
pub fn start_mock_processor_without_destination() -> MockProcessorGuard {
    start_mock_processor(Some(build_routing_response(None, None)), build_body_response(None))
}

/// Receive the complete request and hold the stream open without a routing reply.
#[must_use]
pub fn start_stalled_mock_routing_processor() -> MockProcessorGuard {
    start_mock_processor(None, build_body_response(None))
}

/// Bind the listener before starting its runtime thread.
#[expect(
    clippy::too_many_lines,
    reason = "bind the listener before starting its runtime thread"
)]
fn start_mock_processor(
    routing_response: Option<ProcessingResponse>,
    body_response: ProcessingResponse,
) -> MockProcessorGuard {
    let capture = Arc::new(ProcessorCapture::default());
    let processor = MockRoutingProcessor {
        routing_response,
        body_response,
        capture: Arc::clone(&capture),
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("mock processor runtime should build");
    let listener = runtime
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .expect("mock processor should bind");
    let addr = listener.local_addr().expect("mock processor should have an address");
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    std::thread::spawn(move || {
        runtime.block_on(async {
            Server::builder()
                .add_service(ExternalProcessorServer::new(processor))
                .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                    drop(shutdown_rx.await);
                })
                .await
                .expect("mock processor should serve");
        });
    });
    wait_for_tcp(&addr.to_string());
    MockProcessorGuard {
        addr,
        capture,
        _shutdown: shutdown_tx,
    }
}

/// Build an EPP reply with the configured request-header mutations.
fn build_routing_response(destination: Option<&str>, response_header: Option<HeaderValueOption>) -> ProcessingResponse {
    let metadata = destination.map(endpoint_metadata);
    let destination = destination.map(|value| {
        reply_header(
            "x-gateway-destination-endpoint",
            value,
            HeaderAppendAction::OverwriteIfExistsOrAdd,
        )
    });
    ProcessingResponse {
        response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
            response: Some(CommonResponse {
                header_mutation: Some(HeaderMutation {
                    set_headers: destination.into_iter().chain(response_header).collect(),
                    ..Default::default()
                }),
                ..Default::default()
            }),
        })),
        dynamic_metadata: metadata,
        ..Default::default()
    }
}

/// Encode one header edit with its append action.
fn reply_header(key: &str, value: &str, action: HeaderAppendAction) -> HeaderValueOption {
    HeaderValueOption {
        header: Some(HeaderValue {
            key: key.to_owned(),
            raw_value: value.as_bytes().to_vec(),
            ..Default::default()
        }),
        append_action: action.into(),
        ..Default::default()
    }
}

/// Complete request-body processing, optionally replacing the body.
fn build_body_response(replacement: Option<&[u8]>) -> ProcessingResponse {
    let response = replacement.map(|body| CommonResponse {
        body_mutation: Some(BodyMutation {
            mutation: Some(body_mutation::Mutation::StreamedResponse(StreamedBodyResponse {
                body: body.to_vec(),
                end_of_stream: true,
            })),
        }),
        ..Default::default()
    });
    ProcessingResponse {
        response: Some(processing_response::Response::RequestBody(BodyResponse { response })),
        ..Default::default()
    }
}

/// Running EPP fixture and the observations made by it.
pub struct EndpointPickerProcessorGuard {
    addr: SocketAddr,
    state: State,
    _shutdown: oneshot::Sender<()>,
}

impl EndpointPickerProcessorGuard {
    /// Bound processor address.
    #[must_use]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Bound processor port.
    #[must_use]
    pub fn port(&self) -> u16 {
        self.addr.port()
    }

    /// Number of EPP streams.
    #[must_use]
    pub fn stream_count(&self) -> u32 {
        self.state.streams.load(Ordering::SeqCst)
    }

    /// Completed request bodies received before endpoint selection.
    ///
    /// # Panics
    /// Panics if another fixture thread poisoned the request-observation lock.
    #[must_use]
    pub fn request_bodies(&self) -> Vec<Vec<u8>> {
        self.state.requests.lock().expect("request lock").clone()
    }

    /// Upstream endpoint reported by Praxis.
    #[must_use]
    pub fn served_endpoint(&self) -> Option<String> {
        self.state.served.lock().expect("served lock").clone()
    }

    /// Response-body events, in order.
    #[must_use]
    pub fn response_body_messages(&self) -> Vec<(Vec<u8>, bool)> {
        self.state.bodies.lock().expect("body lock").clone()
    }

    /// Normal completions recorded the way llm-d records them for a chat
    /// request: once per terminal response-body event.
    #[must_use]
    pub fn completions(&self) -> u32 {
        self.state.completions.load(Ordering::SeqCst)
    }

    /// First protocol mismatch observed by the fixture.
    #[must_use]
    pub fn protocol_error(&self) -> Option<String> {
        self.state.error.lock().expect("error lock").clone()
    }
}

#[derive(Clone)]
struct State {
    streams: Arc<AtomicU32>,
    /// Complete request payloads observed before the fixture returns a destination.
    requests: Arc<Mutex<Vec<Vec<u8>>>>,
    served: Arc<Mutex<Option<String>>>,
    bodies: Arc<Mutex<Vec<(Vec<u8>, bool)>>>,
    completions: Arc<AtomicU32>,
    error: Arc<Mutex<Option<String>>>,
}

impl State {
    fn new() -> Self {
        Self {
            streams: Arc::new(AtomicU32::new(0)),
            requests: Arc::new(Mutex::new(Vec::new())),
            served: Arc::new(Mutex::new(None)),
            bodies: Arc::new(Mutex::new(Vec::new())),
            completions: Arc::new(AtomicU32::new(0)),
            error: Arc::new(Mutex::new(None)),
        }
    }

    fn fail(&self, message: impl Into<String>) {
        let mut error = self.error.lock().expect("error lock");
        if error.is_none() {
            *error = Some(message.into());
        }
    }
}

#[derive(Clone, Copy)]
enum BodyBehavior {
    Continue,
    ReplyAfterEos,
    Reject(i32),
}

struct EndpointPickerProcessor {
    destination: String,
    metadata: String,
    request_body_response: ProcessingResponse,
    state: State,
    behavior: BodyBehavior,
    /// A response-header edit sent after llm-d's echo.
    response_header: Option<HeaderValueOption>,
}

#[async_trait]
impl ExternalProcessor for EndpointPickerProcessor {
    type ProcessStream = Pin<Box<dyn futures::Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

    async fn process(
        &self,
        request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
    ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
        self.state.streams.fetch_add(1, Ordering::SeqCst);
        let (destination, metadata, request_body_response, state, behavior, response_header) = (
            self.destination.clone(),
            self.metadata.clone(),
            self.request_body_response.clone(),
            self.state.clone(),
            self.behavior,
            self.response_header.clone(),
        );
        let mut stream = request.into_inner();
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        tokio::spawn(async move {
            if !read_request(&mut stream, &state).await {
                return;
            }
            if tx
                .send(Ok(selection_response(&destination, Some(&metadata))))
                .await
                .is_err()
                || tx.send(Ok(request_body_response)).await.is_err()
            {
                return;
            }
            let Some(headers) = next(&mut stream, &state, "response headers").await else {
                return;
            };
            let Some(processing_request::Request::ResponseHeaders(response_headers)) = &headers.request else {
                state.fail("expected ResponseHeaders after request processing");
                return;
            };
            let Some(served) = served_endpoint(&headers.metadata_context) else {
                state.fail("ResponseHeaders did not report the served endpoint in envoy.lb metadata");
                return;
            };
            *state.served.lock().expect("served lock") = Some(served);
            // llm-d completes a chat request on a terminal body event. End of
            // stream on the headers leaves it to the abnormal cleanup path.
            if tx
                .send(Ok(response_headers_reply(response_headers, response_header)))
                .await
                .is_err()
                || response_headers.end_of_stream
            {
                return;
            }
            loop {
                let Some(message) = next(&mut stream, &state, "response body").await else {
                    return;
                };
                let Some(processing_request::Request::ResponseBody(body)) = message.request else {
                    state.fail("expected ResponseBody after ResponseHeaders");
                    return;
                };
                let eos = body.end_of_stream;
                let empty = body.body.is_empty();
                if eos {
                    state.completions.fetch_add(1, Ordering::SeqCst);
                }
                if !matches!(behavior, BodyBehavior::Reject(_)) || !empty || eos {
                    state.bodies.lock().expect("body lock").push((body.body.to_vec(), eos));
                }
                match behavior {
                    BodyBehavior::Continue => {
                        let response = if eos {
                            response_body_complete()
                        } else {
                            response_body_continue()
                        };
                        if tx.send(Ok(response)).await.is_err() {
                            return;
                        }
                    },
                    BodyBehavior::ReplyAfterEos if eos => {
                        if tx.send(Ok(response_body_complete())).await.is_err() {
                            return;
                        }
                    },
                    BodyBehavior::ReplyAfterEos => {},
                    BodyBehavior::Reject(status) => {
                        if empty && !eos {
                            if tx.send(Ok(response_body_continue())).await.is_err() {
                                return;
                            }
                            continue;
                        }
                        drop(tx.send(Ok(immediate(status))).await);
                        return;
                    },
                }
                if eos {
                    return;
                }
            }
        });
        Ok(tonic::Response::new(Box::pin(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        )))
    }
}

/// Start EPP with matching destination header and metadata.
#[must_use]
pub fn start_mock_endpoint_picker_processor(destination: &str) -> EndpointPickerProcessorGuard {
    start_epp(destination, destination, BodyBehavior::Continue)
}

/// Serve the picker protocol over HTTP/2 with optional required client authentication.
///
/// # Panics
///
/// Panics if the test listener or its certificate files cannot be loaded.
#[must_use]
pub fn start_tls_endpoint_picker(
    destination: &str,
    certs: &super::TestCertificates,
    require_client: bool,
) -> EndpointPickerProcessorGuard {
    let mut tls =
        praxis_tls::ListenerTls::new_validated(certs.cert_path.to_str().unwrap(), certs.key_path.to_str().unwrap())
            .unwrap();
    if require_client {
        tls.client_cert_mode = praxis_tls::ClientCertMode::Require;
        tls.client_ca = Some(praxis_tls::CaConfig {
            ca_path: certs.ca_cert_path.to_str().unwrap().to_owned(),
            crl_paths: Vec::new(),
        });
    }
    let acceptor = praxis_tls::setup::build_server_config(&tls, true).expect("picker HTTP/2 TLS");
    start_epp_with(
        destination,
        destination,
        BodyBehavior::Continue,
        body_continue(),
        None,
        Some(acceptor.into()),
    )
}

/// Start EPP with independently controlled header and metadata destinations.
#[must_use]
pub fn start_mock_endpoint_picker_processor_with_metadata(
    destination: &str,
    metadata: &str,
) -> EndpointPickerProcessorGuard {
    start_epp(destination, metadata, BodyBehavior::Continue)
}
/// Start EPP that rejects the first response-body event after headers commit.
#[must_use]
pub fn start_mock_endpoint_picker_processor_rejecting_response_body(
    destination: &str,
    status: i32,
) -> EndpointPickerProcessorGuard {
    start_epp(destination, destination, BodyBehavior::Reject(status))
}

/// Start EPP that completes response-body processing only after EOS.
#[must_use]
pub fn start_mock_endpoint_picker_processor_replying_after_response_eos(
    destination: &str,
) -> EndpointPickerProcessorGuard {
    start_epp(destination, destination, BodyBehavior::ReplyAfterEos)
}

/// Start EPP that makes a valid header selection, then tries to replace it from
/// a request-body reply.
#[must_use]
pub fn start_mock_endpoint_picker_processor_rewriting_request_destination(
    destination: &str,
    rewritten_destination: &str,
) -> EndpointPickerProcessorGuard {
    start_epp_with_request_body_response(
        destination,
        destination,
        BodyBehavior::Continue,
        request_body_destination_rewrite(rewritten_destination),
    )
}

/// How an explicit EPP response-header edit states its action on the wire.
#[derive(Clone, Copy, Debug)]
pub enum ExplicitOverwrite {
    /// `append_action: OVERWRITE_IF_EXISTS_OR_ADD`.
    AppendAction,
    /// The deprecated `append: false`.
    DeprecatedAppendFalse,
}

/// Start EPP that follows llm-d's response-header echo with an explicit
/// overwrite of `key`.
#[must_use]
pub fn start_mock_endpoint_picker_processor_overwriting_response_header(
    destination: &str,
    key: &str,
    value: &str,
    action: ExplicitOverwrite,
) -> EndpointPickerProcessorGuard {
    let mut header = reply_header(key, value, HeaderAppendAction::OverwriteIfExistsOrAdd);
    if matches!(action, ExplicitOverwrite::DeprecatedAppendFalse) {
        header.append_action = 0;
        header.append = Some(false);
    }
    start_epp_with(
        destination,
        destination,
        BodyBehavior::Continue,
        body_continue(),
        Some(header),
        None,
    )
}

fn start_epp(destination: &str, metadata: &str, behavior: BodyBehavior) -> EndpointPickerProcessorGuard {
    start_epp_with_request_body_response(destination, metadata, behavior, body_continue())
}

fn start_epp_with_request_body_response(
    destination: &str,
    metadata: &str,
    behavior: BodyBehavior,
    request_body_response: ProcessingResponse,
) -> EndpointPickerProcessorGuard {
    start_epp_with(destination, metadata, behavior, request_body_response, None, None)
}

/// Start an EPP fixture with an optional response header and listener TLS policy.
#[expect(
    clippy::too_many_arguments,
    reason = "the test fixture takes explicit protocol responses and TLS settings"
)]
fn start_epp_with(
    destination: &str,
    metadata: &str,
    behavior: BodyBehavior,
    request_body_response: ProcessingResponse,
    response_header: Option<HeaderValueOption>,
    tls: Option<tokio_rustls::TlsAcceptor>,
) -> EndpointPickerProcessorGuard {
    let state = State::new();
    let processor = EndpointPickerProcessor {
        destination: destination.to_owned(),
        metadata: metadata.to_owned(),
        request_body_response,
        state: state.clone(),
        behavior,
        response_header,
    };
    let (addr, shutdown) = serve(processor, tls);
    EndpointPickerProcessorGuard {
        addr,
        state,
        _shutdown: shutdown,
    }
}

/// Bind the picker and run the gRPC listener on a background thread.
fn serve<P: ExternalProcessor + Send + 'static>(
    processor: P,
    tls: Option<tokio_rustls::TlsAcceptor>,
) -> (SocketAddr, oneshot::Sender<()>)
where
    P::ProcessStream: Send,
{
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("mock runtime");
    let listener = runtime
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .expect("mock bind");
    let addr = listener.local_addr().expect("mock address");
    let (shutdown, shutdown_rx) = oneshot::channel();
    std::thread::spawn(move || {
        runtime.block_on(Box::pin(serve_picker(processor, listener, shutdown_rx, tls)));
    });
    wait_for_tcp(&addr.to_string());
    (addr, shutdown)
}

/// Deliver authenticated connections to Tonic only after the TLS handshake.
async fn serve_picker<P: ExternalProcessor>(
    processor: P,
    listener: tokio::net::TcpListener,
    shutdown: oneshot::Receiver<()>,
    tls: Option<tokio_rustls::TlsAcceptor>,
) {
    let router = Server::builder().add_service(ExternalProcessorServer::new(processor));
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
    let shutdown = async { drop(shutdown.await) };
    let result = if let Some(acceptor) = tls {
        use futures::StreamExt as _;
        let authenticated = incoming.filter_map(move |connection| {
            let acceptor = acceptor.clone();
            Box::pin(async move {
                match connection {
                    Ok(socket) => acceptor.accept(socket).await.ok().map(Ok::<_, std::io::Error>),
                    Err(error) => Some(Err(error)),
                }
            })
        });
        Box::pin(router.serve_with_incoming_shutdown(authenticated, shutdown)).await
    } else {
        Box::pin(router.serve_with_incoming_shutdown(incoming, shutdown)).await
    };
    result.expect("mock serve");
}

/// Validate the request message order and retain its complete payload.
#[expect(
    clippy::too_many_lines,
    reason = "keeps request protocol validation and capture in one loop"
)]
async fn read_request(stream: &mut tonic::Streaming<ProcessingRequest>, state: &State) -> bool {
    let Some(headers) = next(stream, state, "request headers").await else {
        return false;
    };
    if !matches!(headers.request, Some(processing_request::Request::RequestHeaders(_))) {
        state.fail("first ext_proc message was not RequestHeaders");
        return false;
    }
    let mut request_body = Vec::new();
    loop {
        let Some(message) = next(stream, state, "request body").await else {
            return false;
        };
        match message.request {
            Some(processing_request::Request::RequestBody(body)) => {
                request_body.extend_from_slice(&body.body);
                if body.end_of_stream {
                    state.requests.lock().expect("request lock").push(request_body);
                    return true;
                }
            },
            Some(other) => {
                state.fail(format!("expected RequestBody, received {other:?}"));
                return false;
            },
            None => {
                state.fail("request body message had no payload");
                return false;
            },
        }
    }
}

async fn next(
    stream: &mut tonic::Streaming<ProcessingRequest>,
    state: &State,
    phase: &str,
) -> Option<ProcessingRequest> {
    match stream.message().await {
        Ok(Some(message)) => Some(message),
        Ok(None) => {
            state.fail(format!("ext_proc stream closed while waiting for {phase}"));
            None
        },
        Err(error) => {
            state.fail(format!("ext_proc stream failed while waiting for {phase}: {error}"));
            None
        },
    }
}

fn selection_response(destination: &str, metadata_destination: Option<&str>) -> ProcessingResponse {
    let metadata = metadata_destination.map(endpoint_metadata);
    ProcessingResponse {
        response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
            response: Some(CommonResponse {
                header_mutation: Some(HeaderMutation {
                    set_headers: vec![header_mutation(DESTINATION, destination)],
                    ..Default::default()
                }),
                ..Default::default()
            }),
        })),
        dynamic_metadata: metadata,
        ..Default::default()
    }
}

fn body_continue() -> ProcessingResponse {
    ProcessingResponse {
        response: Some(processing_response::Response::RequestBody(BodyResponse {
            response: None,
        })),
        ..Default::default()
    }
}

/// Build a request-body reply that attempts to replace the selected endpoint.
fn request_body_destination_rewrite(destination: &str) -> ProcessingResponse {
    ProcessingResponse {
        response: Some(processing_response::Response::RequestBody(BodyResponse {
            response: Some(CommonResponse {
                header_mutation: Some(HeaderMutation {
                    set_headers: vec![reply_header(
                        DESTINATION,
                        destination,
                        HeaderAppendAction::OverwriteIfExistsOrAdd,
                    )],
                    ..Default::default()
                }),
                ..Default::default()
            }),
        })),
        ..Default::default()
    }
}
fn response_headers_continue() -> ProcessingResponse {
    ProcessingResponse {
        response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
            response: None,
        })),
        ..Default::default()
    }
}

/// Mirror llm-d-router, which adds a debug header and echoes the worker's
/// headers with the default append action. It collects them in a map keyed by
/// name, so a repeated field comes back once, with its last value.
fn response_headers_reply(received: &HttpHeaders, extra: Option<HeaderValueOption>) -> ProcessingResponse {
    let mut last_values: Vec<&HeaderValue> = Vec::new();
    for header in received.headers.iter().flat_map(|map| &map.headers) {
        if header.key.starts_with(':') {
            continue;
        }
        match last_values.iter_mut().find(|seen| seen.key == header.key) {
            Some(seen) => *seen = header,
            None => last_values.push(header),
        }
    }
    let echoed = last_values.into_iter().map(|header| HeaderValueOption {
        header: Some(header.clone()),
        ..Default::default()
    });
    ProcessingResponse {
        response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
            response: Some(CommonResponse {
                header_mutation: Some(HeaderMutation {
                    set_headers: std::iter::once(header_mutation("x-went-into-resp-headers", "true"))
                        .chain(echoed)
                        .chain(extra)
                        .collect(),
                    ..Default::default()
                }),
                ..Default::default()
            }),
        })),
        ..Default::default()
    }
}
fn response_body_continue() -> ProcessingResponse {
    ProcessingResponse {
        response: Some(processing_response::Response::ResponseBody(BodyResponse {
            response: None,
        })),
        ..Default::default()
    }
}

/// Return the full-duplex terminal marker after EPP receives response EOS.
fn response_body_complete() -> ProcessingResponse {
    ProcessingResponse {
        response: Some(processing_response::Response::ResponseBody(BodyResponse {
            response: Some(CommonResponse {
                body_mutation: Some(BodyMutation {
                    mutation: Some(body_mutation::Mutation::StreamedResponse(StreamedBodyResponse {
                        body: Vec::new(),
                        end_of_stream: true,
                    })),
                }),
                ..Default::default()
            }),
        })),
        ..Default::default()
    }
}
fn immediate(status: i32) -> ProcessingResponse {
    ProcessingResponse {
        response: Some(processing_response::Response::ImmediateResponse(ImmediateResponse {
            status: Some(HttpStatus { code: status }),
            body: "late response-body rejection".to_owned(),
            ..Default::default()
        })),
        ..Default::default()
    }
}
/// Mirror llm-d-router, which sets only the key and raw value and so sends
/// the default append action.
fn header_mutation(name: &str, value: &str) -> HeaderValueOption {
    HeaderValueOption {
        header: Some(HeaderValue {
            key: name.to_owned(),
            raw_value: value.as_bytes().to_vec(),
            ..Default::default()
        }),
        ..Default::default()
    }
}
fn endpoint_metadata(destination: &str) -> prost_wkt_types::Struct {
    let endpoint = HashMap::from([(
        DESTINATION.to_owned(),
        prost_wkt_types::Value {
            kind: Some(prost_wkt_types::value::Kind::StringValue(destination.to_owned())),
        },
    )]);
    prost_wkt_types::Struct {
        fields: HashMap::from([(
            LB_NAMESPACE.to_owned(),
            prost_wkt_types::Value {
                kind: Some(prost_wkt_types::value::Kind::StructValue(prost_wkt_types::Struct {
                    fields: endpoint,
                })),
            },
        )]),
    }
}
fn served_endpoint(metadata: &Option<Metadata>) -> Option<String> {
    metadata
        .as_ref()?
        .filter_metadata
        .get(LB_NAMESPACE)?
        .fields
        .get(SERVED)
        .and_then(|value| match &value.kind {
            Some(prost_wkt_types::value::Kind::StringValue(endpoint)) => Some(endpoint.clone()),
            Some(_) | None => None,
        })
}
