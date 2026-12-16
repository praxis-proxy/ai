// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024 Praxis Contributors

//! Networking test utilities: port allocation, readiness
//! checks, mock backends, HTTP clients, and TLS utilities.

pub mod backend;
#[cfg(feature = "llmd-ext-proc")]
pub mod ext_proc_mock;
pub mod http_client;
pub mod port;
pub mod postgres;
pub mod simulator;
pub mod tls;
pub mod wait;

pub use backend::{
    Backend, BackendGuard, CapturedHttpRequest, CapturedRequest, CapturedWsMessage, CapturingBackendGuard,
    HttpBackendEvent, HttpBackendGuard, HttpServerAction, RoutedBackend, StatefulBackend, StatefulBackendGuard,
    StatefulCapturingBackend, StatefulCapturingGuard, WsBackendEvent, WsBackendGuard, WsServerAction, start_backend,
    start_backend_v6, start_backend_with_shutdown, start_body_aware_backend, start_capturing_backend,
    start_echo_backend, start_header_echo_backend, start_keepalive_backend, start_scripted_http_backend,
    start_scripted_http_backend_turns, start_scripted_websocket_backend, start_scripted_websocket_backend_turns,
    start_slow_backend, start_stateful_backend, start_uri_echo_backend,
};
#[cfg(feature = "llmd-ext-proc")]
pub use ext_proc_mock::{
    EndpointPickerProcessorGuard, MockProcessorGuard, start_mock_endpoint_picker_processor,
    start_mock_endpoint_picker_processor_rejecting_response_body,
    start_mock_endpoint_picker_processor_replying_after_response_eos,
    start_mock_endpoint_picker_processor_rewriting_request_destination,
    start_mock_endpoint_picker_processor_with_metadata, start_mock_routing_processor,
    start_mock_routing_processor_with_overwrite_reply_header,
};
pub use http_client::{
    HttpReadOutcome, basic_auth_header, http_get, http_get_retry, http_get_v6, http_post, http_post_retry, http_send,
    http_send_with_outcome, json_post, json_post_with_header, parse_body, parse_header, parse_header_all, parse_status,
};
pub use port::{PortGuard, bind_unique_port, free_port, free_port_guard, free_port_v6, ipv6_available};
pub use postgres::{
    PostgresCertAuthGuard, PostgresGuard, start_postgres, start_postgres_cert_auth, start_postgres_scram_auth_tls,
};
pub use simulator::{SimulatorGuard, start_simulator, start_simulator_with_model};
pub use tls::{
    ClientCert, TestCertificates, ensure_crypto_provider, https_get, https_send, start_mtls_backend,
    start_tcp_echo_backend, start_tcp_tagged_backend, start_tls_backend, start_tls_backend_from_pem,
    tls_connection_rejected, tls_send_recv, wait_for_https, wait_for_tls,
};
pub use wait::{wait_for_http, wait_for_http2, wait_for_tcp};
