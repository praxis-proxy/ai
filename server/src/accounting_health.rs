// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Drive accounting recovery on the serving runtime, independently of traffic.
//! No new listener is opened unless the operator explicitly requests one.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use http::{Response, StatusCode};
use pingora_core::{
    apps::http_app::ServeHttp,
    protocols::http::ServerSession,
    server::ShutdownWatch,
    services::{
        background::{BackgroundService, background_service},
        listening::Service,
    },
};
use praxis_core::PingoraServerRuntime;

/// Start unready and become ready only after probing all active policies.
#[derive(Clone, Default)]
struct Monitor(Arc<AtomicBool>);

#[async_trait]
impl BackgroundService for Monitor {
    async fn start(&self, mut shutdown: ShutdownWatch) {
        loop {
            tokio::select! {
                _ = shutdown.changed() => break,
                ready = praxis_ai_filters::refresh_accounting() => {
                    self.0.store(ready, Ordering::Release);
                },
            }
            tokio::select! {
                _ = shutdown.changed() => break,
                () = tokio::time::sleep(Duration::from_secs(30)) => {},
            }
        }
    }
}

#[async_trait]
impl ServeHttp for Monitor {
    async fn response(&self, http_session: &mut ServerSession) -> Response<Vec<u8>> {
        let mut result = Response::new(Vec::new());
        *result.status_mut() = match http_session.req_header().uri.path() {
            "/ready" if self.0.load(Ordering::Acquire) => StatusCode::OK,
            "/ready" => StatusCode::SERVICE_UNAVAILABLE,
            _ => StatusCode::NOT_FOUND,
        };
        result
    }
}

/// Keep the readiness result independent of the main process liveness check.
pub(super) fn register(server: &mut PingoraServerRuntime) {
    let monitor = Monitor::default();
    if let Ok(address) = std::env::var("PRAXIS_USAGE_READINESS_ADDR") {
        let mut service = Service::new("usage-readiness".to_owned(), monitor.clone());
        service.add_tcp(&address);
        server.server_mut().add_service(service);
    }
    server
        .server_mut()
        .add_service(background_service("usage-recovery", monitor));
}
