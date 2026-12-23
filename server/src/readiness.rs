// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Store-provisioning readiness endpoint.
//!
//! A standalone HTTP service on its own port so an orchestrator readiness probe
//! gates traffic on store provisioning. It reads the same readiness watch the
//! provisioning service owns and composes it with cluster and gateway lifecycle
//! readiness. It cannot be a route on the protocol admin service, which owns its
//! own route set, so it binds its own listener.

#![cfg(feature = "_store-backend")]

use async_trait::async_trait;
use http::{Response, StatusCode, header};
use pingora_core::{apps::http_app::ServeHttp, protocols::http::ServerSession};
use praxis_core::{config::ReadinessMode, server::LifecycleHandle};
use praxis_protocol::http::pingora::health::PingoraHealthService;

use crate::store_provision::{StoreReadiness, StoreReadinessHandle};

/// Default listen address for the readiness endpoint.
pub const DEFAULT_READINESS_ADDR: &str = "0.0.0.0:9200";

/// Environment variable that overrides the readiness listen address.
pub const READINESS_ADDR_ENV: &str = "PRAXIS_STORE_READINESS_ADDR";

/// Request path the readiness probe targets.
pub const READINESS_PATH: &str = "/ready";

/// The readiness listen address: the override when set, else the default.
#[must_use]
pub fn readiness_addr() -> String {
    std::env::var(READINESS_ADDR_ENV).unwrap_or_else(|_| DEFAULT_READINESS_ADDR.to_owned())
}

/// Compose the readiness verdict from store, cluster, and lifecycle state.
///
/// Ready (200) only when the store, cluster, and gateway lifecycle are ready.
fn compose_readiness(store: StoreReadiness, cluster_ready: bool, lifecycle_ready: bool) -> (u16, String) {
    let store_label = match store {
        StoreReadiness::Ready => "ready",
        StoreReadiness::Pending => "pending",
        StoreReadiness::Failed => "failed",
    };
    let ready = store == StoreReadiness::Ready && cluster_ready && lifecycle_ready;
    let code = if ready { 200 } else { 503 };
    let status = if ready { "ready" } else { "not_ready" };
    let lifecycle_detail = if lifecycle_ready {
        ""
    } else {
        r#","lifecycle_ready":false"#
    };
    let body = format!(
        r#"{{"status":"{status}","store":"{store_label}","clusters_ready":{cluster_ready}{lifecycle_detail}}}"#
    );
    (code, body)
}

/// Readiness HTTP service composing store, cluster, and gateway lifecycle state.
pub struct StoreReadinessService {
    /// Store-provisioning readiness, shared with the provisioning service.
    readiness: StoreReadinessHandle,
    /// Shared cluster-health registry, read live so a reload's replacement is
    /// reflected instead of a startup snapshot.
    health: crate::SharedHealthRegistry,
    /// Upstream gate selected by the gateway administrator.
    mode: ReadinessMode,
    /// Gateway lifecycle, when this endpoint is registered by the server.
    lifecycle: Option<LifecycleHandle>,
}

impl StoreReadinessService {
    /// Build the service over the store handle and the cluster health registry.
    #[must_use]
    pub fn new(readiness: StoreReadinessHandle, health: crate::SharedHealthRegistry) -> Self {
        Self {
            readiness,
            health,
            mode: ReadinessMode::Serving,
            lifecycle: None,
        }
    }

    /// Apply the gateway lifecycle and runtime-service readiness gate.
    #[must_use]
    pub fn with_lifecycle(mut self, lifecycle: LifecycleHandle) -> Self {
        self.lifecycle = Some(lifecycle);
        self
    }

    /// Apply the same upstream-health policy as the gateway readiness endpoint.
    pub(crate) fn with_readiness(mut self, mode: ReadinessMode) -> Self {
        self.mode = mode;
        self
    }

    /// The current readiness verdict.
    fn verdict(&self) -> (u16, String) {
        let current = std::sync::Arc::clone(&self.health.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        let cluster_ready = PingoraHealthService::new(Some(current), false)
            .with_readiness(self.mode)
            .ready_response()
            .0
            == 200;
        let store = self.readiness.current();
        // Reuse Core's lifecycle gate, keeping cluster health separate in the
        // response when the gateway is initializing, draining, or stopped.
        let lifecycle_ready = self.lifecycle.as_ref().is_none_or(|lifecycle| {
            PingoraHealthService::new(None, false)
                .with_lifecycle(lifecycle.clone())
                .ready_response()
                .0
                == 200
        });
        compose_readiness(store, cluster_ready, lifecycle_ready)
    }
}

#[async_trait]
impl ServeHttp for StoreReadinessService {
    async fn response(&self, http_session: &mut ServerSession) -> Response<Vec<u8>> {
        let (code, body) = if http_session.req_header().uri.path() == READINESS_PATH {
            self.verdict()
        } else {
            (404, r#"{"error":"not found"}"#.to_owned())
        };
        let mut response = Response::new(body.into_bytes());
        *response.status_mut() = StatusCode::from_u16(code).unwrap_or(StatusCode::SERVICE_UNAVAILABLE);
        response.headers_mut().insert(
            header::CONTENT_TYPE,
            header::HeaderValue::from_static("application/json"),
        );
        response
    }
}

#[cfg(test)]
mod tests {
    use super::{LifecycleHandle, StoreReadiness, StoreReadinessService, compose_readiness};
    use crate::store_provision::StoreReadinessHandle;

    #[test]
    fn ready_only_when_store_and_cluster_ready() {
        assert_eq!(compose_readiness(StoreReadiness::Ready, true, true).0, 200);
    }

    #[test]
    fn not_ready_when_store_not_ready() {
        assert_eq!(compose_readiness(StoreReadiness::Pending, true, true).0, 503);
        assert_eq!(compose_readiness(StoreReadiness::Failed, true, true).0, 503);
    }

    #[test]
    fn not_ready_when_cluster_degraded_even_if_store_ready() {
        assert_eq!(compose_readiness(StoreReadiness::Ready, false, true).0, 503);
    }

    #[test]
    fn body_reports_store_and_cluster_state() {
        let (_, body) = compose_readiness(StoreReadiness::Failed, false, true);
        assert!(body.contains(r#""store":"failed""#));
        assert!(body.contains(r#""clusters_ready":false"#));
    }

    #[test]
    fn lifecycle_gates_the_store_endpoint_through_startup_and_shutdown() {
        let lifecycle = LifecycleHandle::new();
        let service = StoreReadinessService::new(StoreReadinessHandle::ready(), std::sync::Arc::default())
            .with_lifecycle(lifecycle.clone());

        let (code, body) = service.verdict();
        assert_eq!(code, 503, "initialization must not report ready");
        assert_eq!(
            body,
            r#"{"status":"not_ready","store":"ready","clusters_ready":true,"lifecycle_ready":false}"#
        );

        assert!(lifecycle.mark_serving().is_ok());
        let (code, body) = service.verdict();
        assert_eq!(code, 200);
        assert_eq!(body, r#"{"status":"ready","store":"ready","clusters_ready":true}"#);
        assert!(lifecycle.begin_drain());
        assert_eq!(service.verdict().0, 503);
        lifecycle.mark_stopped();
        assert_eq!(service.verdict().0, 503);
    }
}
