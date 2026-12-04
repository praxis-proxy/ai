// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Placeholder `object_store` HTTP connector for the S3 file store.
//!
//! The working transport sends each request through a [`SubRequestClient`] to
//! the operator's cluster. That needs Praxis core to accept multi-chunk
//! `SubRequest` bodies, because an `object_store` upload part is a list of
//! `Bytes` chunks. Praxis core changes for that are pending.
//!
//! Until then every request fails with a clear error. Nothing served today
//! calls the store, so the filter, its config and its cluster resolution can
//! land first. This module is replaced by the working connector once core
//! supports chunked bodies.

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the service holds its client and cluster for a transport that is pending Praxis core changes"
    )
)]

use async_trait::async_trait;
use object_store::{
    ClientOptions,
    client::{HttpClient, HttpConnector, HttpError, HttpErrorKind, HttpRequest, HttpResponse, HttpService},
};
use praxis_filter::ClusterRef;

use crate::subrequest::SubRequestClient;

/// Connector that hands `object_store` a service bound to a cluster.
#[derive(Debug)]
pub(crate) struct SubrequestConnector {
    /// Client that will carry the requests once the transport works.
    client: SubRequestClient,
    /// Cluster that supplies endpoints, TLS and policy for the requests.
    cluster: ClusterRef,
}

impl SubrequestConnector {
    /// Bind a connector to `cluster`; `client` is the shared sub-request client.
    pub(crate) fn new(client: SubRequestClient, cluster: ClusterRef) -> Self {
        Self { client, cluster }
    }
}

impl HttpConnector for SubrequestConnector {
    fn connect(&self, _options: &ClientOptions) -> object_store::Result<HttpClient> {
        Ok(HttpClient::new(SubrequestService {
            client: self.client.clone(),
            cluster: self.cluster.clone(),
        }))
    }
}

/// `object_store` HTTP service for one connector.
#[derive(Debug)]
struct SubrequestService {
    /// Unused until the transport works (pending Praxis core changes).
    #[cfg_attr(
        test,
        expect(dead_code, reason = "used once the transport works; Praxis core changes are pending")
    )]
    client: SubRequestClient,
    /// Unused until the transport works (pending Praxis core changes).
    #[cfg_attr(
        test,
        expect(dead_code, reason = "used once the transport works; Praxis core changes are pending")
    )]
    cluster: ClusterRef,
}

/// Error returned by every request until the transport works.
#[derive(Debug, thiserror::Error)]
#[error("S3 transport over SubRequestClient is pending Praxis core changes (multi-chunk SubRequest bodies)")]
struct TransportPending;

#[async_trait]
impl HttpService for SubrequestService {
    async fn call(&self, _req: HttpRequest) -> Result<HttpResponse, HttpError> {
        // `Unknown` is not retried by object_store.
        Err(HttpError::new(HttpErrorKind::Unknown, TransportPending))
    }
}

/// Tests, plus the cluster helpers the S3 constructor tests share: a cluster
/// handle can only come from a real pipeline build.
#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::expect_used, reason = "tests")]
pub(crate) mod tests {
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use object_store::client::HttpErrorKind;
    use praxis_core::config::{Cluster, FilterEntry, InsecureOptions};
    use praxis_filter::{
        ChainBindingContext, ClusterRef, FilterAction, FilterError, FilterPipeline, FilterRegistry, HttpFilter,
        HttpFilterContext,
    };

    use super::{HttpConnector as _, SubrequestConnector};
    use crate::subrequest::isolated_client;

    /// Filter that only exists to capture the cluster it resolved.
    struct Capture;

    #[async_trait]
    impl HttpFilter for Capture {
        fn name(&self) -> &'static str {
            "capture_cluster"
        }

        async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
            Ok(FilterAction::Continue)
        }
    }

    /// The top-level cluster `s3` the tests resolve.
    pub(crate) fn test_cluster() -> Cluster {
        serde_yaml::from_str(
            "name: s3\nendpoints: [\"s3.example.com:443\"]\nhttp: { authority: s3.example.com }\ntls: {}\n",
        )
        .unwrap()
    }

    /// Resolve the cluster `s3` through a real pipeline build.
    pub(crate) fn cluster_ref() -> ClusterRef {
        let captured = Arc::new(Mutex::new(None));
        let slot = Arc::clone(&captured);
        let mut registry = FilterRegistry::with_builtins();
        registry
            .register_chain_binding(
                "capture_cluster",
                Arc::new(
                    move |_config: &serde_yaml::Value,
                          ctx: &ChainBindingContext<'_>|
                          -> Result<Box<dyn HttpFilter>, FilterError> {
                        *slot.lock().unwrap() = Some(ctx.cluster("s3")?);
                        Ok(Box::new(Capture))
                    },
                ),
            )
            .unwrap();
        let mut entries: Vec<FilterEntry> = vec![serde_yaml::from_str("filter: capture_cluster").unwrap()];
        FilterPipeline::build_with_chains(
            &mut entries,
            &registry,
            &std::collections::HashMap::new(),
            &InsecureOptions::default(),
            &[test_cluster()],
        )
        .unwrap();
        captured.lock().unwrap().take().unwrap()
    }

    /// A placeholder connector over a test cluster.
    pub(crate) fn pending_connector() -> SubrequestConnector {
        SubrequestConnector::new(isolated_client(1), cluster_ref())
    }

    #[tokio::test(start_paused = true)]
    async fn every_request_fails_pending_without_retries() {
        let client = pending_connector()
            .connect(&object_store::ClientOptions::new())
            .expect("connect");
        let request = http::Request::builder()
            .uri("https://s3.example.com/key")
            .body(bytes::Bytes::new().into())
            .unwrap();
        let started = tokio::time::Instant::now();
        let error = client.execute(request).await.unwrap_err();
        assert!(matches!(error.kind(), HttpErrorKind::Unknown));
        assert!(error.to_string().contains("pending Praxis core changes"), "{error}");
        assert_eq!(started.elapsed(), std::time::Duration::ZERO);
    }
}
