// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Destination of one MCP broker backend exchange.
//!
//! Each exchange is staged at the server's top-level cluster. A backend
//! session lives on one endpoint, so exchanges on an existing session
//! (`notifications/initialized`, `tools/list`, `DELETE`) are pinned to the
//! endpoint that created it, and an `initialize` reports the endpoint it
//! dialed so the broker can pin those later exchanges. A reply to a request
//! the server sent on an open response stream shares that stream's
//! connection slot, so it is admitted when the stream holds the cluster's
//! last `max_connections` slot.

use std::sync::Arc;

use praxis_ai_apis::mcp_session::McpExchangeStage;
use praxis_filter::{ClusterRef, DialedEndpoint, RequestExtensions, StagedCluster};

// -----------------------------------------------------------------------------
// ClusterStage
// -----------------------------------------------------------------------------

/// Stages one backend exchange at a cluster, optionally pinned to an endpoint.
#[derive(Debug)]
pub(crate) struct ClusterStage {
    /// Server cluster, resolved at config load.
    cluster: ClusterRef,
    /// Endpoint the exchange must reach, when a session already lives there.
    endpoint: Option<Arc<str>>,
    /// Destination of the open stream this exchange answers on; it shares
    /// that stream's connection slot.
    stream: Option<StagedCluster>,
    /// Receives the endpoint the exchange dialed.
    dialed: DialedEndpoint,
}

impl ClusterStage {
    /// Stage `cluster`, optionally pinned to `endpoint`.
    pub(crate) fn new(cluster: &ClusterRef, endpoint: Option<Arc<str>>) -> Self {
        Self {
            cluster: cluster.clone(),
            endpoint,
            stream: None,
            dialed: DialedEndpoint::default(),
        }
    }

    /// Endpoint the exchange dialed; `None` before it dialed or when no
    /// attempt got that far.
    pub(crate) fn dialed(&self) -> Option<Arc<str>> {
        self.dialed.get()
    }

    /// Stage for the next exchange on this one's endpoint.
    fn next(&self) -> Self {
        let endpoint = self.dialed().or_else(|| self.endpoint.clone());
        Self::new(&self.cluster, endpoint)
    }

    /// The staged cluster's name.
    #[cfg(test)]
    pub(crate) fn cluster_name(&self) -> &str {
        self.cluster.name()
    }

    /// The endpoint this exchange is pinned to.
    #[cfg(test)]
    pub(crate) fn endpoint(&self) -> Option<&str> {
        self.endpoint.as_deref()
    }
}

impl McpExchangeStage for ClusterStage {
    fn stage(&self, extensions: &mut RequestExtensions) {
        extensions.insert(match (&self.stream, &self.endpoint) {
            (Some(stream), _) => stream.clone(),
            (None, Some(endpoint)) => StagedCluster::new(&self.cluster).with_endpoint(Arc::clone(endpoint)),
            (None, None) => StagedCluster::new(&self.cluster),
        });
        extensions.insert(self.dialed.clone());
    }

    /// On the open stream's destination when this exchange returned one, so
    /// the message shares its connection slot. Otherwise pinned to the
    /// endpoint this exchange dialed, or to its own pin; with neither known
    /// the cluster's strategy picks, as for the exchange itself.
    fn follow_up(&self) -> Arc<dyn McpExchangeStage> {
        let mut next = self.next();
        next.stream = self.dialed.follow_up();
        Arc::new(next)
    }
}

// -----------------------------------------------------------------------------
// Test Support
// -----------------------------------------------------------------------------

#[cfg(test)]
pub(crate) use self::test_support::test_cluster;

#[cfg(test)]
#[expect(clippy::expect_used, reason = "test support")]
mod test_support {
    use std::sync::{Arc, Mutex};

    use praxis_core::config::{Cluster, FilterEntry, InsecureOptions};
    use praxis_filter::{
        ChainBindingContext, ClusterRef, FilterAction, FilterError, FilterPipeline, FilterRegistry, HttpFilter,
        HttpFilterContext,
    };

    /// Filter the capturing factory returns; never run.
    struct Unused;

    #[async_trait::async_trait]
    impl HttpFilter for Unused {
        fn name(&self) -> &'static str {
            "capture_cluster"
        }

        async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
            Ok(FilterAction::Continue)
        }
    }

    /// Resolve a one-endpoint top-level cluster `name` (endpoint
    /// `127.0.0.1:3001`) the way a pipeline build does.
    pub(crate) fn test_cluster(name: &str) -> ClusterRef {
        let captured: Arc<Mutex<Option<ClusterRef>>> = Arc::default();
        let registry = capturing_registry(name, Arc::clone(&captured));
        let mut entries: Vec<FilterEntry> = serde_yaml::from_str("- filter: capture_cluster\n").expect("entry parses");
        let clusters: Vec<Cluster> =
            serde_yaml::from_str(&format!("- name: {name}\n  endpoints: [\"127.0.0.1:3001\"]\n"))
                .expect("cluster parses");
        let _pipeline = FilterPipeline::build_with_chains(
            &mut entries,
            &registry,
            &std::collections::HashMap::new(),
            &InsecureOptions::default(),
            &clusters,
        )
        .expect("pipeline builds");
        captured.lock().expect("capture slot").take().expect("cluster resolved")
    }

    /// Builtins plus `capture_cluster`, which resolves `name` into `slot`.
    fn capturing_registry(name: &str, slot: Arc<Mutex<Option<ClusterRef>>>) -> FilterRegistry {
        let wanted = name.to_owned();
        let mut registry = FilterRegistry::with_builtins();
        registry
            .register_chain_binding(
                "capture_cluster",
                Arc::new(move |_config: &serde_yaml::Value, ctx: &ChainBindingContext<'_>| {
                    let cluster = ctx.cluster(&wanted)?;
                    *slot
                        .lock()
                        .map_err(|_poisoned| FilterError::from("capture slot poisoned"))? = Some(cluster);
                    let filter: Box<dyn HttpFilter> = Box::new(Unused);
                    Ok(filter)
                }),
            )
            .expect("capture filter registers");
        registry
    }
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;

    #[test]
    fn stages_the_cluster_and_a_dialed_handle() {
        let stage = ClusterStage::new(&test_cluster("weather-mcp"), None);
        let mut extensions = RequestExtensions::default();

        stage.stage(&mut extensions);

        assert!(
            extensions.get::<StagedCluster>().is_some(),
            "the exchange must be staged at the cluster"
        );
        assert!(
            extensions.get::<DialedEndpoint>().is_some(),
            "the executor must have a handle to report the dialed endpoint"
        );
        assert!(stage.dialed().is_none(), "nothing is dialed before the exchange runs");
    }

    #[test]
    fn next_exchange_keeps_the_pin() {
        let stage = ClusterStage::new(&test_cluster("weather-mcp"), Some(Arc::from("127.0.0.1:3001")));

        let next = stage.next();

        assert_eq!(next.cluster_name(), "weather-mcp", "the same cluster is dialed");
        assert_eq!(
            next.endpoint(),
            Some("127.0.0.1:3001"),
            "an answer on an open stream reaches the endpoint serving it"
        );
    }

    #[test]
    fn next_exchange_of_an_undialed_stage_is_unpinned() {
        let stage = ClusterStage::new(&test_cluster("weather-mcp"), None);

        assert!(
            stage.next().endpoint().is_none(),
            "with no pin and no dial the cluster's strategy picks"
        );
    }
}
