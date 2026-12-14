// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Bind the Responses endpoint and its credential chain. Praxis Core owns
//! dialing and the upgrade. Only the explicit loopback mode accepts cleartext.

use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use praxis_core::{config::ChainRef, subrequest::SubRequestClient};
use praxis_filter::{
    ChainBindingContext, ClusterRef, FilterError, FilterPipeline, FilteredSubrequestExecutor, SubrequestRuntime,
    WebSocketConnection,
};

use super::{
    MAX_MESSAGE,
    config::{FilterConfig, RESPONSES_PATH},
    response::Responses,
};

/// Connection-local response history and cluster capacity.
pub(super) struct Upstream {
    /// Framed provider connection.
    pub wire: WebSocketConnection,
    /// Correlation state stays with its connection.
    pub responses: Responses,
}

/// Resolve all operator-named resources at pipeline construction.
pub(super) struct Provider {
    /// Selected only for the original loopback configuration.
    local: Option<std::net::SocketAddrV4>,
    /// Selected for production WSS.
    cluster: Option<ClusterRef>,
    /// Absent in validation-only registries.
    client: Option<SubRequestClient>,
    /// Only credential injection is meaningful during a provider upgrade.
    pub(super) outbound: Box<FilterPipeline>,
}

impl Provider {
    /// Bind the cluster once without I/O.
    pub fn bind(
        binding: &ChainBindingContext<'_>,
        client: Option<SubRequestClient>,
        config: &FilterConfig,
    ) -> Result<Self, FilterError> {
        let empty = ChainRef::Inline {
            name: "provider".to_owned(),
            filters: Vec::new(),
        };
        let outbound = binding.bind_chain(config.outbound_filters.as_ref().unwrap_or(&empty))?;
        if !outbound.supports_websocket_credentials() {
            return Err("WebSocket outbound_filters only supports credential_injection".into());
        }
        Ok(Self {
            local: config.upstream,
            cluster: config
                .cluster
                .as_deref()
                .map(|name| binding.cluster(name))
                .transpose()?,
            client,
            outbound: Box::new(outbound),
        })
    }

    /// Core owns the dial, credential boundary and connection lease. Correlation
    /// belongs to this Responses session and resets on a new connection.
    pub async fn connect(&self, deadline: Duration) -> Result<Upstream> {
        let path = RESPONSES_PATH.parse()?;
        let result = if let Some(address) = self.local {
            Box::pin(WebSocketConnection::loopback(address, path, MAX_MESSAGE, deadline)).await
        } else {
            let executor = FilteredSubrequestExecutor::for_callout(
                self.client.clone().context("missing provider transport")?,
                SubrequestRuntime::new(None, false, None, Instant::now()),
                0,
                MAX_MESSAGE,
                deadline,
            );
            let cluster = self.cluster.as_ref().context("missing cluster")?;
            Box::pin(executor.connect_websocket(&self.outbound, cluster, path)).await
        };
        let wire = result.map_err(|_error| anyhow::anyhow!("provider upgrade failed"))?;
        Ok(Upstream {
            wire,
            responses: Responses::default(),
        })
    }
}
