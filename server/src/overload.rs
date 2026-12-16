// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Opt-in pressure sampling for the AI gateway.
//!
//! Mirrors the gauge-only sampler wiring in Praxis core's private
//! `crates/server/src/server.rs` at `0fa2a673`. Keep the two in step and remove
//! this copy when AI adopts core's server composition boundary:
//! <https://github.com/praxis-proxy/praxis/issues/1076>.

use std::sync::Arc;

use pingora_core::{server::ShutdownWatch, services::background::BackgroundService};
use praxis_core::overload::{Bands, Inputs, Monitor, SAMPLE_INTERVAL, Signal};

/// Publishes core pressure readings without changing overload admission.
pub(crate) struct PressureSampler {
    /// Configured RSS cap, when heap pressure can be measured.
    pub(crate) heap_max_bytes: Option<usize>,
    /// Configured resource thresholds used by the core pressure monitor.
    pub(crate) bands: Bands,
    /// Identifies this server's metric series; sampling leaves its actions disabled.
    pub(crate) signal: Arc<Signal>,
}

#[async_trait::async_trait]
impl BackgroundService for PressureSampler {
    async fn start(&self, mut shutdown: ShutdownWatch) {
        let mut monitor = Monitor::with_bands(self.bands);
        let mut interval = tokio::time::interval(SAMPLE_INTERVAL);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        tracing::info!("overload pressure gauges enabled");

        while !*shutdown.borrow() {
            tokio::select! {
                biased;
                _ = shutdown.changed() => break,
                _ = interval.tick() => {
                    let pressures = monitor.observe(Inputs {
                        heap_max_bytes: self.heap_max_bytes.and_then(|bytes| u64::try_from(bytes).ok()),
                        connections: praxis_protocol::connections::global_usage()
                            .and_then(|(used, limit)| Some((u64::try_from(used).ok()?, u64::try_from(limit).ok()?))),
                        file_descriptors: praxis_core::fd::usage().map(|usage| (usage.open, usage.limit)),
                    });
                    for (resource, pressure) in pressures.iter() {
                        praxis_protocol::http::pingora::metrics::set_overload_pressure(resource, pressure, self.signal.id());
                    }
                },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use pingora_core::services::background::BackgroundService as _;

    use super::PressureSampler;

    #[tokio::test]
    async fn sampler_stops_when_the_gateway_shuts_down() -> Result<(), Box<dyn std::error::Error>> {
        let (shutdown, watch) = tokio::sync::watch::channel(false);
        let sampler = sampler();
        let signal = Arc::clone(&sampler.signal);
        let task = tokio::spawn(async move {
            sampler.start(watch).await;
        });
        tokio::task::yield_now().await;
        assert!(
            !signal.is_enabled(),
            "pressure sampling must leave overload actions disabled"
        );
        shutdown.send(true)?;
        tokio::time::timeout(Duration::from_millis(100), task).await??;
        Ok(())
    }

    #[tokio::test]
    async fn sampler_exits_when_shutdown_was_already_requested() -> Result<(), Box<dyn std::error::Error>> {
        let (_shutdown, watch) = tokio::sync::watch::channel(true);
        tokio::time::timeout(Duration::from_millis(100), sampler().start(watch)).await?;
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Test Utilities
    // -------------------------------------------------------------------------

    /// A sampler with the default pressure thresholds and no heap cap.
    fn sampler() -> PressureSampler {
        PressureSampler {
            heap_max_bytes: None,
            bands: praxis_core::overload::Bands::default(),
            signal: Arc::new(praxis_core::overload::Signal::default()),
        }
    }
}
