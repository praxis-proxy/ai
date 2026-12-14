// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Nonblocking delivery to independent, bounded sinks.

use std::{
    fs::OpenOptions,
    io::Write as _,
    sync::{
        Arc,
        mpsc::{SyncSender, sync_channel},
    },
    thread,
};

use anyhow::Result;

use super::{MeterConfig, UsageEvent};

/// Implement to forward sanitized per-turn events to another backend.
/// Runs on a dedicated worker. Implementations should bound their own I/O
/// timeouts and deduplicate retries by `event_id`.
pub trait UsageExporter: Send + Sync + 'static {
    /// Send a single sanitized turn record to the configured backend.
    ///
    /// # Errors
    ///
    /// Return an error when delivery fails. The worker accounts for the loss.
    fn export(&self, event: &UsageEvent) -> Result<()>;
}

/// One bounded queue per sink keeps a slow custom backend from blocking
/// the file writer or the WebSocket. Delivery is best effort.
pub(super) struct Sink {
    /// Bounded sink name for loss metrics.
    name: &'static str,
    /// Nonblocking queue to the exporter thread.
    sender: SyncSender<Arc<UsageEvent>>,
    /// Whether to record dropped events.
    prometheus: bool,
}

impl Sink {
    /// Create an exclusive private output file.
    pub(super) fn file(config: &MeterConfig, name: &str) -> Result<Self> {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        // A fresh private file in the per-run directory. Never follow a
        // pre-existing symlink or append events to an earlier run.
        let mut file = match options.open(name) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                let base = name.strip_suffix(".jsonl").unwrap_or(name);
                options.open(format!("{base}.{}.jsonl", uuid::Uuid::new_v4()))?
            },
            Err(error) => return Err(error.into()),
        };
        Self::new(config, "jsonl", move |event| {
            let mut line = serde_json::to_vec(event)?;
            line.push(b'\n');
            file.write_all(&line)?;
            Ok(())
        })
    }

    /// Start one bounded worker per destination.
    pub(super) fn new(
        config: &MeterConfig,
        name: &'static str,
        mut write: impl FnMut(&UsageEvent) -> Result<()> + Send + 'static,
    ) -> Result<Self> {
        let (sender, receiver) = sync_channel::<Arc<UsageEvent>>(config.queue_capacity);
        let prometheus = config.prometheus;
        thread::Builder::new().name(format!("usage-{name}")).spawn(move || {
            for event in receiver {
                if write(&event).is_err() {
                    dropped(prometheus, name, "write");
                }
            }
        })?;
        Ok(Self {
            name,
            sender,
            prometheus,
        })
    }

    /// Enqueue without applying exporter backpressure to inference.
    pub(super) fn submit(&self, event: Arc<UsageEvent>) {
        if self.sender.try_send(event).is_err() {
            dropped(self.prometheus, self.name, "queue");
        }
    }
}

/// Count and log a sanitized loss reason.
pub(super) fn dropped(prometheus: bool, sink: &'static str, reason: &'static str) {
    if prometheus {
        metrics::counter!("praxis_ws_export_dropped_total", "sink" => sink, "reason" => reason).increment(1);
    }
    // Never log exporter errors verbatim. They can include sensitive data.
    tracing::warn!(sink, reason, "WebSocket usage event dropped");
}
