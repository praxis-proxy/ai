// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Verify prepared `ModelCar` bytes against independent release inputs.

use std::{
    fs,
    path::PathBuf,
    time::{Duration, Instant},
};

use clap::Parser as _;
use praxis_ai::modelcar::{ManifestPin, ModelCarManifest};
use tokio_util::sync::CancellationToken;

/// Content verification before the release bundles a mounted `ModelCar`.
#[derive(clap::Parser)]
struct Arguments {
    /// Staged directory containing only the model payload.
    #[arg(long)]
    directory: PathBuf,
    /// Release manifest that describes the staged payload.
    #[arg(long)]
    manifest: PathBuf,
    /// Trusted SHA-256 of the delivery.json bytes, with its sha256: prefix.
    #[arg(long)]
    manifest_sha256: String,
    /// JSON file containing the independently configured classifier tuple.
    #[arg(long)]
    policy_classifier: PathBuf,
    /// Source commit pinned for the classifier implementation.
    #[arg(long)]
    implementation_revision: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Arguments::parse();
    let policy = fs::read(&args.policy_classifier).map_err(|_untrusted| "cannot read policy classifier tuple")?;
    let policy = serde_json::from_slice(&policy).map_err(|_untrusted| "invalid policy classifier tuple")?;
    let manifest = ModelCarManifest::verify(
        &std::path::absolute(args.directory)?,
        &ManifestPin {
            path: &args.manifest,
            sha256: &args.manifest_sha256,
        },
        &policy,
        Instant::now() + Duration::from_secs(120),
        &CancellationToken::new(),
    )?;
    if manifest.implementation_revision() != args.implementation_revision {
        return Err("ModelCar implementation revision differs from the release pin".into());
    }
    Ok(())
}
