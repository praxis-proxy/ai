// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! `cargo xtask fips runtime-probe`: drive Praxis AI's listener probes
//! against the shipped image on a FIPS host.

mod runtime_probe;

use clap::{Parser, Subcommand};

/// The default FIPS feature set, built `--no-default-features`.
///
/// Keep this in sync with `FIPS_DEFAULT_FEATURES` in the Makefile. Qualification
/// of an opt-in profile passes its selected features to the runtime probe.
pub(crate) const FIPS_FEATURES: &str = "aws-sigv4-filter";

// -----------------------------------------------------------------------------
// CLI Arguments
// -----------------------------------------------------------------------------

/// CLI arguments for `cargo xtask fips`.
#[derive(Parser)]
pub(crate) struct Args {
    /// The FIPS task to run.
    #[command(subcommand)]
    command: Command,
}

/// FIPS tasks.
#[derive(Subcommand)]
enum Command {
    /// Run the shipped FIPS image on this FIPS host and drive the listener
    /// probes against it.
    RuntimeProbe(runtime_probe::Args),
}

// -----------------------------------------------------------------------------
// Entry Point
// -----------------------------------------------------------------------------

/// Dispatch a FIPS task.
pub(crate) fn run(args: Args) {
    match args.command {
        Command::RuntimeProbe(args) => runtime_probe::run(&args),
    }
}
