// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Administrator opt-ins for Gemini translation losses.

use serde::Deserialize;

/// Gemini translation losses that an administrator can explicitly permit.
#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum LossyFeature {
    /// Forward the schema without guaranteeing strict conformance.
    StrictJsonSchema,
}
