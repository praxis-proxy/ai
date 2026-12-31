// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! OpenAI Vector Stores API family.

pub(crate) mod routes;

#[cfg(feature = "openai-vector-stores")]
pub(crate) mod contracts;
#[cfg(feature = "openai-vector-stores")]
mod openapi;
#[cfg(test)]
#[cfg(feature = "openai-vector-stores")]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::print_stdout,
    clippy::too_many_lines,
    reason = "tests"
)]
mod tests;

#[cfg(feature = "openai-vector-stores")]
pub use openapi::implementation_openapi_json;
