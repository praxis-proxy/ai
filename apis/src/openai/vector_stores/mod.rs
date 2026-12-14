// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! OpenAI Vector Stores API family.

pub(crate) mod routes;

#[cfg(feature = "openai-vector-stores")]
pub(crate) mod contracts;
#[cfg(feature = "openai-vector-stores")]
mod openapi;

#[cfg(feature = "openai-vector-stores")]
pub use openapi::implementation_openapi_json;
