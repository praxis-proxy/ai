// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024 Praxis Contributors

//! AI inference proxy filters.

#[cfg(feature = "complexity-policy")]
pub mod complexity_policy;

mod llmisvc_model_provider_resolver;
mod model_selection;
mod model_to_header;
mod model_to_provider;
#[cfg(feature = "llmd-semantic-classifier")]
pub mod semantic_classifier;

pub use llmisvc_model_provider_resolver::LlmisvcModelProviderResolverFilter;
pub use model_selection::{EFFECTIVE_MODEL, ModelSelectionFilter, SemanticModelSelector};
pub use model_to_header::ModelToHeaderFilter;
pub use model_to_provider::ModelToProviderFilter;
