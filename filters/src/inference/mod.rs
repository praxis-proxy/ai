// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024 Praxis Contributors

//! AI inference proxy filters.

mod llmisvc_model_provider_resolver;
mod model_selection;
mod model_to_header;
mod model_to_provider;
mod semantic_classification;
mod semantic_degradation;

pub use llmisvc_model_provider_resolver::LlmisvcModelProviderResolverFilter;
pub use model_selection::{EFFECTIVE_MODEL, ModelSelectionFilter, SemanticModelSelector};
pub use model_to_header::ModelToHeaderFilter;
pub use model_to_provider::ModelToProviderFilter;
pub use semantic_classification::{
    ClassificationCause, ClassificationFailure, ClassificationOutcome, ClassifiedEvidence, EvidenceContract,
    EvidenceDefect, NotAttemptedReason, RankedSignal,
};
pub use semantic_degradation::DegradeReason;
