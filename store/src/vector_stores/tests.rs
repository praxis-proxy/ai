// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Boundary checks for shared vector store values.

use super::{
    ChunkSizes, IngestionFailure, IngestionFailureCode, IntegerIn, ListOptions, SafeClientMessage, Score, VectorStoreId,
};
use crate::SortDirection;

#[test]
fn chunk_sizes_enforce_inclusive_bounds_and_round_overlap_down() {
    assert_eq!(ChunkSizes::new(800, 400), Some(ChunkSizes::AUTO));
    assert!(ChunkSizes::new(99, 0).is_none());
    assert!(ChunkSizes::new(100, 0).is_some());
    assert!(ChunkSizes::new(101, 50).is_some());
    assert!(ChunkSizes::new(101, 51).is_none());
    assert!(ChunkSizes::new(4096, 2048).is_some());
    assert!(ChunkSizes::new(4097, 0).is_none());
}

#[test]
fn bounded_inputs_include_both_endpoints() {
    assert!(IntegerIn::<1, 365>::new(0).is_none());
    assert!(IntegerIn::<1, 365>::new(1).is_some());
    assert!(IntegerIn::<1, 365>::new(365).is_some());
    assert!(IntegerIn::<1, 365>::new(366).is_none());
}

#[test]
fn list_defaults_to_twenty_newest_first() {
    let page = ListOptions::<VectorStoreId>::default();
    assert_eq!(page.before, None);
    assert_eq!(page.after, None);
    assert_eq!(page.order, SortDirection::Desc);
    assert_eq!(page.limit.get(), 20);
}

#[test]
fn scores_are_finite_and_in_the_closed_unit_interval() {
    assert_eq!(Score::new(0.0), Some(Score::default()));
    assert!(Score::new(1.0).is_some());
    for value in [-0.1, 1.1, f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert!(Score::new(value).is_none(), "accepted score {value}");
    }
}

#[test]
fn overdue_ingestion_has_a_stable_client_facing_failure() {
    assert_eq!(IngestionFailure::TIMEOUT.code, IngestionFailureCode::ServerError);
    assert_eq!(
        IngestionFailure::TIMEOUT.message,
        SafeClientMessage("Ingestion timed out.")
    );
}
