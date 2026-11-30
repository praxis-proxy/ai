// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Shared policy for explicitly configured lossy translation exceptions.

/// Permit a named loss only when the filter's typed configuration lists it.
/// The caller supplies the protocol-specific rejection message.
pub(crate) fn require_opt_in<T: PartialEq>(allowed: &[T], feature: &T, rejection: &str) -> Result<(), String> {
    if allowed.contains(feature) {
        Ok(())
    } else {
        Err(rejection.to_owned())
    }
}
