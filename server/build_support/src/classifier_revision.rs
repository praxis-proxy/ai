// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Classifier Git provenance from the workspace lockfile.

use std::path::Path;

/// Read the resolved Git revision of the embedded classifier from a Cargo lockfile.
///
/// # Errors
///
/// Returns an error when the lockfile does not establish one Git revision.
pub fn classifier_revision(lock_path: &Path) -> Result<String, &'static str> {
    let lock = std::fs::read_to_string(lock_path)
        .map_err(|_error| "cannot read workspace Cargo.lock")?
        .parse::<toml::Table>()
        .map_err(|_error| "cannot parse workspace Cargo.lock")?;
    let mut packages = lock
        .get("package")
        .and_then(toml::Value::as_array)
        .ok_or("workspace Cargo.lock has no package list")?
        .iter()
        .filter(|pkg| pkg.get("name").and_then(toml::Value::as_str) == Some("llm-d-sc"));
    let revision = packages
        .next()
        .and_then(|pkg| pkg.get("source")?.as_str()?.strip_prefix("git+")?.rsplit_once('#'))
        .map(|(_, revision)| revision)
        .filter(|rev| rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
        .ok_or("workspace Cargo.lock has no resolved llm-d-sc Git commit")?;
    if packages.next().is_some() {
        return Err("workspace Cargo.lock has multiple llm-d-sc packages");
    }
    Ok(revision.to_owned())
}

#[cfg(test)]
#[expect(clippy::expect_used, reason = "temporary lockfile fixtures")]
mod tests {
    use super::*;

    #[test]
    fn missing_workspace_lockfile_has_no_revision() {
        let directory = tempfile::tempdir().expect("temporary workspace");
        assert!(classifier_revision(&directory.path().join("Cargo.lock")).is_err());
    }

    #[test]
    fn local_classifier_dependency_has_no_git_revision() {
        let directory = tempfile::tempdir().expect("temporary workspace");
        let lock_path = directory.path().join("Cargo.lock");
        std::fs::write(&lock_path, "[[package]]\nname = \"llm-d-sc\"\nversion = \"0.1.0\"\n")
            .expect("write local dependency fixture");
        assert!(classifier_revision(&lock_path).is_err());
    }

    #[test]
    fn git_classifier_dependency_supplies_its_resolved_commit() {
        let directory = tempfile::tempdir().expect("temporary workspace");
        let lock_path = directory.path().join("Cargo.lock");
        let commit = "a".repeat(40);
        std::fs::write(
            &lock_path,
            format!(
                "[[package]]\nname = \"llm-d-sc\"\nversion = \"0.1.0\"\nsource = \"git+https://example.com/classifier?branch=main#{commit}\"\n"
            ),
        )
        .expect("write Git dependency fixture");
        assert_eq!(classifier_revision(&lock_path), Ok(commit));
    }
}
