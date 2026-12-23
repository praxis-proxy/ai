// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Integrity and policy compatibility checks for a mounted complexity `ModelCar`.

use std::{
    collections::HashSet,
    fs::{self, File},
    io::{self, Read as _},
    path::{Component, Path, PathBuf},
    time::Instant,
};

use praxis_ai_apis::hash::{Sha256, hex};
use praxis_ai_filters::inference::complexity_policy::ClassifierRevision;
use serde::Deserialize;
use tokio_util::sync::CancellationToken;

/// Supported v1 paths, relative to the model directory.
const PAYLOAD: [&str; 5] = [
    "model.safetensors",
    "config.json",
    "tokenizer.json",
    "modules.json",
    "1_Pooling/config.json",
];
/// Release manifest projected beside the gateway configuration.
pub(crate) const MANIFEST_NAME: &str = "delivery.json";
/// Bound for a v1 manifest or payload read buffer.
const MANIFEST_LIMIT: usize = 64 * 1024;
/// v1 upper bound on model input bytes, excluding the manifest.
const PAYLOAD_LIMIT: u64 = 768 * 1024 * 1024;

/// Location of the release manifest and the independently trusted pin.
pub struct ManifestPin<'a> {
    /// Path to the manifest supplied with the deployment config.
    pub path: &'a Path,
    /// Prefixed SHA-256 of the exact manifest bytes.
    pub sha256: &'a str,
}

/// A verified v1 delivery manifest.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelCarManifest {
    /// Version of the delivery manifest contract.
    schema_version: u32,
    /// Exact identity required by the independent complexity policy.
    classifier: ClassifierRevision,
    /// Source commit that must agree with the warmed runtime.
    implementation_revision: String,
    /// The same content pin passed to the producer's `expected_digest`.
    expected_digest: String,
    /// Release-specific bound on the sum of model file sizes.
    max_payload_bytes: u64,
    /// Every model input with its exact size and checksum.
    files: [PayloadFile; PAYLOAD.len()],
}

/// One model input listed in `delivery.json`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PayloadFile {
    /// Allowlisted relative file name.
    path: String,
    /// Exact byte length.
    bytes: u64,
    /// SHA-256 of the complete file, with its algorithm prefix.
    sha256: String,
}

/// Bounded failure reasons, safe to report without logging input text or paths.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelCarError {
    /// The model directory is absent.
    Missing,
    /// An input is missing, unreadable or shorter than declared.
    Partial,
    /// The file set, manifest schema or bounds are invalid.
    Format,
    /// A file does not match its trusted SHA-256.
    Checksum,
    /// A supplied digest has invalid syntax.
    Digest,
    /// The declared classifier tuple differs from the configured policy.
    PolicyMismatch,
    /// Verification ran past its deadline.
    Timeout,
    /// Verification was cancelled before completion.
    Cancelled,
}

impl std::fmt::Display for ModelCarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let reason = match self {
            Self::Missing => "missing",
            Self::Partial => "partial",
            Self::Format => "format",
            Self::Checksum => "checksum",
            Self::Digest => "digest",
            Self::PolicyMismatch => "policy_mismatch",
            Self::Timeout => "timeout",
            Self::Cancelled => "cancelled",
        };
        write!(f, "ModelCar verification failed ({reason})")
    }
}

impl std::error::Error for ModelCarError {}

impl ModelCarManifest {
    /// Classifier identity independently matched against the policy.
    #[must_use]
    pub const fn classifier(&self) -> &ClassifierRevision {
        &self.classifier
    }

    /// Expected implementation revision for the runtime identity check.
    #[must_use]
    pub fn implementation_revision(&self) -> &str {
        &self.implementation_revision
    }

    /// The approved content digest that the producer computes on the mounted payload.
    #[must_use]
    pub fn expected_digest(&self) -> &str {
        &self.expected_digest
    }

    /// Verify the exact mounted v1 input set against its trusted manifest hash and policy.
    ///
    /// The directory must be absolute and its contents must remain immutable
    /// from verification through model load. The trusted hash covers the bytes
    /// of `delivery.json`. The registry and node verify the separate OCI digest.
    ///
    /// # Errors
    /// Returns a bounded reason for invalid inputs, integrity or policy mismatch,
    /// cancellation or timeout. Verification does not load a model or fetch files.
    pub fn verify(
        directory: &Path,
        manifest: &ManifestPin<'_>,
        policy: &ClassifierRevision,
        deadline: Instant,
        cancel: &CancellationToken,
    ) -> Result<Self, ModelCarError> {
        let expected = digest_hex(manifest.sha256)?;
        check_budget(deadline, cancel)?;
        check_tree(directory)?;

        let mut bytes = Vec::new();
        // A ConfigMap projects its keys as symlinks. Read the release manifest
        // by path and verify its pinned bytes before interpreting any fields.
        if !fs::metadata(manifest.path).map_err(unreadable)?.is_file() {
            return Err(ModelCarError::Format);
        }
        File::open(manifest.path)
            .map_err(unreadable)?
            .take(MANIFEST_LIMIT as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(unreadable)?;
        check_budget(deadline, cancel)?;
        if bytes.len() > MANIFEST_LIMIT {
            return Err(ModelCarError::Format);
        }
        if hex(&Sha256::digest(&bytes)) != expected {
            return Err(ModelCarError::Checksum);
        }
        let manifest = serde_json::from_slice::<Self>(&bytes).map_err(|_untrusted| ModelCarError::Format)?;
        manifest.check_metadata(policy)?;

        let mut buffer = vec![0; MANIFEST_LIMIT];
        for input in &manifest.files {
            check_budget(deadline, cancel)?;
            let file = open_file(&directory.join(&input.path))?;
            input.verify(file, &mut buffer, deadline, cancel)?;
        }
        check_budget(deadline, cancel)?;
        Ok(manifest)
    }

    /// Check the manifest fields, paths and declared byte limits before payload reads.
    fn check_metadata(&self, policy: &ClassifierRevision) -> Result<(), ModelCarError> {
        if self.schema_version != 1
            || !lower_hex(&self.implementation_revision, 40)
            || !(1..=PAYLOAD_LIMIT).contains(&self.max_payload_bytes)
        {
            return Err(ModelCarError::Format);
        }
        self.expected_digest
            .strip_prefix("blake3:")
            .filter(|value| lower_hex(value, 64))
            .ok_or(ModelCarError::Digest)?;
        self.classifier.validate().map_err(|_untrusted| ModelCarError::Format)?;
        if self.classifier != *policy {
            return Err(ModelCarError::PolicyMismatch);
        }
        let mut seen = HashSet::new();
        let mut total = 0_u64;
        for file in &self.files {
            let path = file.path.as_str();
            if !PAYLOAD.contains(&path) || !seen.insert(path) || file.bytes == 0 {
                return Err(ModelCarError::Format);
            }
            digest_hex(&file.sha256)?;
            total = total.checked_add(file.bytes).ok_or(ModelCarError::Format)?;
            if total > self.max_payload_bytes {
                return Err(ModelCarError::Format);
            }
        }
        Ok(())
    }
}

impl PayloadFile {
    /// Stream the file once, detecting extra bytes even if its metadata changes.
    fn verify(
        &self,
        file: File,
        buffer: &mut [u8],
        deadline: Instant,
        cancel: &CancellationToken,
    ) -> Result<(), ModelCarError> {
        let mut reader = file.take(self.bytes + 1);
        let mut hash = Sha256::new();
        loop {
            check_budget(deadline, cancel)?;
            let read = reader.read(buffer).map_err(unreadable)?;
            if read == 0 {
                break;
            }
            if reader.limit() == 0 {
                return Err(ModelCarError::Format);
            }
            hash.update(buffer.get(..read).ok_or(ModelCarError::Partial)?);
        }
        if reader.limit() != 1 {
            return Err(ModelCarError::Partial);
        }
        if hex(&hash.finish()) != digest_hex(&self.sha256)? {
            return Err(ModelCarError::Checksum);
        }
        Ok(())
    }
}

/// Verify the v1 tree has no extra entries before opening any files.
fn check_tree(directory: &Path) -> Result<(), ModelCarError> {
    check_directory_path(directory)?;
    for entry in fs::read_dir(directory).map_err(unreadable)? {
        let entry = entry.map_err(unreadable)?;
        match entry.file_name().to_str() {
            Some(name) if PAYLOAD.contains(&name) => {},
            Some("1_Pooling") if entry.file_type().is_ok_and(|kind| kind.is_dir()) => {},
            _ => return Err(ModelCarError::Format),
        }
    }
    for entry in fs::read_dir(directory.join("1_Pooling")).map_err(unreadable)? {
        if entry.map_err(unreadable)?.file_name() != "config.json" {
            return Err(ModelCarError::Format);
        }
    }
    Ok(())
}

/// Reject relative paths, traversals and linked directories at any ancestor.
fn check_directory_path(directory: &Path) -> Result<(), ModelCarError> {
    if !directory.is_absolute() || directory.components().any(|part| part == Component::ParentDir) {
        return Err(ModelCarError::Format);
    }
    let mut ancestor = PathBuf::new();
    for part in directory.components() {
        ancestor.push(part.as_os_str());
        if matches!(part, Component::Prefix(_)) {
            continue;
        }
        // Rebuild each path component without a trailing slash or dot, either
        // of which could make symlink_metadata follow the final directory link.
        let meta = fs::symlink_metadata(&ancestor).map_err(|error| match error.kind() {
            io::ErrorKind::NotFound => ModelCarError::Missing,
            _ => ModelCarError::Partial,
        })?;
        if !meta.is_dir() {
            return Err(ModelCarError::Format);
        }
    }
    Ok(())
}

/// Open only a regular, unlinked file in the already validated immutable tree.
fn open_file(path: &Path) -> Result<File, ModelCarError> {
    let meta = fs::symlink_metadata(path).map_err(unreadable)?;
    if !meta.is_file() {
        return Err(ModelCarError::Format);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if meta.nlink() != 1 {
            return Err(ModelCarError::Format);
        }
    }
    File::open(path).map_err(unreadable)
}

/// Redact filesystem errors before they can reach a build log.
fn unreadable(_error: io::Error) -> ModelCarError {
    ModelCarError::Partial
}

/// Extract the lowercase SHA-256 hex encoding from a prefixed digest.
fn digest_hex(pin: &str) -> Result<&str, ModelCarError> {
    pin.strip_prefix("sha256:")
        .filter(|value| lower_hex(value, 64))
        .ok_or(ModelCarError::Digest)
}

/// Check a configured SHA-256 pin without accessing the filesystem.
pub(crate) fn validate_sha256_pin(pin: &str) -> Result<(), ModelCarError> {
    digest_hex(pin).map(|_| ())
}

/// Accept a fixed-width ASCII lowercase hexadecimal identity.
fn lower_hex(value: &str, len: usize) -> bool {
    value.len() == len && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Fail verification before doing further work or returning a verified result.
fn check_budget(deadline: Instant, cancel: &CancellationToken) -> Result<(), ModelCarError> {
    if cancel.is_cancelled() {
        return Err(ModelCarError::Cancelled);
    }
    if Instant::now() >= deadline {
        return Err(ModelCarError::Timeout);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
