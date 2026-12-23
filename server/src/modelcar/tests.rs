// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

#![expect(clippy::expect_used, reason = "test fixtures and assertions")]

use std::time::Duration;

use serde_json::{Value, json};

use super::*;

/// SHA-256 of three bytes, independently checked with `sha256sum`.
const ABC: &str = "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

#[test]
fn modelcar_validation_reads_the_exact_manifest_and_payload() {
    let fixture = Fixture::new();
    let manifest = fixture.verify().expect("verify fixture");
    assert_eq!(manifest.classifier(), &policy());
    assert_eq!(manifest.implementation_revision(), "b".repeat(40));
    assert_eq!(
        fixture.verify_pin(ABC).expect_err("wrong manifest pin"),
        ModelCarError::Checksum
    );
    assert_eq!(
        fixture.verify_pin("sha256:INVALID").expect_err("invalid pin"),
        ModelCarError::Digest
    );

    for file in PAYLOAD {
        let path = fixture.directory.path().join(file);
        fs::write(&path, b"abd").expect("corrupt file in place");
        assert_eq!(fixture.error(), ModelCarError::Checksum, "{file}");
        fs::write(&path, b"ab").expect("truncate file");
        assert_eq!(fixture.error(), ModelCarError::Partial, "{file}");
        fs::write(&path, b"abcd").expect("extend file");
        assert_eq!(fixture.error(), ModelCarError::Format, "{file}");
        fs::remove_file(&path).expect("omit file");
        assert_eq!(fixture.error(), ModelCarError::Partial, "{file}");
        fs::write(path, b"abc").expect("restore file");
    }
}

#[test]
fn modelcar_validation_rejects_extra_inputs_and_links() {
    let fixture = Fixture::new();
    for extra in ["extra.json", "1_Pooling/extra.json", ".hidden", MANIFEST_NAME] {
        let path = fixture.directory.path().join(extra);
        fs::write(&path, b"abc").expect("create extra file");
        assert_eq!(fixture.error(), ModelCarError::Format, "{extra}");
        fs::remove_file(path).expect("remove extra file");
    }
    let config = fixture.directory.path().join("config.json");
    fs::remove_file(&config).expect("remove regular file");
    fs::create_dir(&config).expect("replace file with directory");
    assert_eq!(fixture.error(), ModelCarError::Format);
}

#[cfg(unix)]
#[test]
fn modelcar_validation_rejects_linked_files_and_parent_directories() {
    let fixture = Fixture::new();
    let elsewhere = tempfile::tempdir().expect("external directory");
    let config = fixture.directory.path().join("config.json");
    let external_file = elsewhere.path().join("config.json");
    fs::rename(&config, &external_file).expect("move fixture outside the tree");
    std::os::unix::fs::symlink(&external_file, &config).expect("link external file");
    assert_eq!(fixture.error(), ModelCarError::Format);
    fs::remove_file(&config).expect("remove symlink");
    fs::hard_link(&external_file, &config).expect("hardlink external file");
    assert_eq!(fixture.error(), ModelCarError::Format);
    fs::remove_file(&config).expect("remove hard link");
    fs::rename(external_file, config).expect("restore regular file");

    let intermediate = elsewhere.path().join("linked");
    std::os::unix::fs::symlink(fixture.directory.path(), &intermediate).expect("link external directory");
    for path in [intermediate.join("1_Pooling"), intermediate.join(".")] {
        let error = ModelCarManifest::verify(
            &path,
            &ManifestPin {
                path: &fixture.manifest_path(),
                sha256: &fixture.pin(),
            },
            &policy(),
            deadline(),
            &CancellationToken::new(),
        )
        .expect_err("reject linked parent and root directories");
        assert_eq!(error, ModelCarError::Format);
    }
}

#[test]
#[expect(clippy::too_many_lines, reason = "table of v1 schema, policy and bounds regressions")]
fn modelcar_validation_checks_strict_schema_limits_and_policy() {
    let fixture = Fixture::new();
    let baseline = delivery();
    for (pointer, value, error) in [
        ("/schema_version", json!(2), ModelCarError::Format),
        ("/max_payload_bytes", json!(14), ModelCarError::Format),
        ("/max_payload_bytes", json!(PAYLOAD_LIMIT + 1), ModelCarError::Format),
        ("/implementation_revision", json!("not-a-pin"), ModelCarError::Format),
        ("/expected_digest", json!("sha256:123"), ModelCarError::Digest),
        ("/files/0/bytes", json!(u64::MAX), ModelCarError::Format),
        ("/files/0/path", json!("../model.safetensors"), ModelCarError::Format),
        ("/files/0/path", json!("tokenizer.json"), ModelCarError::Format),
        ("/files/0/sha256", json!("sha256:abcdef"), ModelCarError::Digest),
        ("/classifier/classifier_id", json!("  "), ModelCarError::Format),
        (
            "/classifier/classifier_id",
            json!("different"),
            ModelCarError::PolicyMismatch,
        ),
        (
            "/classifier/model_revision",
            json!("different"),
            ModelCarError::PolicyMismatch,
        ),
        (
            "/classifier/tokenizer_revision",
            json!("different"),
            ModelCarError::PolicyMismatch,
        ),
        (
            "/classifier/taxonomy_revision",
            json!("different"),
            ModelCarError::PolicyMismatch,
        ),
        (
            "/classifier/score_semantics",
            json!("different"),
            ModelCarError::PolicyMismatch,
        ),
    ] {
        let mut manifest = baseline.clone();
        *manifest.pointer_mut(pointer).expect("fixture field present") = value;
        fixture.write_manifest(manifest.to_string());
        assert_eq!(fixture.error(), error, "{pointer}");
    }
    let rest = baseline.to_string();
    let rest = rest.strip_prefix('{').expect("JSON object");
    fixture.write_manifest(format!(r#"{{"schema_version":1,{rest}"#));
    assert_eq!(fixture.error(), ModelCarError::Format);
    fixture.write_manifest(format!(r#"{{"unknown":"marker",{rest}"#));
    let error = fixture.error();
    assert_eq!(error, ModelCarError::Format);
    assert!(!error.to_string().contains("marker"));
    fixture.write_manifest(" ".repeat(MANIFEST_LIMIT + 1));
    assert_eq!(fixture.error(), ModelCarError::Format);
}

#[test]
fn modelcar_validation_checks_budget_before_file_access() {
    let root = tempfile::tempdir().expect("fixture directory");
    let missing = root.path().join("missing");
    let cancel = CancellationToken::new();
    let manifest_path = root.path().join(MANIFEST_NAME);
    let pin = ManifestPin {
        path: &manifest_path,
        sha256: ABC,
    };
    assert_eq!(
        ModelCarManifest::verify(&missing, &pin, &policy(), Instant::now(), &cancel).expect_err("expired"),
        ModelCarError::Timeout,
    );
    assert_eq!(
        ModelCarManifest::verify(&missing, &pin, &policy(), deadline(), &cancel).expect_err("no model directory"),
        ModelCarError::Missing,
    );
    cancel.cancel();
    assert_eq!(
        ModelCarManifest::verify(&missing, &pin, &policy(), deadline(), &cancel).expect_err("cancelled"),
        ModelCarError::Cancelled,
    );
}

/// Controlled local publisher fixture containing no model weights.
struct Fixture {
    /// Root of the mounted tree.
    directory: tempfile::TempDir,
    /// Operator-provided release files, outside the `ModelCar` payload.
    release: tempfile::TempDir,
}

impl Fixture {
    /// Write the complete allowed tree with independently known contents.
    fn new() -> Self {
        let directory = tempfile::tempdir().expect("fixture directory");
        fs::create_dir(directory.path().join("1_Pooling")).expect("pooling directory");
        for file in PAYLOAD {
            fs::write(directory.path().join(file), b"abc").expect("fixture file");
        }
        let release = tempfile::tempdir().expect("release directory");
        let fixture = Self { directory, release };
        fixture.write_manifest(delivery().to_string());
        fixture
    }

    /// Write changed manifest bytes to be pinned by the fixture.
    fn write_manifest(&self, bytes: String) {
        fs::write(self.manifest_path(), bytes).expect("write delivery.json");
    }

    /// Location of the fixture release manifest.
    fn manifest_path(&self) -> PathBuf {
        self.release.path().join(MANIFEST_NAME)
    }

    /// Pin the exact manifest bytes, as release staging would.
    fn pin(&self) -> String {
        let bytes = fs::read(self.manifest_path()).expect("read delivery.json");
        format!("sha256:{}", hex(&Sha256::digest(&bytes)))
    }

    /// Verify the controlled fixture against its current trusted digest.
    fn verify(&self) -> Result<ModelCarManifest, ModelCarError> {
        self.verify_pin(&self.pin())
    }

    /// Verify the controlled fixture using an explicitly supplied digest.
    fn verify_pin(&self, pin: &str) -> Result<ModelCarManifest, ModelCarError> {
        ModelCarManifest::verify(
            self.directory.path(),
            &ManifestPin {
                path: &self.manifest_path(),
                sha256: pin,
            },
            &policy(),
            deadline(),
            &CancellationToken::new(),
        )
    }

    /// Obtain the bounded reason for a deliberately invalid fixture.
    fn error(&self) -> ModelCarError {
        self.verify().expect_err("invalid ModelCar fixture")
    }
}

#[cfg(unix)]
#[test]
fn modelcar_verifies_manifest_projected_next_to_gateway_config() {
    let fixture = Fixture::new();
    let release = tempfile::tempdir().expect("release directory");
    let real_manifest = release.path().join("pinned-delivery.json");
    let projected = release.path().join(MANIFEST_NAME);
    let pin = fixture.pin();
    fs::rename(fixture.manifest_path(), &real_manifest).expect("stage release manifest independently");
    std::os::unix::fs::symlink(&real_manifest, &projected).expect("emulate a projected ConfigMap key");
    assert!(
        ModelCarManifest::verify(
            fixture.directory.path(),
            &ManifestPin {
                path: &projected,
                sha256: &pin
            },
            &policy(),
            deadline(),
            &CancellationToken::new(),
        )
        .is_ok()
    );
}

/// Independent policy configuration for the fixture.
fn policy() -> ClassifierRevision {
    ClassifierRevision {
        classifier_id: "complexity".to_owned(),
        model_revision: "model-v1".to_owned(),
        tokenizer_revision: "tokenizer-v1".to_owned(),
        taxonomy_revision: "taxonomy-v1".to_owned(),
        score_semantics: "raw-v1".to_owned(),
    }
}

/// The fixture publisher's manifest, independent of policy parsing.
fn delivery() -> Value {
    let files: Vec<_> = PAYLOAD
        .iter()
        .map(|path| json!({"path": path, "bytes": 3, "sha256": ABC}))
        .collect();
    json!({
        "schema_version": 1,
        "classifier": {
            "classifier_id": "complexity", "model_revision": "model-v1", "tokenizer_revision": "tokenizer-v1",
            "taxonomy_revision": "taxonomy-v1", "score_semantics": "raw-v1"
        },
        "implementation_revision": "b".repeat(40),
        "expected_digest": format!("blake3:{}", "c".repeat(64)),
        "max_payload_bytes": 15,
        "files": files,
    })
}

/// Generous test budget for small fixture trees.
fn deadline() -> Instant {
    Instant::now() + Duration::from_secs(10)
}
