// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Coverage-manifest loading and inference fixture discovery.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use serde::Deserialize;

use super::{
    FixtureError, InferenceProtocol, InferenceScenario, ProvenanceKind, WireFixture,
    schema::{LoadedWireFixture, PersistedDocumentLimits, load_persisted_document},
    validate_commit_safe,
};

/// The coverage state of a protocol-transformation feature.
#[derive(Clone, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd)]
#[serde(rename_all = "snake_case")]
pub enum CoverageStatus {
    /// A replay test covers the feature.
    Covered,
    /// A replay test and a live-provider recording cover the feature.
    LiveCovered,
    /// A controlled synthetic backend is the coverage source.
    SyntheticOnly,
    /// Praxis deliberately does not support the feature.
    Unsupported,
    /// A named provider does not support the feature.
    ProviderUnsupported,
}

/// Coverage requirements for one feature in the transformation scope.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoverageFeature {
    /// Stable feature identifier.
    pub id: String,
    /// Transformation scopes whose denominator includes this feature.
    pub scopes: Vec<String>,
    /// The coverage state for this feature.
    pub status: CoverageStatus,
    /// Scenario identifiers that exercise the feature.
    pub scenarios: Vec<String>,
    /// Per-provider coverage requirements.
    #[serde(default)]
    pub providers: BTreeMap<String, ProviderCoverage>,
    /// Required explanation for unsupported entries.
    pub reason: Option<String>,
}

/// Coverage requirements for a particular provider.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderCoverage {
    /// The coverage state for this provider.
    pub status: CoverageStatus,
    /// Required explanation for unsupported entries.
    pub reason: Option<String>,
}

/// Versioned feature-coverage declaration for an inference fixture tree.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoverageManifest {
    /// The coverage-manifest schema version.
    pub version: u32,
    /// Stable transformation-scope identifiers.
    pub scope: Vec<String>,
    /// Features covered by the manifest.
    pub features: Vec<CoverageFeature>,
}

/// A recording discovered from its serialized fixture content.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecordingRef {
    /// Path of the recording fixture.
    pub path: PathBuf,
    /// Stable scenario identity declared by the fixture body.
    pub scenario_id: String,
    /// Inference protocol declared by the fixture body.
    pub protocol: InferenceProtocol,
    /// Provider identity declared by the fixture provenance.
    pub provider: String,
    /// The source category declared by the recording provenance.
    pub provenance_kind: ProvenanceKind,
}

/// One scenario document retained with the path from which it was loaded.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScenarioSnapshot {
    /// Deterministically discovered scenario path.
    pub path: PathBuf,
    /// Strict scenario value loaded exactly once for this snapshot.
    pub scenario: InferenceScenario,
}

/// Aggregate coverage facts for a validated fixture tree.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CoverageReport {
    /// Number of declared features.
    pub features_total: usize,
    /// Number of discovered scenarios.
    pub scenarios_total: usize,
    /// Number of discovered recordings.
    pub recordings_total: usize,
    /// Number of features in each coverage state.
    pub counts_by_status: BTreeMap<CoverageStatus, usize>,
}

/// One coherent recording discovery result with deferred commit-safety state.
struct RecordingDiscovery {
    /// Metadata retained for coverage-graph validation.
    recordings: Vec<RecordingRef>,
    /// First deterministic default-policy failure, if one was found.
    commit_safety_error: Option<FixtureError>,
}

impl CoverageManifest {
    /// Loads a coverage manifest from YAML.
    ///
    /// # Errors
    ///
    /// Returns an error when the bounded document cannot be read or allocated,
    /// strict YAML structure or typed parsing fails, or its schema version is
    /// unsupported.
    pub fn load(path: &Path) -> Result<Self, FixtureError> {
        Self::load_with_limits(path, PersistedDocumentLimits::COVERAGE)
    }

    /// Loads a manifest under explicit testable persisted-document ceilings.
    fn load_with_limits(path: &Path, limits: PersistedDocumentLimits) -> Result<Self, FixtureError> {
        let manifest: Self = load_persisted_document(path, limits)?.value;
        manifest.validate_version()?;
        Ok(manifest)
    }

    /// Verifies that this manifest uses coverage schema version 1.
    ///
    /// # Errors
    ///
    /// Returns [`FixtureError::UnsupportedCoverageManifestVersion`] when the
    /// manifest version is not 1.
    pub fn validate_version(&self) -> Result<(), FixtureError> {
        if self.version == 1 {
            Ok(())
        } else {
            Err(FixtureError::UnsupportedCoverageManifestVersion { version: self.version })
        }
    }
}

/// Discovers YAML scenarios beneath `root/scenarios` by their declared IDs.
///
/// # Errors
///
/// Returns an error when discovery or scenario validation fails.
pub fn discover_scenarios(root: &Path) -> Result<BTreeMap<String, PathBuf>, FixtureError> {
    Ok(discover_scenario_snapshots(root)?
        .into_iter()
        .map(|(id, snapshot)| (id, snapshot.path))
        .collect())
}

/// Discovers and retains each strict-loaded scenario with its source path.
///
/// # Errors
///
/// Returns an error when discovery, scenario validation, or identity indexing
/// fails. Every returned scenario document was loaded exactly once.
pub fn discover_scenario_snapshots(root: &Path) -> Result<BTreeMap<String, ScenarioSnapshot>, FixtureError> {
    discover_scenario_snapshots_with_loader(root, InferenceScenario::load)
}

/// Scenario discovery with an injectable loader for snapshot/read-count tests.
fn discover_scenario_snapshots_with_loader(
    root: &Path,
    mut load_scenario: impl FnMut(&Path) -> Result<InferenceScenario, FixtureError>,
) -> Result<BTreeMap<String, ScenarioSnapshot>, FixtureError> {
    let paths = discover_files(&root.join("scenarios"), &["yaml", "yml"])?;
    let mut scenarios = BTreeMap::new();
    for path in paths {
        let scenario = load_scenario(&path)?;
        if scenario.id.trim().is_empty() {
            return invariant("scenario ID must not be empty");
        }
        let id = scenario.id.clone();
        if scenarios
            .insert(id.clone(), ScenarioSnapshot { path, scenario })
            .is_some()
        {
            return Err(FixtureError::DuplicateScenarioId { id });
        }
    }
    Ok(scenarios)
}

/// Discovers JSON recordings beneath `root/recordings` from fixture content.
///
/// # Errors
///
/// Returns an error when discovery or fixture validation fails.
pub fn discover_recordings(root: &Path) -> Result<Vec<RecordingRef>, FixtureError> {
    let discovery = discover_recordings_with_fixture_loader(root, WireFixture::load_for_commit_check)?;
    if let Some(error) = discovery.commit_safety_error {
        return Err(error);
    }
    Ok(discovery.recordings)
}

/// Strictly loads recordings once while retaining only coverage metadata.
fn discover_recordings_with_fixture_loader(
    root: &Path,
    mut load_fixture: impl FnMut(&Path) -> Result<LoadedWireFixture, FixtureError>,
) -> Result<RecordingDiscovery, FixtureError> {
    let paths = discover_files(&root.join("recordings"), &["json"])?;
    let mut recordings = Vec::with_capacity(paths.len());
    let mut identities = BTreeMap::new();
    let mut commit_safety_error = None;
    for path in paths {
        let loaded = load_fixture(&path)?;
        recordings.push(recording_ref(path, loaded, &mut identities, &mut commit_safety_error)?);
    }
    Ok(RecordingDiscovery {
        recordings,
        commit_safety_error,
    })
}

/// Validates one loaded fixture and moves its coverage metadata into a reference.
fn recording_ref(
    path: PathBuf,
    loaded: LoadedWireFixture,
    identities: &mut BTreeMap<(String, String), PathBuf>,
    commit_safety_error: &mut Option<FixtureError>,
) -> Result<RecordingRef, FixtureError> {
    let fixture = loaded.fixture;
    if commit_safety_error.is_none() {
        *commit_safety_error = validate_commit_safe(&fixture).err().or(loaded.raw_commit_safety_error);
    }
    let identity = (fixture.scenario_id.clone(), fixture.provenance.provider.clone());
    if let Some(first_path) = identities.insert(identity.clone(), path.clone()) {
        return Err(FixtureError::DuplicateRecordingIdentity {
            scenario_id: identity.0,
            provider: identity.1,
            first_path,
            second_path: path,
        });
    }
    Ok(RecordingRef {
        path,
        scenario_id: fixture.scenario_id,
        protocol: fixture.protocol,
        provider: fixture.provenance.provider,
        provenance_kind: fixture.provenance.kind,
    })
}

/// Validates the manifest, scenario graph, and provider recording requirements.
///
/// # Errors
///
/// Returns an error when any coverage invariant is not satisfied.
pub fn check_coverage(root: &Path) -> Result<CoverageReport, FixtureError> {
    check_coverage_with_fixture_loader(root, WireFixture::load_for_commit_check)
}

/// Coverage implementation with an injectable recording loader for read-count tests.
fn check_coverage_with_fixture_loader(
    root: &Path,
    load_fixture: impl FnMut(&Path) -> Result<LoadedWireFixture, FixtureError>,
) -> Result<CoverageReport, FixtureError> {
    check_coverage_with_loaders(root, InferenceScenario::load, load_fixture)
}

/// Coverage implementation with injectable coherent document loaders.
fn check_coverage_with_loaders(
    root: &Path,
    load_scenario: impl FnMut(&Path) -> Result<InferenceScenario, FixtureError>,
    load_fixture: impl FnMut(&Path) -> Result<LoadedWireFixture, FixtureError>,
) -> Result<CoverageReport, FixtureError> {
    let manifest = CoverageManifest::load(&root.join("coverage.yaml"))?;
    validate_manifest_shape(&manifest)?;
    let scenarios = discover_scenario_snapshots_with_loader(root, load_scenario)?;
    let features = index_features(&manifest.features)?;

    validate_scenario_feature_links(&scenarios, &features)?;
    validate_feature_scenario_links(&manifest.features, &scenarios)?;
    let discovery = discover_recordings_with_fixture_loader(root, load_fixture)?;
    validate_recording_scenarios(&discovery.recordings, &scenarios)?;
    validate_feature_recordings(&manifest.features, &discovery.recordings)?;
    if let Some(error) = discovery.commit_safety_error {
        return Err(error);
    }

    Ok(coverage_report(
        &manifest.features,
        scenarios.len(),
        discovery.recordings.len(),
    ))
}

/// Builds a stable lookup table after validating feature metadata and identity.
fn index_features(features: &[CoverageFeature]) -> Result<BTreeMap<&str, &CoverageFeature>, FixtureError> {
    let mut index = BTreeMap::new();
    for feature in features {
        if feature.id.trim().is_empty() {
            return invariant("feature ID must not be empty");
        }
        if feature.scenarios.is_empty() {
            return invariant(&format!(
                "feature `{}` must reference at least one scenario",
                feature.id
            ));
        }
        let mut scenario_ids = BTreeSet::new();
        for scenario_id in &feature.scenarios {
            if scenario_id.trim().is_empty() {
                return invariant(&format!("feature `{}` has an empty scenario ID", feature.id));
            }
            if !scenario_ids.insert(scenario_id) {
                return invariant(&format!("feature `{}` repeats scenario `{scenario_id}`", feature.id));
            }
        }
        if index.insert(feature.id.as_str(), feature).is_some() {
            return Err(FixtureError::DuplicateCoverageFeatureId { id: feature.id.clone() });
        }
        validate_feature_metadata(feature)?;
    }
    Ok(index)
}

/// Verifies links declared from each scenario to a manifest feature.
fn validate_scenario_feature_links(
    scenarios: &BTreeMap<String, ScenarioSnapshot>,
    features: &BTreeMap<&str, &CoverageFeature>,
) -> Result<(), FixtureError> {
    for (scenario_id, snapshot) in scenarios {
        let scenario = &snapshot.scenario;
        if scenario.features.is_empty() {
            return Err(FixtureError::CoverageScenarioWithoutFeatures {
                scenario_id: scenario_id.clone(),
            });
        }
        let mut scenario_features = BTreeSet::new();
        for feature_id in &scenario.features {
            if feature_id.trim().is_empty() {
                return invariant(&format!("scenario `{scenario_id}` has an empty feature ID"));
            }
            if !scenario_features.insert(feature_id) {
                return invariant(&format!("scenario `{scenario_id}` repeats feature `{feature_id}`"));
            }
            let feature = features
                .get(feature_id.as_str())
                .ok_or_else(|| FixtureError::CoverageUnknownFeature {
                    scenario_id: scenario_id.clone(),
                    feature_id: feature_id.clone(),
                })?;
            if !feature.scenarios.iter().any(|id| id == scenario_id) {
                return Err(FixtureError::CoverageOneSidedLink {
                    feature_id: feature.id.clone(),
                    scenario_id: scenario_id.clone(),
                });
            }
        }
    }
    Ok(())
}

/// Verifies links declared from each manifest feature to a scenario.
fn validate_feature_scenario_links(
    features: &[CoverageFeature],
    scenarios: &BTreeMap<String, ScenarioSnapshot>,
) -> Result<(), FixtureError> {
    for feature in features {
        for scenario_id in &feature.scenarios {
            let snapshot = scenarios
                .get(scenario_id)
                .ok_or_else(|| FixtureError::CoverageMissingScenario {
                    feature_id: feature.id.clone(),
                    scenario_id: scenario_id.clone(),
                })?;
            let scenario = &snapshot.scenario;
            if !scenario.features.iter().any(|id| id == &feature.id) {
                return Err(FixtureError::CoverageOneSidedLink {
                    feature_id: feature.id.clone(),
                    scenario_id: scenario_id.clone(),
                });
            }
        }
    }
    Ok(())
}

/// Verifies that every recording declares a discovered scenario.
fn validate_recording_scenarios(
    recordings: &[RecordingRef],
    scenarios: &BTreeMap<String, ScenarioSnapshot>,
) -> Result<(), FixtureError> {
    for recording in recordings {
        let snapshot =
            scenarios
                .get(&recording.scenario_id)
                .ok_or_else(|| FixtureError::CoverageUnknownRecordingScenario {
                    path: recording.path.clone(),
                    scenario_id: recording.scenario_id.clone(),
                })?;
        if recording.protocol != snapshot.scenario.protocol {
            return Err(FixtureError::CoverageRecordingProtocolMismatch {
                path: recording.path.clone(),
                scenario_id: recording.scenario_id.clone(),
            });
        }
    }
    Ok(())
}

/// Verifies that recording provenance satisfies feature-status requirements.
fn validate_feature_recordings(features: &[CoverageFeature], recordings: &[RecordingRef]) -> Result<(), FixtureError> {
    for feature in features {
        validate_recording_requirements(feature, recordings)?;
    }
    Ok(())
}

/// Builds the aggregate count fields exposed after successful validation.
fn coverage_report(features: &[CoverageFeature], scenarios_total: usize, recordings_total: usize) -> CoverageReport {
    let mut counts_by_status = BTreeMap::new();
    for feature in features {
        *counts_by_status.entry(feature.status.clone()).or_insert(0) += 1;
    }
    CoverageReport {
        features_total: features.len(),
        scenarios_total,
        recordings_total,
        counts_by_status,
    }
}

/// Recursively collects files with one of the permitted lower-case extensions.
///
/// Paths are sorted before traversal and symlinks are rejected, so fixture
/// discovery is deterministic and cannot escape the requested fixture tree.
fn discover_files(directory: &Path, extensions: &[&str]) -> Result<Vec<PathBuf>, FixtureError> {
    let metadata = fs::symlink_metadata(directory).map_err(|source| FixtureError::ReadDirectory {
        path: directory.to_path_buf(),
        source,
    })?;
    if metadata.file_type().is_symlink() {
        return Err(FixtureError::FixtureSymlink {
            path: directory.to_path_buf(),
        });
    }
    let mut paths = Vec::new();
    collect_files(directory, extensions, &mut paths)?;
    paths.sort();
    Ok(paths)
}

/// Adds eligible descendants of `directory` to `paths` in deterministic order.
fn collect_files(directory: &Path, extensions: &[&str], paths: &mut Vec<PathBuf>) -> Result<(), FixtureError> {
    let mut entries = fs::read_dir(directory)
        .map_err(|source| FixtureError::ReadDirectory {
            path: directory.to_path_buf(),
            source,
        })?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|source| FixtureError::ReadDirectory {
            path: directory.to_path_buf(),
            source,
        })?;
    entries.sort_by_key(fs::DirEntry::path);
    for entry in entries {
        let path = entry.path();
        let file_type = entry.file_type().map_err(|source| FixtureError::ReadDirectory {
            path: path.clone(),
            source,
        })?;
        if file_type.is_symlink() {
            return Err(FixtureError::FixtureSymlink { path });
        }
        if file_type.is_dir() {
            collect_files(&path, extensions, paths)?;
        } else if file_type.is_file() && has_extension(&path, extensions) {
            paths.push(path);
        }
    }
    Ok(())
}

/// Returns whether `path` has an extension accepted by this discovery pass.
fn has_extension(path: &Path, extensions: &[&str]) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extensions.contains(&extension))
}

/// Checks unsupported-state explanations and provider declarations.
fn validate_feature_metadata(feature: &CoverageFeature) -> Result<(), FixtureError> {
    validate_feature_reason(feature)?;
    validate_provider_unsupported_declaration(feature)?;
    validate_provider_entries(feature)
}

/// Checks whether the feature-level status requires a reviewed reason.
fn validate_feature_reason(feature: &CoverageFeature) -> Result<(), FixtureError> {
    if requires_reason(&feature.status) && !has_reason(feature.reason.as_deref()) {
        return Err(FixtureError::CoverageReasonRequired {
            feature_id: feature.id.clone(),
            status: status_name(&feature.status).to_owned(),
        });
    }
    Ok(())
}

/// Requires provider-unsupported features to name an affected provider.
fn validate_provider_unsupported_declaration(feature: &CoverageFeature) -> Result<(), FixtureError> {
    if feature.status == CoverageStatus::ProviderUnsupported
        && (feature.providers.is_empty()
            || !feature
                .providers
                .values()
                .any(|coverage| coverage.status == CoverageStatus::ProviderUnsupported))
    {
        return invariant(&format!(
            "feature `{}` must name a provider_unsupported provider",
            feature.id
        ));
    }
    Ok(())
}

/// Checks provider names and status-specific provider reasons.
fn validate_provider_entries(feature: &CoverageFeature) -> Result<(), FixtureError> {
    for (provider, coverage) in &feature.providers {
        if provider.trim().is_empty() {
            return invariant(&format!("feature `{}` has an empty provider name", feature.id));
        }
        if requires_reason(&coverage.status) && !has_reason(coverage.reason.as_deref()) {
            return Err(FixtureError::CoverageProviderReasonRequired {
                feature_id: feature.id.clone(),
                provider: provider.clone(),
                status: status_name(&coverage.status).to_owned(),
            });
        }
    }
    Ok(())
}

/// Checks whether recordings provide the evidence required by `feature`.
fn validate_recording_requirements(feature: &CoverageFeature, recordings: &[RecordingRef]) -> Result<(), FixtureError> {
    for scenario_id in &feature.scenarios {
        let evidence = recordings
            .iter()
            .filter(|recording| recording.scenario_id == *scenario_id)
            .collect::<Vec<_>>();
        validate_top_level_evidence(feature, scenario_id, &evidence)?;
        validate_provider_evidence(feature, scenario_id, &evidence)?;
    }
    Ok(())
}

/// Validates non-provider-specific evidence required for one feature scenario.
fn validate_top_level_evidence(
    feature: &CoverageFeature,
    scenario_id: &str,
    evidence: &[&RecordingRef],
) -> Result<(), FixtureError> {
    let synthetic = |recording: &&RecordingRef| recording.provenance_kind == ProvenanceKind::Synthetic;
    let nonsynthetic = |recording: &&RecordingRef| recording.provenance_kind != ProvenanceKind::Synthetic;
    let valid = match feature.status {
        CoverageStatus::Covered => evidence
            .iter()
            .any(|recording| nonsynthetic(recording) && non_synthetic_provider_is_allowed(feature, recording)),
        CoverageStatus::LiveCovered => evidence.iter().any(|recording| {
            recording.provenance_kind == ProvenanceKind::Live
                && feature
                    .providers
                    .get(&recording.provider)
                    .is_some_and(|provider| is_supported(&provider.status))
        }),
        CoverageStatus::SyntheticOnly | CoverageStatus::Unsupported => evidence.iter().any(synthetic),
        CoverageStatus::ProviderUnsupported => evidence.iter().any(|recording| {
            synthetic(recording) || (nonsynthetic(recording) && non_synthetic_provider_is_allowed(feature, recording))
        }),
    };
    if valid {
        Ok(())
    } else {
        invariant(&format!(
            "feature `{}` lacks required {} evidence for scenario `{scenario_id}`",
            feature.id,
            status_name(&feature.status)
        ))
    }
}

/// Validates every provider declaration against evidence for one scenario.
fn validate_provider_evidence(
    feature: &CoverageFeature,
    scenario_id: &str,
    evidence: &[&RecordingRef],
) -> Result<(), FixtureError> {
    for (provider, coverage) in &feature.providers {
        let provider_evidence = evidence
            .iter()
            .filter(|recording| recording.provider == *provider)
            .collect::<Vec<_>>();
        let valid = match coverage.status {
            CoverageStatus::Covered => provider_evidence
                .iter()
                .any(|recording| recording.provenance_kind != ProvenanceKind::Synthetic),
            CoverageStatus::LiveCovered => provider_evidence
                .iter()
                .any(|recording| recording.provenance_kind == ProvenanceKind::Live),
            CoverageStatus::SyntheticOnly => provider_evidence
                .iter()
                .any(|recording| recording.provenance_kind == ProvenanceKind::Synthetic),
            CoverageStatus::Unsupported | CoverageStatus::ProviderUnsupported => !provider_evidence
                .iter()
                .any(|recording| recording.provenance_kind != ProvenanceKind::Synthetic),
        };
        if !valid {
            return invariant(&format!(
                "feature `{}` provider `{provider}` lacks valid {} evidence for scenario `{scenario_id}`",
                feature.id,
                status_name(&coverage.status)
            ));
        }
    }
    Ok(())
}

/// Validates top-level manifest denominator fields before discovery.
fn validate_manifest_shape(manifest: &CoverageManifest) -> Result<(), FixtureError> {
    if manifest.scope.is_empty() || manifest.features.is_empty() {
        return invariant("scope and features must not be empty");
    }
    let mut scope = BTreeSet::new();
    for id in &manifest.scope {
        if id.trim().is_empty() || !scope.insert(id.as_str()) {
            return invariant("scope IDs must be nonempty and unique");
        }
    }
    validate_feature_scope_links(&manifest.features, &scope)
}

/// Validates bidirectional membership between declared scopes and features.
fn validate_feature_scope_links(
    features: &[CoverageFeature],
    declared_scopes: &BTreeSet<&str>,
) -> Result<(), FixtureError> {
    let mut used_scopes = BTreeSet::new();
    for feature in features {
        if feature.scopes.is_empty() {
            return invariant(&format!("feature `{}` must reference at least one scope", feature.id));
        }
        let mut feature_scopes = BTreeSet::new();
        for scope_id in &feature.scopes {
            if scope_id.trim().is_empty() {
                return invariant(&format!("feature `{}` has an empty scope ID", feature.id));
            }
            if !feature_scopes.insert(scope_id.as_str()) {
                return invariant(&format!("feature `{}` repeats scope `{scope_id}`", feature.id));
            }
            if !declared_scopes.contains(scope_id.as_str()) {
                return invariant(&format!(
                    "feature `{}` references undeclared scope `{scope_id}`",
                    feature.id
                ));
            }
            used_scopes.insert(scope_id.as_str());
        }
    }
    if let Some(unused_scope) = declared_scopes.difference(&used_scopes).next() {
        return invariant(&format!("scope `{unused_scope}` is not referenced by any feature"));
    }
    Ok(())
}

/// Returns whether a provider status may satisfy non-synthetic evidence.
fn is_supported(status: &CoverageStatus) -> bool {
    matches!(status, CoverageStatus::Covered | CoverageStatus::LiveCovered)
}

/// Returns whether a non-synthetic recording obeys an optional provider policy.
fn non_synthetic_provider_is_allowed(feature: &CoverageFeature, recording: &RecordingRef) -> bool {
    (feature.status != CoverageStatus::ProviderUnsupported && feature.providers.is_empty())
        || feature
            .providers
            .get(&recording.provider)
            .is_some_and(|provider| is_supported(&provider.status))
}

/// Constructs a typed coverage-invariant failure.
fn invariant<T>(message: &str) -> Result<T, FixtureError> {
    Err(FixtureError::CoverageInvariant {
        message: message.to_owned(),
    })
}

/// Returns whether a status requires a human-reviewed explanation.
fn requires_reason(status: &CoverageStatus) -> bool {
    matches!(
        status,
        CoverageStatus::Unsupported | CoverageStatus::ProviderUnsupported
    )
}

/// Returns whether a reason contains non-whitespace text.
fn has_reason(reason: Option<&str>) -> bool {
    reason.is_some_and(|reason| !reason.trim().is_empty())
}

/// Returns the serialized spelling of a coverage status for diagnostics.
fn status_name(status: &CoverageStatus) -> &'static str {
    match status {
        CoverageStatus::Covered => "covered",
        CoverageStatus::LiveCovered => "live_covered",
        CoverageStatus::SyntheticOnly => "synthetic_only",
        CoverageStatus::Unsupported => "unsupported",
        CoverageStatus::ProviderUnsupported => "provider_unsupported",
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, fs, path::Path};

    use serde_json::json;
    use tempfile::TempDir;

    use super::{
        CoverageManifest, CoverageStatus, check_coverage, check_coverage_with_fixture_loader,
        check_coverage_with_loaders, discover_recordings, discover_scenarios,
    };
    use crate::inference_fixture::{
        BodyKind, FixtureError, InferenceProtocol, InferenceScenario, RecordedBody, WireFixture,
        schema::{DocumentValidationLimits, PersistedDocumentKind, PersistedDocumentLimits},
    };

    #[test]
    fn accepts_valid_bidirectional_feature_and_scenario_links() {
        let root = fixture_root();
        write_manifest(root.path(), "covered", "feature.one", "case/one", "");
        write_scenario(root.path(), "case/one", &["feature.one"]);
        write_recording(root.path(), "one.json", "case/one", "source_a", "imported");

        let report = check_coverage(root.path()).unwrap();

        assert_eq!(report.features_total, 1);
        assert_eq!(report.scenarios_total, 1);
        assert_eq!(report.recordings_total, 1);
        assert_eq!(report.counts_by_status.get(&CoverageStatus::Covered), Some(&1));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "both vacuous coverage document categories are constructed independently"
    )]
    fn coverage_rejects_vacuous_scenario_and_recording_evidence() {
        let recording_root = fixture_root();
        write_manifest(recording_root.path(), "covered", "feature.one", "case/one", "");
        write_scenario(recording_root.path(), "case/one", &["feature.one"]);
        write_recording(recording_root.path(), "one.json", "case/one", "source_a", "imported");
        let recording_path = recording_root.path().join("recordings/one.json");
        let mut recording: serde_json::Value = serde_json::from_slice(&fs::read(&recording_path).unwrap()).unwrap();
        recording["turns"] = json!([]);
        fs::write(&recording_path, serde_json::to_vec_pretty(&recording).unwrap()).unwrap();

        let recording_error = check_coverage(recording_root.path()).unwrap_err();

        let scenario_root = fixture_root();
        write_manifest(scenario_root.path(), "covered", "feature.one", "case/one", "");
        write_scenario(scenario_root.path(), "case/one", &["feature.one"]);
        write_recording(scenario_root.path(), "one.json", "case/one", "source_a", "imported");
        let scenario_path = scenario_root.path().join("scenarios/scenario.yaml");
        let mut scenario: InferenceScenario = serde_yaml::from_slice(&fs::read(&scenario_path).unwrap()).unwrap();
        scenario.turns.clear();
        fs::write(&scenario_path, serde_yaml::to_string(&scenario).unwrap()).unwrap();

        let scenario_error = check_coverage(scenario_root.path()).unwrap_err();

        assert!(matches!(
            recording_error,
            FixtureError::InvalidInferenceTurnCount {
                document: "wire fixture",
                count: 0
            }
        ));
        assert!(matches!(
            scenario_error,
            FixtureError::InvalidInferenceTurnCount {
                document: "inference scenario",
                count: 0
            }
        ));
    }

    #[test]
    fn coverage_check_loads_each_recording_document_once() {
        let root = fixture_root();
        write_manifest(root.path(), "covered", "feature.one", "case/one", "");
        write_scenario(root.path(), "case/one", &["feature.one"]);
        write_recording(root.path(), "one.json", "case/one", "source_a", "imported");
        let mut reads = BTreeMap::new();

        let report = check_coverage_with_fixture_loader(root.path(), |path| {
            *reads.entry(path.to_path_buf()).or_insert(0_usize) += 1;
            WireFixture::load_for_commit_check(path)
        })
        .unwrap();

        assert_eq!(report.recordings_total, 1);
        assert_eq!(reads.len(), 1);
        assert!(reads.values().all(|count| *count == 1));
    }

    #[test]
    fn coverage_check_loads_each_scenario_document_once() {
        let root = fixture_root();
        write_manifest(root.path(), "covered", "feature.one", "case/one", "");
        write_scenario(root.path(), "case/one", &["feature.one"]);
        write_recording(root.path(), "one.json", "case/one", "source_a", "imported");
        let mut reads = BTreeMap::new();

        let report = check_coverage_with_loaders(
            root.path(),
            |path| {
                *reads.entry(path.to_path_buf()).or_insert(0_usize) += 1;
                InferenceScenario::load(path)
            },
            WireFixture::load_for_commit_check,
        )
        .unwrap();

        assert_eq!(report.scenarios_total, 1);
        assert_eq!(reads.len(), 1);
        assert!(reads.values().all(|count| *count == 1));
    }

    #[test]
    fn coverage_check_uses_one_scenario_snapshot_across_both_graph_directions() {
        let root = fixture_root();
        write_manifest(root.path(), "covered", "feature.one", "case/one", "");
        write_scenario(root.path(), "case/one", &["feature.one"]);
        write_recording(root.path(), "one.json", "case/one", "source_a", "imported");
        let mut mutated = false;

        let report = check_coverage_with_loaders(
            root.path(),
            |path| {
                let snapshot = InferenceScenario::load(path)?;
                write_scenario(root.path(), "case/one", &["feature.changed"]);
                mutated = true;
                Ok(snapshot)
            },
            WireFixture::load_for_commit_check,
        )
        .expect("both link directions should consume the retained pre-mutation scenario");

        assert!(mutated);
        assert_eq!(report.scenarios_total, 1);
        let changed = InferenceScenario::load(&root.path().join("scenarios/scenario.yaml")).unwrap();
        assert_eq!(changed.features, ["feature.changed"]);
    }

    #[test]
    fn rejects_duplicate_declared_scenario_ids() {
        let root = fixture_root();
        write_scenario_at(root.path(), "a/first.yaml", "case/one", &["feature.one"]);
        write_scenario_at(root.path(), "z/second.yml", "case/one", &["feature.one"]);

        let error = discover_scenarios(root.path()).unwrap_err();

        assert!(error.to_string().contains("duplicate scenario ID `case/one`"));
    }

    #[test]
    fn rejects_scenario_links_to_unknown_features() {
        let root = fixture_root();
        write_manifest(root.path(), "covered", "feature.one", "case/one", "");
        write_scenario(root.path(), "case/one", &["feature.unknown"]);

        let error = check_coverage(root.path()).unwrap_err();

        assert!(error.to_string().contains("unknown feature `feature.unknown`"));
    }

    #[test]
    fn rejects_feature_links_to_missing_scenarios() {
        let root = fixture_root();
        write_manifest(root.path(), "covered", "feature.one", "case/missing", "");

        let error = check_coverage(root.path()).unwrap_err();

        assert!(error.to_string().contains("missing scenario `case/missing`"));
    }

    #[test]
    fn rejects_empty_reasons_for_unsupported_entries() {
        let root = fixture_root();
        write_manifest(root.path(), "unsupported", "feature.one", "case/one", "reason: '   '");
        write_scenario(root.path(), "case/one", &["feature.one"]);

        let error = check_coverage(root.path()).unwrap_err();

        assert!(error.to_string().contains("requires a nonempty reason"));
    }

    #[test]
    fn rejects_empty_reasons_for_provider_unsupported_entries() {
        let root = fixture_root();
        write_manifest(
            root.path(),
            "covered",
            "feature.one",
            "case/one",
            "providers:\n  source_a:\n    status: provider_unsupported\n    reason: ''",
        );
        write_scenario(root.path(), "case/one", &["feature.one"]);

        let error = check_coverage(root.path()).unwrap_err();

        assert!(
            error
                .to_string()
                .contains("provider `source_a` requires a nonempty reason")
        );
    }

    #[test]
    fn rejects_live_covered_features_without_a_matching_live_provider_recording() {
        let root = fixture_root();
        write_manifest(
            root.path(),
            "live_covered",
            "feature.one",
            "case/one",
            "providers:\n  source_a:\n    status: covered",
        );
        write_scenario(root.path(), "case/one", &["feature.one"]);
        write_recording(root.path(), "other.json", "case/one", "source_b", "live");

        let error = check_coverage(root.path()).unwrap_err();

        assert!(error.to_string().contains("lacks required live_covered evidence"));
    }

    #[test]
    fn rejects_recordings_that_declare_an_unknown_scenario_id() {
        let root = fixture_root();
        write_manifest(root.path(), "covered", "feature.one", "case/one", "");
        write_scenario(root.path(), "case/one", &["feature.one"]);
        write_recording(root.path(), "case-one.json", "case/missing", "source_a", "synthetic");

        let error = check_coverage(root.path()).unwrap_err();

        assert!(error.to_string().contains("declares unknown scenario `case/missing`"));
    }

    #[test]
    fn rejects_recordings_with_a_mismatched_scenario_protocol() {
        // Catches discarding recording protocol metadata before coverage validation.
        let root = fixture_root();
        write_manifest(root.path(), "covered", "feature.one", "case/one", "");
        write_scenario(root.path(), "case/one", &["feature.one"]);
        write_recording(root.path(), "case-one.json", "case/one", "source_a", "imported");
        let recording_path = root.path().join("recordings/case-one.json");
        let mut recording: serde_json::Value = serde_json::from_slice(&fs::read(&recording_path).unwrap()).unwrap();
        recording["protocol"] = json!("openai_responses");
        fs::write(&recording_path, serde_json::to_vec_pretty(&recording).unwrap()).unwrap();

        let error = check_coverage(root.path()).unwrap_err();

        assert!(matches!(
            &error,
            FixtureError::CoverageRecordingProtocolMismatch { path, scenario_id }
                if path == &recording_path && scenario_id == "case/one"
        ));
        let rendered = error.to_string();
        assert!(!rendered.contains("anthropic_messages"));
        assert!(!rendered.contains("openai_responses"));
    }

    #[test]
    fn accepts_a_synthetic_only_feature_with_a_synthetic_recording() {
        let root = fixture_root();
        write_manifest(root.path(), "synthetic_only", "feature.one", "case/one", "");
        write_scenario(root.path(), "case/one", &["feature.one"]);
        write_recording(
            root.path(),
            "any-name.json",
            "case/one",
            "controlled_backend",
            "synthetic",
        );

        let report = check_coverage(root.path()).unwrap();

        assert_eq!(report.recordings_total, 1);
        assert_eq!(report.counts_by_status.get(&CoverageStatus::SyntheticOnly), Some(&1));
    }

    #[test]
    fn discovers_scenarios_and_recordings_in_deterministic_order() {
        let root = fixture_root();
        write_scenario_at(root.path(), "z/late.yaml", "case/z", &["feature.z"]);
        write_scenario_at(root.path(), "a/early.yml", "case/a", &["feature.a"]);
        write_scenario_at(root.path(), "ignored.txt", "case/ignored", &["feature.ignored"]);
        write_recording(root.path(), "z/late.json", "case/z", "source_z", "synthetic");
        write_recording(root.path(), "a/early.json", "case/a", "source_a", "synthetic");
        fs::write(root.path().join("recordings/ignored.yaml"), "not a recording").unwrap();

        let scenarios = discover_scenarios(root.path()).unwrap();
        let recordings = discover_recordings(root.path()).unwrap();

        assert_eq!(scenarios.keys().collect::<Vec<_>>(), vec!["case/a", "case/z"]);
        assert_eq!(
            recordings
                .iter()
                .map(|recording| recording.scenario_id.as_str())
                .collect::<Vec<_>>(),
            vec!["case/a", "case/z"]
        );
    }

    #[test]
    fn rejects_unknown_manifest_fields_and_unsupported_versions() {
        let root = fixture_root();
        fs::write(
            root.path().join("coverage.yaml"),
            "version: 1\nscope: []\nfeatures: []\nextra: rejected\n",
        )
        .unwrap();

        let error = CoverageManifest::load(&root.path().join("coverage.yaml")).unwrap_err();

        assert!(error.to_string().contains("failed to parse YAML fixture"));

        fs::write(
            root.path().join("coverage.yaml"),
            "version: 2\nscope: []\nfeatures: []\n",
        )
        .unwrap();

        let error = CoverageManifest::load(&root.path().join("coverage.yaml")).unwrap_err();

        assert!(error.to_string().contains("unsupported coverage manifest version 2"));

        write_manifest_document(
            root.path(),
            "version: 1\nscope: [messages]\nfeatures:\n  - id: feature.one\n    scopes: [messages]\n    status: covered\n    scenarios: [case/one]\n    providers:\n      source_a:\n        status: covered\n        unexpected: rejected\n",
        );
        let error = CoverageManifest::load(&root.path().join("coverage.yaml")).unwrap_err();
        assert!(error.to_string().contains("failed to parse YAML fixture"));
    }

    #[test]
    fn coverage_manifest_loader_bounds_bytes_and_structure_before_materialization() {
        let root = fixture_root();
        let path = root.path().join("coverage.yaml");
        fs::write(&path, "version: 1\nscope: [messages]\nfeatures: []\n").unwrap();

        let byte_error = CoverageManifest::load_with_limits(
            &path,
            PersistedDocumentLimits {
                max_encoded_bytes: 8,
                validation: DocumentValidationLimits::TEST_PERMISSIVE,
                kind: PersistedDocumentKind::Coverage,
            },
        )
        .unwrap_err();
        assert!(matches!(byte_error, FixtureError::PersistedDocumentTooLarge { .. }));

        let node_error = CoverageManifest::load_with_limits(
            &path,
            PersistedDocumentLimits {
                max_encoded_bytes: 1_000,
                validation: DocumentValidationLimits {
                    max_nodes: 2,
                    ..DocumentValidationLimits::TEST_PERMISSIVE
                },
                kind: PersistedDocumentKind::Coverage,
            },
        )
        .unwrap_err();
        assert!(node_error.to_string().contains("failed to parse YAML fixture"));
    }

    #[test]
    fn coverage_public_loader_rejects_its_dedicated_ceiling_before_allocation() {
        let root = fixture_root();
        let path = root.path().join("coverage.yaml");
        fs::File::create(&path)
            .unwrap()
            .set_len(u64::try_from(super::super::schema::MAX_COVERAGE_DOCUMENT_BYTES).unwrap() + 1)
            .unwrap();

        assert!(matches!(
            CoverageManifest::load(&path),
            Err(FixtureError::PersistedDocumentTooLarge {
                kind: "coverage manifest"
            })
        ));
    }

    #[test]
    fn coverage_manifest_rejects_duplicate_keys_and_multiple_yaml_documents() {
        let root = fixture_root();
        for document in [
            "version: 1\nversion: 1\nscope: []\nfeatures: []\n",
            "version: 1\nscope: []\nfeatures: []\n---\nversion: 1\nscope: []\nfeatures: []\n",
        ] {
            write_manifest_document(root.path(), document);
            assert!(CoverageManifest::load(&root.path().join("coverage.yaml")).is_err());
        }
    }

    #[test]
    fn coverage_manifest_loader_matches_typed_yaml_for_a_local_tagged_status() {
        let root = fixture_root();
        let document = "version: 1\nscope: [messages]\nfeatures:\n  - id: feature.one\n    scopes: [messages]\n    status: !live_covered\n    scenarios: [case/one]\n";
        let expected: CoverageManifest = serde_yaml::from_str(document).unwrap();
        write_manifest_document(root.path(), document);

        let loaded = CoverageManifest::load(&root.path().join("coverage.yaml")).unwrap();

        assert_eq!(loaded.features[0].status, expected.features[0].status);
        assert_eq!(loaded.features[0].status, CoverageStatus::LiveCovered);
    }

    #[test]
    fn coverage_public_loader_matches_typed_yaml_for_local_tagged_mapping_keys() {
        let root = fixture_root();
        let document = "!schema version: 1\n!coverage scope: [messages]\n!inventory features:\n  - !identity id: feature.one\n    scopes: [messages]\n    status: covered\n    scenarios: [case/one]\n";
        let expected: CoverageManifest = serde_yaml::from_str(document).unwrap();
        write_manifest_document(root.path(), document);

        let loaded = CoverageManifest::load(&root.path().join("coverage.yaml")).unwrap();

        assert_eq!(loaded.version, expected.version);
        assert_eq!(loaded.scope, expected.scope);
        assert_eq!(loaded.features[0].id, expected.features[0].id);
        assert_eq!(loaded.features[0].status, expected.features[0].status);
    }

    #[test]
    fn coverage_loader_applies_small_budgets_to_local_tagged_mapping_keys() {
        let root = fixture_root();
        let path = root.path().join("coverage.yaml");
        let ordinary = "version: 1\nscope: [messages]\nfeatures: []\n";
        let document = "!schema version: 1\nscope: [messages]\nfeatures: []\n";
        let expected: CoverageManifest = serde_yaml::from_str(document).unwrap();
        let limits = |max_encoded_bytes| PersistedDocumentLimits {
            max_encoded_bytes,
            validation: DocumentValidationLimits {
                max_container_entries: 4,
                ..DocumentValidationLimits::TEST_PERMISSIVE
            },
            kind: PersistedDocumentKind::Coverage,
        };

        write_manifest_document(root.path(), ordinary);
        CoverageManifest::load_with_limits(&path, limits(ordinary.len())).unwrap();

        write_manifest_document(root.path(), document);
        let loaded = CoverageManifest::load_with_limits(&path, limits(document.len()));

        assert_eq!(expected.version, 1);
        let error = loaded.expect_err("a tagged key wrapper must consume an entry");
        assert!(error.to_string().contains("failed to parse YAML fixture"));
    }

    #[test]
    fn coverage_public_loader_rejects_duplicate_decoded_tagged_mapping_keys() {
        let root = fixture_root();
        for document in [
            "!schema version: 1\nversion: 1\nscope: []\nfeatures: []\n",
            "!first version: 1\n!second version: 1\nscope: []\nfeatures: []\n",
        ] {
            write_manifest_document(root.path(), document);
            assert!(matches!(
                CoverageManifest::load(&root.path().join("coverage.yaml")),
                Err(FixtureError::YamlFixture { .. })
            ));
        }
    }

    /// The committed scenarios, recordings, and manifest remain an exact inventory.
    #[expect(
        clippy::too_many_lines,
        reason = "the test deliberately asserts every committed fixture field"
    )]
    #[expect(
        clippy::cognitive_complexity,
        reason = "the test deliberately asserts the complete committed coverage graph"
    )]
    #[test]
    fn checked_in_inference_scenarios_match_the_recorded_coverage_manifest() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../integration/fixtures/inference");

        let manifest = CoverageManifest::load(&root.join("coverage.yaml")).unwrap();
        let scenarios = discover_scenarios(&root).unwrap();
        let recordings = discover_recordings(&root).unwrap();
        let report = check_coverage(&root).unwrap();

        assert_eq!(
            manifest.scope,
            vec![
                "model_selection",
                "chat_completions_to_bedrock_converse",
                "messages_to_chat_completions",
                "messages_native_passthrough",
                "openai_mcp_connector",
                "responses_agentic_loop",
                "responses_native_passthrough",
                "openai_responses_to_chat_completions",
                "responses_client_tool_compat",
                "openai_chat_completions_to_azureai_chat_completions",
                "openai_chat_completions_to_vertexai_gemini",
                "anthropic_messages_to_vertexai_anthropic",
                "openai_chat_completions_to_anthropic_messages",
            ]
        );
        assert_eq!(
            manifest
                .features
                .iter()
                .filter(|feature| {
                    !matches!(
                        feature.id.as_str(),
                        "responses.chat.response.annotations" | "responses.chat.response.annotations.streaming"
                    )
                })
                .map(|feature| feature.scopes.iter().map(String::as_str).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
            vec![
                vec!["model_selection"],
                vec!["chat_completions_to_bedrock_converse"],
                vec!["chat_completions_to_bedrock_converse"],
                vec!["chat_completions_to_bedrock_converse"],
                vec!["chat_completions_to_bedrock_converse"],
                vec!["chat_completions_to_bedrock_converse"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_native_passthrough"],
                vec!["messages_native_passthrough"],
                vec!["messages_native_passthrough"],
                vec!["messages_native_passthrough"],
                vec!["messages_native_passthrough"],
                vec!["responses_native_passthrough"],
                vec!["responses_native_passthrough"],
                vec!["responses_native_passthrough"],
                vec!["responses_native_passthrough"],
                vec!["responses_native_passthrough"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["responses_agentic_loop", "openai_responses_to_chat_completions"],
                vec!["responses_agentic_loop"],
                vec!["responses_agentic_loop"],
                vec!["responses_agentic_loop"],
                vec!["responses_agentic_loop"],
                vec!["openai_mcp_connector", "responses_agentic_loop"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["responses_client_tool_compat"],
                vec!["responses_client_tool_compat"],
                vec!["responses_client_tool_compat"],
                vec!["responses_client_tool_compat"],
                vec!["responses_client_tool_compat"],
                vec!["responses_client_tool_compat", "openai_responses_to_chat_completions"],
                vec!["responses_client_tool_compat", "openai_responses_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["responses_agentic_loop"],
                vec!["responses_agentic_loop", "openai_responses_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["chat_completions_to_bedrock_converse"],
                vec!["chat_completions_to_bedrock_converse"],
                vec!["chat_completions_to_bedrock_converse"],
                vec!["openai_chat_completions_to_azureai_chat_completions"],
                vec!["openai_chat_completions_to_azureai_chat_completions"],
                vec!["openai_chat_completions_to_azureai_chat_completions"],
                vec!["openai_chat_completions_to_azureai_chat_completions"],
                vec!["openai_chat_completions_to_vertexai_gemini"],
                vec!["openai_chat_completions_to_vertexai_gemini"],
                vec!["openai_chat_completions_to_vertexai_gemini"],
                vec!["chat_completions_to_bedrock_converse"],
                vec!["chat_completions_to_bedrock_converse"],
                vec!["chat_completions_to_bedrock_converse"],
                vec!["messages_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["openai_chat_completions_to_vertexai_gemini"],
                vec!["openai_chat_completions_to_vertexai_gemini"],
                vec!["openai_chat_completions_to_vertexai_gemini"],
                vec!["openai_chat_completions_to_vertexai_gemini"],
                vec!["openai_chat_completions_to_vertexai_gemini"],
                vec!["openai_chat_completions_to_vertexai_gemini"],
                vec!["openai_chat_completions_to_vertexai_gemini"],
                vec!["openai_chat_completions_to_vertexai_gemini"],
                vec!["messages_to_chat_completions"],
                vec!["anthropic_messages_to_vertexai_anthropic"],
                vec!["anthropic_messages_to_vertexai_anthropic"],
                vec!["anthropic_messages_to_vertexai_anthropic"],
                vec!["openai_chat_completions_to_anthropic_messages"],
                vec!["openai_chat_completions_to_anthropic_messages"],
                vec!["openai_chat_completions_to_anthropic_messages"],
                vec!["openai_chat_completions_to_anthropic_messages"],
                vec!["openai_chat_completions_to_anthropic_messages"],
                vec!["openai_chat_completions_to_anthropic_messages"],
                vec!["openai_chat_completions_to_anthropic_messages"],
                vec!["openai_mcp_connector", "responses_native_passthrough"],
                vec!["openai_chat_completions_to_anthropic_messages"],
                vec!["openai_responses_to_chat_completions"],
                vec!["openai_chat_completions_to_anthropic_messages"],
                vec!["openai_chat_completions_to_anthropic_messages"],
                vec!["openai_responses_to_chat_completions"],
                vec!["responses_native_passthrough"],
                vec!["responses_agentic_loop"],
                vec!["messages_to_chat_completions"],
                vec!["responses_native_passthrough"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["messages_to_chat_completions"],
                vec!["openai_chat_completions_to_anthropic_messages"],
                vec!["messages_to_chat_completions"],
                vec!["openai_responses_to_chat_completions"],
                vec!["responses_native_passthrough"],
            ]
        );
        assert_eq!(
            manifest
                .features
                .iter()
                .filter(|feature| {
                    !matches!(
                        feature.id.as_str(),
                        "responses.chat.response.annotations" | "responses.chat.response.annotations.streaming"
                    )
                })
                .map(|feature| feature.status.clone())
                .collect::<Vec<_>>(),
            vec![
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::LiveCovered,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::LiveCovered,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::LiveCovered,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::LiveCovered,
                CoverageStatus::LiveCovered,
                CoverageStatus::LiveCovered,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::LiveCovered,
                CoverageStatus::LiveCovered,
                CoverageStatus::LiveCovered,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::LiveCovered,
                CoverageStatus::LiveCovered,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::LiveCovered,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::LiveCovered,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
                CoverageStatus::SyntheticOnly,
            ]
        );
        assert_eq!(
            report.features_total,
            manifest.features.len(),
            "manifest feature inventory count"
        );
        assert_eq!(
            report.scenarios_total,
            scenarios.len(),
            "manifest scenario inventory count"
        );
        assert_eq!(
            report.recordings_total,
            recordings.len(),
            "manifest recording inventory count"
        );
        assert_eq!(
            scenarios
                .keys()
                .filter(|id| {
                    !matches!(
                        id.as_str(),
                        "responses/chat-url-citations" | "responses/chat-url-citations-stream"
                    )
                })
                .collect::<Vec<_>>(),
            vec![
                "azure/annotation-stream",
                "azure/annotation-stream-preserved",
                "azure/error-status-event-stream",
                "azure/request-preservation",
                "bedrock/basic-nonstream",
                "bedrock/cached-usage",
                "messages/basic-nonstream",
                "messages/basic-stream",
                "messages/cache-write-usage",
                "messages/degrade-features",
                "messages/empty-string-tool-arguments",
                "messages/first-chunk-usage-stream",
                "messages/image-input",
                "messages/image-text-only",
                "messages/invalid-tool-id",
                "messages/leading-bom-stream",
                "messages/malformed-success",
                "messages/malformed-tool-arguments",
                "messages/mcp-model-tool-stream",
                "messages/model-provider-map",
                "messages/named-tool-stop-stream",
                "messages/native-basic-nonstream",
                "messages/native-basic-stream",
                "messages/native-count-tokens",
                "messages/native-tool-use",
                "messages/provider-parameter-passthrough",
                "messages/replay-unsigned-thinking",
                "messages/stop-sequence-nonstream",
                "messages/stop-sequence-stream",
                "messages/tool-input-presence",
                "messages/tool-result-error",
                "messages/tool-result-image",
                "messages/tool-result-trailing-content",
                "messages/typed-server-tools",
                "messages/unrepresentable-parameters",
                "messages/upstream-error",
                "messages/upstream-error-midstream",
                "messages/upstream-error-stream",
                "messages/upstream-error-unknown-type",
                "openai_legacy/anthropic-json-sse-error",
                "openai_legacy/anthropic-version-sampling",
                "responses/agentic-deferred-mcp-connectors",
                "responses/agentic-parallel-tool-calls",
                "responses/agentic-status-less-function-call",
                "responses/background-unsupported",
                "responses/budget-overflow-streaming",
                "responses/chat-basic-nonstream",
                "responses/chat-basic-stream",
                "responses/chat-file-search",
                "responses/chat-file-search-null-filters",
                "responses/chat-logprob-bytes",
                "responses/chat-malformed-compaction",
                "responses/chat-multi-choice-nonstream",
                "responses/chat-null-tool-choice",
                "responses/chat-nullable-function-tools",
                "responses/chat-orphan-tool-output",
                "responses/chat-reasoning-disabled",
                "responses/chat-reasoning-nonstream",
                "responses/chat-reasoning-replay",
                "responses/chat-reasoning-stream",
                "responses/chat-reasoning-stream-late",
                "responses/chat-reasoning-stream-late-tool",
                "responses/chat-reasoning-stream-malformed",
                "responses/chat-service-tier-stream",
                "responses/chat-structured-output-with-tools",
                "responses/chat-tool-cache-breakpoints",
                "responses/chat-tool-echo",
                "responses/chat-tool-text-output",
                "responses/chat-unrepresentable-parameters",
                "responses/chat-web-search",
                "responses/chat-web-search-interrupted",
                "responses/chat-web-search-interrupted-stream",
                "responses/chat-web-search-stream",
                "responses/client-tool-compat",
                "responses/client-tool-compat-apply-patch-grammar",
                "responses/client-tool-compat-chat",
                "responses/client-tool-compat-chat-stream",
                "responses/client-tool-compat-mcp-namespace",
                "responses/client-tool-compat-stream",
                "responses/client-tool-compat-stream-shell-order",
                "responses/invalid-stream-event-type",
                "responses/irr-terminal-streaming",
                "responses/mcp-request-preservation",
                "responses/mcp-structured-result-projection",
                "responses/mcp-tool-admission-untrusted-direct",
                "responses/native-basic-nonstream",
                "responses/native-basic-stream",
                "responses/native-continuation",
                "responses/native-continuation-stream",
                "responses/native-tool-call",
                "responses/object-document-input",
                "responses/resolved-function-file-input",
                "responses/responses-to-chat-completions-reasoning-agentic",
                "routing/respect-client",
                "vertex/anthropic-wire-translation",
                "vertex/bounded-stream-limits",
                "vertex/cached-usage",
                "vertex/fallback-response-id",
                "vertex/invalid-content",
                "vertex/json-schema-wire-fields",
                "vertex/no-argument-tool-call",
                "vertex/thought-usage",
            ]
        );
        assert_eq!(manifest.version, 1);

        let annotations_feature = manifest
            .features
            .iter()
            .find(|feature| feature.id == "responses.chat.response.annotations")
            .unwrap();
        assert_eq!(annotations_feature.scopes, ["openai_responses_to_chat_completions"]);
        assert_eq!(annotations_feature.status, CoverageStatus::SyntheticOnly);
        assert_eq!(
            annotations_feature.scenarios,
            ["responses/chat-url-citations", "responses/chat-url-citations-stream"]
        );
        assert_eq!(
            annotations_feature.providers["synthetic"].status,
            CoverageStatus::SyntheticOnly
        );
        let annotations_scenario =
            InferenceScenario::load(&root.join("scenarios/responses/chat-url-citations.yaml")).unwrap();
        assert_eq!(annotations_scenario.features, ["responses.chat.response.annotations"]);
        assert_eq!(annotations_scenario.turns.len(), 2);
        let annotations_recording =
            WireFixture::load(&root.join("recordings/synthetic/responses/chat-url-citations.json")).unwrap();
        assert_eq!(annotations_recording.scenario_id, "responses/chat-url-citations");
        assert_eq!(annotations_recording.turns.len(), 2);

        let streaming_annotations_feature = manifest
            .features
            .iter()
            .find(|feature| feature.id == "responses.chat.response.annotations.streaming")
            .unwrap();
        assert_eq!(
            streaming_annotations_feature.scopes,
            ["openai_responses_to_chat_completions"]
        );
        assert_eq!(streaming_annotations_feature.status, CoverageStatus::SyntheticOnly);
        assert_eq!(
            streaming_annotations_feature.scenarios,
            ["responses/chat-url-citations-stream"]
        );
        let streaming_annotations_scenario =
            InferenceScenario::load(&root.join("scenarios/responses/chat-url-citations-stream.yaml")).unwrap();
        assert_eq!(
            streaming_annotations_scenario.features,
            [
                "responses.chat.response.annotations",
                "responses.chat.response.annotations.streaming"
            ]
        );
        assert_eq!(streaming_annotations_scenario.turns.len(), 1);
        let streaming_annotations_recording =
            WireFixture::load(&root.join("recordings/synthetic/responses/chat-url-citations-stream.json")).unwrap();
        assert_eq!(
            streaming_annotations_recording.scenario_id,
            "responses/chat-url-citations-stream"
        );
        assert_eq!(streaming_annotations_recording.turns.len(), 1);

        assert_eq!(
            manifest
                .features
                .iter()
                .filter(|feature| {
                    !matches!(
                        feature.id.as_str(),
                        "responses.chat.response.annotations" | "responses.chat.response.annotations.streaming"
                    )
                })
                .map(|feature| (&feature.id, &feature.scenarios))
                .collect::<Vec<_>>(),
            vec![
                (
                    &"model_selection.respect_client".to_owned(),
                    &vec!["routing/respect-client".to_owned()]
                ),
                (
                    &"bedrock.converse.request.text".to_owned(),
                    &vec!["bedrock/basic-nonstream".to_owned()]
                ),
                (
                    &"bedrock.converse.response.text".to_owned(),
                    &vec!["bedrock/basic-nonstream".to_owned()]
                ),
                (
                    &"bedrock.converse.response.reasoning".to_owned(),
                    &vec!["bedrock/basic-nonstream".to_owned()]
                ),
                (
                    &"bedrock.converse.response.cached_usage".to_owned(),
                    &vec!["bedrock/cached-usage".to_owned()]
                ),
                (
                    &"bedrock.converse.streaming.reasoning".to_owned(),
                    &vec!["bedrock/basic-nonstream".to_owned()]
                ),
                (
                    &"messages.request.minimal".to_owned(),
                    &vec![
                        "messages/basic-nonstream".to_owned(),
                        "messages/basic-stream".to_owned(),
                    ]
                ),
                (
                    &"messages.request.client_tool_ownership".to_owned(),
                    &vec!["messages/typed-server-tools".to_owned()]
                ),
                (
                    &"messages.request.tool_input_presence".to_owned(),
                    &vec!["messages/tool-input-presence".to_owned()]
                ),
                (
                    &"messages.request.tool_result_error".to_owned(),
                    &vec!["messages/tool-result-error".to_owned()]
                ),
                (
                    &"messages.request.tool_result_content_ordering".to_owned(),
                    &vec!["messages/tool-result-trailing-content".to_owned()]
                ),
                (
                    &"messages.response.text".to_owned(),
                    &vec![
                        "messages/basic-nonstream".to_owned(),
                        "messages/basic-stream".to_owned(),
                    ]
                ),
                (
                    &"messages.response.malformed_tool_arguments".to_owned(),
                    &vec!["messages/malformed-tool-arguments".to_owned()]
                ),
                (
                    &"messages.response.empty_string_tool_arguments".to_owned(),
                    &vec!["messages/empty-string-tool-arguments".to_owned()]
                ),
                (
                    &"messages.response.invalid_tool_id".to_owned(),
                    &vec!["messages/invalid-tool-id".to_owned()]
                ),
                (
                    &"messages.mcp.streaming_model_tool_round".to_owned(),
                    &vec!["messages/mcp-model-tool-stream".to_owned()]
                ),
                (
                    &"messages.response.streaming_tool_use_stop".to_owned(),
                    &vec!["messages/named-tool-stop-stream".to_owned()]
                ),
                (
                    &"messages.streaming.usage".to_owned(),
                    &vec!["messages/basic-stream".to_owned()]
                ),
                (
                    &"messages.streaming.usage_first_chunk".to_owned(),
                    &vec!["messages/first-chunk-usage-stream".to_owned()]
                ),
                (
                    &"messages.streaming.leading_bom".to_owned(),
                    &vec!["messages/leading-bom-stream".to_owned()]
                ),
                (
                    &"messages.error.upstream".to_owned(),
                    &vec![
                        "messages/upstream-error".to_owned(),
                        "messages/upstream-error-unknown-type".to_owned(),
                    ]
                ),
                (
                    &"messages.error.malformed_success".to_owned(),
                    &vec!["messages/malformed-success".to_owned()]
                ),
                (
                    &"messages.request.provider_parameter_passthrough".to_owned(),
                    &vec!["messages/provider-parameter-passthrough".to_owned()]
                ),
                (
                    &"messages.request.system_history".to_owned(),
                    &vec!["messages/provider-parameter-passthrough".to_owned()]
                ),
                (
                    &"messages.request.unrepresentable_parameters".to_owned(),
                    &vec!["messages/unrepresentable-parameters".to_owned()]
                ),
                (
                    &"messages.request.degrade_prompt_caching".to_owned(),
                    &vec!["messages/degrade-features".to_owned()]
                ),
                (
                    &"messages.request.degrade_extended_thinking".to_owned(),
                    &vec!["messages/degrade-features".to_owned()]
                ),
                (
                    &"messages.response.cache_usage".to_owned(),
                    &vec!["messages/cache-write-usage".to_owned()]
                ),
                (
                    &"messages.request.replay_unsigned_thinking".to_owned(),
                    &vec!["messages/replay-unsigned-thinking".to_owned()]
                ),
                (
                    &"messages.native.request".to_owned(),
                    &vec![
                        "messages/native-basic-nonstream".to_owned(),
                        "messages/native-basic-stream".to_owned(),
                        "messages/native-tool-use".to_owned(),
                    ]
                ),
                (
                    &"messages.native.response.text".to_owned(),
                    &vec![
                        "messages/native-basic-nonstream".to_owned(),
                        "messages/native-basic-stream".to_owned(),
                    ]
                ),
                (
                    &"messages.native.tool_use".to_owned(),
                    &vec!["messages/native-tool-use".to_owned()]
                ),
                (
                    &"messages.native.count_tokens".to_owned(),
                    &vec!["messages/native-count-tokens".to_owned()]
                ),
                (
                    &"messages.model_provider.request_target".to_owned(),
                    &vec!["messages/model-provider-map".to_owned()]
                ),
                (
                    &"responses.native.request".to_owned(),
                    &vec![
                        "responses/native-basic-nonstream".to_owned(),
                        "responses/native-basic-stream".to_owned(),
                        "responses/native-tool-call".to_owned(),
                    ]
                ),
                (
                    &"responses.native.response.text".to_owned(),
                    &vec![
                        "responses/native-basic-nonstream".to_owned(),
                        "responses/native-basic-stream".to_owned(),
                    ]
                ),
                (
                    &"responses.native.tool_call".to_owned(),
                    &vec!["responses/native-tool-call".to_owned()]
                ),
                (
                    &"responses.request.background_unsupported".to_owned(),
                    &vec!["responses/background-unsupported".to_owned()]
                ),
                (
                    &"responses.native.continuation".to_owned(),
                    &vec![
                        "responses/native-continuation".to_owned(),
                        "responses/native-continuation-stream".to_owned(),
                    ]
                ),
                (
                    &"responses.chat.request".to_owned(),
                    &vec![
                        "responses/chat-basic-nonstream".to_owned(),
                        "responses/chat-basic-stream".to_owned(),
                    ]
                ),
                (
                    &"responses.chat.request.include_logprobs".to_owned(),
                    &vec![
                        "responses/chat-basic-nonstream".to_owned(),
                        "responses/chat-basic-stream".to_owned()
                    ]
                ),
                (
                    &"responses.chat.tools.nullable_fields".to_owned(),
                    &vec!["responses/chat-nullable-function-tools".to_owned()]
                ),
                (
                    &"responses.chat.shared_controls".to_owned(),
                    &vec!["responses/chat-basic-nonstream".to_owned()]
                ),
                (
                    &"responses.chat.text_format_defaults".to_owned(),
                    &vec!["responses/chat-basic-nonstream".to_owned()]
                ),
                (
                    &"responses.chat.response.text".to_owned(),
                    &vec![
                        "responses/chat-basic-nonstream".to_owned(),
                        "responses/chat-basic-stream".to_owned(),
                    ]
                ),
                (
                    &"responses.chat.usage.missing_total".to_owned(),
                    &vec![
                        "responses/chat-basic-nonstream".to_owned(),
                        "responses/chat-basic-stream".to_owned(),
                    ]
                ),
                (
                    &"responses.chat.logprob_bytes".to_owned(),
                    &vec!["responses/chat-logprob-bytes".to_owned()]
                ),
                (
                    &"responses.chat.multi_choice_rejected".to_owned(),
                    &vec!["responses/chat-multi-choice-nonstream".to_owned()]
                ),
                (
                    &"responses.chat.service_tier".to_owned(),
                    &vec!["responses/chat-service-tier-stream".to_owned()]
                ),
                (
                    &"responses.chat.web_search".to_owned(),
                    &vec![
                        "responses/chat-web-search".to_owned(),
                        "responses/chat-web-search-stream".to_owned(),
                    ]
                ),
                (
                    &"responses.chat.file_search".to_owned(),
                    &vec!["responses/chat-file-search".to_owned()]
                ),
                (
                    &"responses.file_search.nullable_filters".to_owned(),
                    &vec!["responses/chat-file-search-null-filters".to_owned()]
                ),
                (
                    &"responses.agentic.parallel_tool_calls".to_owned(),
                    &vec!["responses/agentic-parallel-tool-calls".to_owned()]
                ),
                (
                    &"responses.agentic.status_less_function_call".to_owned(),
                    &vec!["responses/agentic-status-less-function-call".to_owned()]
                ),
                (
                    &"responses.agentic.irr_terminal_streaming".to_owned(),
                    &vec!["responses/irr-terminal-streaming".to_owned()]
                ),
                (
                    &"responses.agentic.committed_stream_budget_overflow".to_owned(),
                    &vec!["responses/budget-overflow-streaming".to_owned()]
                ),
                (
                    &"responses.agentic.deferred_mcp_connectors".to_owned(),
                    &vec!["responses/agentic-deferred-mcp-connectors".to_owned()]
                ),
                (
                    &"responses.chat.continuation".to_owned(),
                    &vec!["responses/chat-basic-nonstream".to_owned()]
                ),
                (
                    &"responses.chat.reasoning.request".to_owned(),
                    &vec!["responses/chat-reasoning-nonstream".to_owned()]
                ),
                (
                    &"responses.chat.reasoning.response".to_owned(),
                    &vec!["responses/chat-reasoning-nonstream".to_owned()]
                ),
                (
                    &"responses.chat.malformed_compaction".to_owned(),
                    &vec!["responses/chat-malformed-compaction".to_owned()]
                ),
                (
                    &"responses.chat.unrepresentable_parameters".to_owned(),
                    &vec!["responses/chat-unrepresentable-parameters".to_owned()]
                ),
                (
                    &"responses.chat.tools.function_echo".to_owned(),
                    &vec!["responses/chat-tool-echo".to_owned()]
                ),
                (
                    &"responses.chat.reasoning.stream".to_owned(),
                    &vec![
                        "responses/chat-reasoning-stream".to_owned(),
                        "responses/chat-reasoning-stream-late".to_owned(),
                        "responses/chat-reasoning-stream-late-tool".to_owned(),
                    ]
                ),
                (
                    &"responses.chat.reasoning.stream_errors".to_owned(),
                    &vec!["responses/chat-reasoning-stream-malformed".to_owned()]
                ),
                (
                    &"responses.chat.tools.text_output".to_owned(),
                    &vec!["responses/chat-tool-text-output".to_owned()]
                ),
                (
                    &"responses.chat.tools.cache_breakpoints".to_owned(),
                    &vec!["responses/chat-tool-cache-breakpoints".to_owned()]
                ),
                (
                    &"responses.chat.null_tool_choice".to_owned(),
                    &vec!["responses/chat-null-tool-choice".to_owned()]
                ),
                (
                    &"responses.chat.auto_tool_choice_without_tools".to_owned(),
                    &vec!["responses/chat-basic-nonstream".to_owned()]
                ),
                (
                    &"responses.chat.reasoning.replay".to_owned(),
                    &vec![
                        "responses/chat-reasoning-replay".to_owned(),
                        "responses/chat-reasoning-disabled".to_owned(),
                    ]
                ),
                (
                    &"responses.chat.reasoning.controls".to_owned(),
                    &vec!["responses/chat-reasoning-replay".to_owned()]
                ),
                (
                    &"responses.chat.structured_output_with_tools".to_owned(),
                    &vec!["responses/chat-structured-output-with-tools".to_owned()]
                ),
                (
                    &"responses.client_tool_compat.lower_restore".to_owned(),
                    &vec!["responses/client-tool-compat".to_owned()]
                ),
                (
                    &"responses.client_tool_compat.apply_patch_grammar".to_owned(),
                    &vec!["responses/client-tool-compat-apply-patch-grammar".to_owned()]
                ),
                (
                    &"responses.client_tool_compat.mcp_namespace_lower_restore".to_owned(),
                    &vec!["responses/client-tool-compat-mcp-namespace".to_owned()]
                ),
                (
                    &"responses.client_tool_compat.stream_restore".to_owned(),
                    &vec!["responses/client-tool-compat-stream".to_owned()]
                ),
                (
                    &"responses.client_tool_compat.stream_opening_order".to_owned(),
                    &vec!["responses/client-tool-compat-stream-shell-order".to_owned()]
                ),
                (
                    &"responses.client_tool_compat.chat_lower_restore".to_owned(),
                    &vec!["responses/client-tool-compat-chat".to_owned()]
                ),
                (
                    &"responses.client_tool_compat.chat_stream_restore".to_owned(),
                    &vec!["responses/client-tool-compat-chat-stream".to_owned()]
                ),
                (
                    &"messages.response.stop_sequence".to_owned(),
                    &vec![
                        "messages/stop-sequence-nonstream".to_owned(),
                        "messages/stop-sequence-stream".to_owned(),
                    ]
                ),
                (
                    &"responses.streaming.invalid_event_type".to_owned(),
                    &vec!["responses/invalid-stream-event-type".to_owned()]
                ),
                (
                    &"responses.chat.reasoning.agentic_replay".to_owned(),
                    &vec!["responses/responses-to-chat-completions-reasoning-agentic".to_owned()]
                ),
                (
                    &"messages.error.upstream_stream".to_owned(),
                    &vec!["messages/upstream-error-stream".to_owned()]
                ),
                (
                    &"bedrock.converse.request.tool_results".to_owned(),
                    &vec!["bedrock/basic-nonstream".to_owned()]
                ),
                (
                    &"bedrock.converse.request.invalid_types".to_owned(),
                    &vec!["bedrock/basic-nonstream".to_owned()]
                ),
                (
                    &"bedrock.converse.streaming.malformed_event".to_owned(),
                    &vec!["bedrock/basic-nonstream".to_owned()]
                ),
                (
                    &"azure.chat.request.preservation".to_owned(),
                    &vec!["azure/request-preservation".to_owned()]
                ),
                (
                    &"azure.chat.response.annotation_stream".to_owned(),
                    &vec!["azure/annotation-stream".to_owned()]
                ),
                (
                    &"azure.chat.response.content_filter_metadata".to_owned(),
                    &vec!["azure/annotation-stream-preserved".to_owned()]
                ),
                (
                    &"azure.chat.response.error_status_event_stream".to_owned(),
                    &vec!["azure/error-status-event-stream".to_owned()]
                ),
                (
                    &"vertex.gemini.request.invalid_content".to_owned(),
                    &vec!["vertex/invalid-content".to_owned()]
                ),
                (
                    &"vertex.gemini.request.strict_json_schema".to_owned(),
                    &vec!["vertex/invalid-content".to_owned()]
                ),
                (
                    &"vertex.gemini.request.json_schema_fields".to_owned(),
                    &vec!["vertex/json-schema-wire-fields".to_owned()]
                ),
                (
                    &"bedrock.converse.request.invalid_content".to_owned(),
                    &vec!["bedrock/basic-nonstream".to_owned()]
                ),
                (
                    &"bedrock.converse.request.unsupported_message_fields".to_owned(),
                    &vec!["bedrock/basic-nonstream".to_owned()]
                ),
                (
                    &"bedrock.converse.request.non_function_tool_call_type".to_owned(),
                    &vec!["bedrock/basic-nonstream".to_owned()]
                ),
                (
                    &"messages.request.untranslatable_content".to_owned(),
                    &vec!["messages/unrepresentable-parameters".to_owned()]
                ),
                (
                    &"responses.chat.invalid_tools".to_owned(),
                    &vec!["responses/chat-unrepresentable-parameters".to_owned()]
                ),
                (
                    &"messages.request.empty_citations".to_owned(),
                    &vec!["messages/provider-parameter-passthrough".to_owned()]
                ),
                (
                    &"vertex.gemini.response.text_metadata".to_owned(),
                    &vec!["vertex/invalid-content".to_owned()]
                ),
                (
                    &"vertex.gemini.response.schema_complete".to_owned(),
                    &vec!["vertex/invalid-content".to_owned()]
                ),
                (
                    &"vertex.gemini.response.fallback_id".to_owned(),
                    &vec!["vertex/fallback-response-id".to_owned()]
                ),
                (
                    &"vertex.gemini.response.cached_usage".to_owned(),
                    &vec!["vertex/cached-usage".to_owned()]
                ),
                (
                    &"vertex.gemini.response.reasoning_usage".to_owned(),
                    &vec!["vertex/thought-usage".to_owned()]
                ),
                (
                    &"vertex.gemini.streaming.candidate_limit".to_owned(),
                    &vec!["vertex/bounded-stream-limits".to_owned()]
                ),
                (
                    &"vertex.gemini.streaming.tool_slot_limit".to_owned(),
                    &vec!["vertex/bounded-stream-limits".to_owned()]
                ),
                (
                    &"vertex.gemini.streaming.no_argument_tool_call".to_owned(),
                    &vec!["vertex/no-argument-tool-call".to_owned()]
                ),
                (
                    &"messages.error.malformed_success_status".to_owned(),
                    &vec!["messages/malformed-success".to_owned()]
                ),
                (
                    &"vertex.anthropic.error.google_envelope".to_owned(),
                    &vec!["vertex/anthropic-wire-translation".to_owned()]
                ),
                (
                    &"vertex.anthropic.streaming.wire_fields".to_owned(),
                    &vec!["vertex/anthropic-wire-translation".to_owned()]
                ),
                (
                    &"vertex.anthropic.request.resolved_target".to_owned(),
                    &vec!["vertex/anthropic-wire-translation".to_owned()]
                ),
                (
                    &"external_model.anthropic.request.text".to_owned(),
                    &vec!["openai_legacy/anthropic-json-sse-error".to_owned()]
                ),
                (
                    &"external_model.anthropic.request.sequential_tools".to_owned(),
                    &vec!["openai_legacy/anthropic-json-sse-error".to_owned()]
                ),
                (
                    &"external_model.anthropic.response.json".to_owned(),
                    &vec!["openai_legacy/anthropic-json-sse-error".to_owned()]
                ),
                (
                    &"external_model.anthropic.response.sse".to_owned(),
                    &vec!["openai_legacy/anthropic-json-sse-error".to_owned()]
                ),
                (
                    &"external_model.anthropic.response.cached_usage".to_owned(),
                    &vec!["openai_legacy/anthropic-json-sse-error".to_owned()]
                ),
                (
                    &"external_model.anthropic.response.context_window".to_owned(),
                    &vec!["openai_legacy/anthropic-json-sse-error".to_owned()]
                ),
                (
                    &"external_model.anthropic.error".to_owned(),
                    &vec!["openai_legacy/anthropic-json-sse-error".to_owned()]
                ),
                (
                    &"responses.native.mcp_admission_untrusted_excluded".to_owned(),
                    &vec!["responses/mcp-tool-admission-untrusted-direct".to_owned()]
                ),
                (
                    &"external_model.anthropic.response.null_cache_usage".to_owned(),
                    &vec!["openai_legacy/anthropic-json-sse-error".to_owned()]
                ),
                (
                    &"responses.chat.tools.orphan_output_projection".to_owned(),
                    &vec!["responses/chat-orphan-tool-output".to_owned()]
                ),
                (
                    &"external_model.anthropic.request.legacy_sampling".to_owned(),
                    &vec!["openai_legacy/anthropic-json-sse-error".to_owned()]
                ),
                (
                    &"external_model.anthropic.request.version_sampling".to_owned(),
                    &vec!["openai_legacy/anthropic-version-sampling".to_owned()]
                ),
                (
                    &"responses.chat.access_programs".to_owned(),
                    &vec![
                        "responses/chat-basic-nonstream".to_owned(),
                        "responses/chat-unrepresentable-parameters".to_owned(),
                    ]
                ),
                (
                    &"responses.request.object_document_input".to_owned(),
                    &vec!["responses/object-document-input".to_owned()]
                ),
                (
                    &"responses.agentic.mcp_rewrite_preservation".to_owned(),
                    &vec!["responses/mcp-request-preservation".to_owned()]
                ),
                (
                    &"messages.request.degrade_mid_conversation_system".to_owned(),
                    &vec!["messages/degrade-features".to_owned()]
                ),
                (
                    &"responses.native.mcp_structured_result_projection".to_owned(),
                    &vec!["responses/mcp-structured-result-projection".to_owned()]
                ),
                (
                    &"messages.request.image_input".to_owned(),
                    &vec!["messages/image-input".to_owned()]
                ),
                (
                    &"messages.request.image_text_only_rejection".to_owned(),
                    &vec!["messages/image-text-only".to_owned()]
                ),
                (
                    &"messages.request.tool_result_image_rejection".to_owned(),
                    &vec!["messages/tool-result-image".to_owned()]
                ),
                (
                    &"external_model.anthropic.request.multiple_choices".to_owned(),
                    &vec!["openai_legacy/anthropic-version-sampling".to_owned()]
                ),
                (
                    &"messages.error.upstream_midstream".to_owned(),
                    &vec!["messages/upstream-error-midstream".to_owned()]
                ),
                (
                    &"responses.chat.web_search_interrupted".to_owned(),
                    &vec![
                        "responses/chat-web-search-interrupted".to_owned(),
                        "responses/chat-web-search-interrupted-stream".to_owned()
                    ]
                ),
                (
                    &"responses.request.resolved_function_file_input".to_owned(),
                    &vec!["responses/resolved-function-file-input".to_owned()]
                ),
            ]
        );
        // Every feature is synthetic-only unless it is listed here by id, so
        // adding a feature does not shift the expectations for the others.
        let non_synthetic_providers = BTreeMap::from([
            (
                "messages.request.minimal",
                vec![
                    ("openai", CoverageStatus::Covered),
                    ("vllm", CoverageStatus::LiveCovered),
                ],
            ),
            (
                "messages.response.text",
                vec![
                    ("openai", CoverageStatus::Covered),
                    ("vllm", CoverageStatus::LiveCovered),
                ],
            ),
            (
                "messages.streaming.usage",
                vec![
                    ("openai", CoverageStatus::LiveCovered),
                    ("vllm", CoverageStatus::LiveCovered),
                ],
            ),
            (
                "messages.native.request",
                vec![("anthropic", CoverageStatus::LiveCovered)],
            ),
            (
                "messages.native.response.text",
                vec![("anthropic", CoverageStatus::LiveCovered)],
            ),
            (
                "messages.native.tool_use",
                vec![("anthropic", CoverageStatus::LiveCovered)],
            ),
            (
                "responses.native.request",
                vec![
                    ("openai", CoverageStatus::LiveCovered),
                    ("vllm", CoverageStatus::LiveCovered),
                ],
            ),
            (
                "responses.native.response.text",
                vec![
                    ("openai", CoverageStatus::LiveCovered),
                    ("vllm", CoverageStatus::LiveCovered),
                ],
            ),
            (
                "responses.native.tool_call",
                vec![
                    ("openai", CoverageStatus::LiveCovered),
                    ("vllm", CoverageStatus::LiveCovered),
                ],
            ),
            (
                "responses.chat.reasoning.request",
                vec![("vllm", CoverageStatus::LiveCovered)],
            ),
            (
                "responses.chat.reasoning.response",
                vec![("vllm", CoverageStatus::LiveCovered)],
            ),
            (
                "messages.response.stop_sequence",
                vec![("vllm", CoverageStatus::LiveCovered)],
            ),
            (
                "responses.chat.reasoning.agentic_replay",
                vec![("vllm", CoverageStatus::LiveCovered)],
            ),
        ]);
        for id in non_synthetic_providers.keys() {
            assert!(
                manifest.features.iter().any(|feature| feature.id == *id),
                "expected provider coverage names unknown feature `{id}`"
            );
        }
        for feature in &manifest.features {
            let expected = non_synthetic_providers
                .get(feature.id.as_str())
                .cloned()
                .unwrap_or_else(|| vec![("synthetic", CoverageStatus::SyntheticOnly)]);
            assert_eq!(
                feature
                    .providers
                    .iter()
                    .map(|(provider, coverage)| (provider.as_str(), coverage.status.clone()))
                    .collect::<Vec<_>>(),
                expected,
                "provider coverage for feature `{}`",
                feature.id
            );
        }
        for feature in &manifest.features {
            let expected_reason = match feature.id.as_str() {
                "responses.chat.web_search_interrupted" => Some(
                    "Controlled truncated arguments with a length terminal on both transports. The SDK tests also exercise the full hosted-search pipeline, content-filter interruptions, empty arguments, and no-dispatch behavior.",
                ),
                "responses.chat.web_search" => Some(
                    "Replay covers the private Chat tool shape. You.com optional result fields are covered by tests/integration/sdk/test_you_web_search.py through buffered and streaming OpenAI and Anthropic proxy loops; independent search callouts are outside the one-exchange replay model.",
                ),
                "responses.file_search.nullable_filters" => Some(
                    "Replay covers acceptance and public echo of nullable file-search filters. Strict local vector-store fan-out in buffered and streaming Responses loops is covered by tests/integration/sdk/openai/test_openai_responses_vllm.py; independent search callouts are outside the one-exchange replay model.",
                ),
                "responses.chat.file_search" => Some(
                    "Replay covers the private Chat tool shape. The OpenAI SDK suite uses controlled native Responses and vector-store backends to check citation cleanup in buffered responses and across streamed annotation, closeout, and terminal events. Independent search callouts are outside the one-exchange replay model.",
                ),
                "model_selection.respect_client" => Some(
                    "This replay covers stock respect-client behavior. Controlled HTTP tests exercise the complexity policy, distinct pool receipts and actual fixed token reservations with synthetic classifier outcomes. The optional native producer has separate real-model, executor-cancellation and joined HTTP example tests, including token and pre-parse raw-body limits, fresh-process Rayon startup rejection/retry, cancellation/expiry at Rayon model boundaries, and independent single-flight follower budgets; those are not provider wire recordings.",
                ),
                "responses.native.request" => Some(
                    "Native request ordering also has controlled local Files API and SDK evidence; independent file callouts are outside the one-exchange replay model.",
                ),
                "responses.native.mcp_structured_result_projection" => Some(
                    "Native-boundary projection evidence only. MCP execution and both output paths are covered through the real proxy by the OpenAI SDK tests; independent MCP callouts are outside the one-exchange replay model.",
                ),
                "messages.mcp.streaming_model_tool_round" => Some(
                    "Wire replay covers the resolved model tool and its streamed arguments. The connector example reuses both sides of the fixture with a local MCP server to verify dispatch, result blocks, and continuation.",
                ),
                "responses.request.resolved_function_file_input" => Some(
                    "Replay covers extraction after file resolution. Metadata filename fallback is covered by tests/integration/tests/suite/examples/openai_doc_extract.rs and tests/integration/sdk/openai/test_openai_responses_vllm.py with local Files API servers; independent file callouts are outside the one-exchange replay model.",
                ),
                _ => None,
            };
            assert_eq!(feature.reason.as_deref(), expected_reason);
            assert!(feature.providers.values().all(|coverage| coverage.reason.is_none()));
        }

        let nonstream = InferenceScenario::load(&root.join("scenarios/messages/basic-nonstream.yaml")).unwrap();
        assert_scenario(
            &nonstream,
            "messages/basic-nonstream",
            "Minimal Anthropic Messages request translated to Chat Completions.",
            &["messages.request.minimal", "messages.response.text"],
            "What is 2+2? Reply with just the number.",
            false,
            BodyKind::Json,
            200,
            &[],
        );
        let stream = InferenceScenario::load(&root.join("scenarios/messages/basic-stream.yaml")).unwrap();
        assert_scenario(
            &stream,
            "messages/basic-stream",
            "Minimal streaming Anthropic Messages request translated to Chat Completions.",
            &[
                "messages.request.minimal",
                "messages.response.text",
                "messages.streaming.usage",
            ],
            "Say hello in one sentence.",
            true,
            BodyKind::Sse,
            200,
            &[
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ],
        );
        let first_chunk_usage =
            InferenceScenario::load(&root.join("scenarios/messages/first-chunk-usage-stream.yaml")).unwrap();
        assert_scenario(
            &first_chunk_usage,
            "messages/first-chunk-usage-stream",
            "Prompt usage carried by the first upstream JSON chunk is reported in message_start; later chunks report through the final message_delta.",
            &["messages.streaming.usage_first_chunk"],
            "Say hello in one sentence.",
            true,
            BodyKind::Sse,
            200,
            &[
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ],
        );
        let leading_bom =
            WireFixture::load(&root.join("recordings/synthetic/messages/leading-bom-stream.json")).unwrap();
        let leading_bom_wire = leading_bom.turns[0].upstream.response.body.render().unwrap();
        assert!(
            leading_bom_wire.starts_with(b"\xef\xbb\xbfdata: "),
            "the fixture must retain the raw opening BOM rather than canonicalize it into SSE frames"
        );
        let error = InferenceScenario::load(&root.join("scenarios/messages/upstream-error.yaml")).unwrap();
        assert_scenario(
            &error,
            "messages/upstream-error",
            "Upstream rate-limit error translated for an Anthropic Messages client.",
            &["messages.error.upstream"],
            "What is 2+2? Reply with just the number.",
            false,
            BodyKind::Json,
            429,
            &[],
        );
        // `messages/upstream-error-stream` is a streaming *request* whose non-2xx
        // round is normalized to a single JSON error, so it has no
        // `content_block_delta` repeatable event and does not fit the streaming
        // branch of `assert_scenario`; the replay test exercises it end to end.
        let malformed_success =
            InferenceScenario::load(&root.join("scenarios/messages/malformed-success.yaml")).unwrap();
        assert_scenario(
            &malformed_success,
            "messages/malformed-success",
            "Malformed Chat Completions success becomes an HTTP 500 Anthropic API error.",
            &[
                "messages.error.malformed_success",
                "messages.error.malformed_success_status",
            ],
            "What is 2+2? Reply with just the number.",
            false,
            BodyKind::Json,
            500,
            &[],
        );
        let malformed_tool_arguments =
            InferenceScenario::load(&root.join("scenarios/messages/malformed-tool-arguments.yaml")).unwrap();
        assert_scenario(
            &malformed_tool_arguments,
            "messages/malformed-tool-arguments",
            "Malformed Chat Completions tool arguments become an HTTP 500 Anthropic API error instead of a fabricated tool_use.",
            &["messages.response.malformed_tool_arguments"],
            "Use the weather tool.",
            false,
            BodyKind::Json,
            500,
            &[],
        );
        let upstream_error_midstream =
            InferenceScenario::load(&root.join("scenarios/messages/upstream-error-midstream.yaml")).unwrap();
        assert_scenario(
            &upstream_error_midstream,
            "messages/upstream-error-midstream",
            "Streaming 200 SSE with partial content, then a terminal in-band upstream error and no message_stop.",
            &["messages.error.upstream_midstream"],
            "What is 2+2? Reply with just the number.",
            true,
            BodyKind::Sse,
            200,
            &["message_start", "content_block_start", "content_block_delta", "error"],
        );

        let native_nonstream =
            InferenceScenario::load(&root.join("scenarios/messages/native-basic-nonstream.yaml")).unwrap();
        let native_stream = InferenceScenario::load(&root.join("scenarios/messages/native-basic-stream.yaml")).unwrap();
        let native_tool = InferenceScenario::load(&root.join("scenarios/messages/native-tool-use.yaml")).unwrap();
        for scenario in [&native_nonstream, &native_stream, &native_tool] {
            assert_eq!(scenario.example_config, "anthropic/messages-protocol.yaml");
            assert_eq!(scenario.upstream_authority, "127.0.0.1:3001");
            assert_eq!(scenario.turns[0].request.path, "/v1/messages");
            assert_eq!(scenario.turns[0].expect.upstream_path, "/v1/messages");
        }
        assert_eq!(native_nonstream.turns[0].expect.client_body_kind, BodyKind::Json);
        assert_eq!(native_tool.turns[0].expect.client_body_kind, BodyKind::Json);
        assert_eq!(native_stream.turns[0].expect.client_body_kind, BodyKind::Sse);
        assert_eq!(native_stream.turns[0].expect.client_sse_interleaved_events, ["ping"]);
        assert_eq!(native_stream.turns[0].expect.upstream_sse_interleaved_events, ["ping"]);

        let model_provider = InferenceScenario::load(&root.join("scenarios/messages/model-provider-map.yaml")).unwrap();
        assert_eq!(model_provider.id, "messages/model-provider-map", "model_provider.id");
        assert_eq!(
            model_provider.description,
            "Stable client model ID selects an existing cluster and exact provider target model.",
            "model_provider.description"
        );
        assert_eq!(
            model_provider.protocol,
            InferenceProtocol::AnthropicMessages,
            "model_provider.protocol"
        );
        assert_eq!(
            model_provider.example_config, "model-to-provider.yaml",
            "model_provider.example_config"
        );
        assert_eq!(
            model_provider.upstream_authority, "127.0.0.1:9001",
            "model_provider.upstream_authority"
        );
        assert_eq!(
            model_provider.features,
            ["messages.model_provider.request_target"],
            "model_provider.features"
        );
        assert_eq!(
            model_provider.turns[0].request.path, "/v1/messages",
            "model_provider.turns[0].request.path"
        );
        let RecordedBody::Json { value } = &model_provider.turns[0].request.body else {
            panic!("model-to-provider request must be JSON");
        };
        assert_eq!(
            value["model"], "claude-sonnet-4-5",
            "model_provider.turns[0].request.body.model"
        );

        let responses_nonstream =
            InferenceScenario::load(&root.join("scenarios/responses/native-basic-nonstream.yaml")).unwrap();
        let responses_stream =
            InferenceScenario::load(&root.join("scenarios/responses/native-basic-stream.yaml")).unwrap();
        let responses_tool = InferenceScenario::load(&root.join("scenarios/responses/native-tool-call.yaml")).unwrap();
        for scenario in [&responses_nonstream, &responses_stream, &responses_tool] {
            assert_eq!(scenario.version, 1);
            assert_eq!(scenario.protocol, InferenceProtocol::OpenaiResponses);
            assert_eq!(scenario.example_config, "openai/responses/responses-proxy.yaml");
            assert_eq!(scenario.upstream_authority, "127.0.0.1:3001");
            assert_eq!(scenario.turns.len(), 1);
            let turn = &scenario.turns[0];
            assert_eq!(turn.name, "initial");
            assert_eq!(turn.request.method, "POST");
            assert_eq!(turn.request.path, "/v1/responses");
            assert_eq!(
                turn.request.headers.get("content-type"),
                Some(&vec!["application/json".to_owned()])
            );
            assert_eq!(turn.expect.client_status, 200);
            assert_eq!(turn.expect.upstream_path, "/v1/responses");
            assert_eq!(turn.expect.upstream_body_kind, BodyKind::Json);
            let RecordedBody::Json { value } = &turn.request.body else {
                panic!("native Responses request body must be JSON");
            };
            assert_eq!(value["model"], "${MODEL}");
            assert_eq!(value["store"], false);
        }
        assert_eq!(responses_nonstream.id, "responses/native-basic-nonstream");
        assert_eq!(
            responses_nonstream.description,
            "Minimal non-streaming OpenAI Responses request passed through to a native backend."
        );
        assert_eq!(
            responses_nonstream.features,
            ["responses.native.request", "responses.native.response.text"]
        );
        let RecordedBody::Json { value } = &responses_nonstream.turns[0].request.body else {
            panic!("native non-streaming Responses request body must be JSON");
        };
        assert_eq!(value["input"], "Reply with exactly `4` and nothing else.");
        assert_eq!(value["max_output_tokens"], 16);
        assert_eq!(value["stream"], false);
        assert_eq!(value.as_object().map(serde_json::Map::len), Some(5));
        assert_eq!(responses_nonstream.turns[0].expect.client_body_kind, BodyKind::Json);
        assert!(responses_nonstream.turns[0].expect.client_sse_events.is_empty());
        assert!(responses_nonstream.turns[0].expect.upstream_sse_events.is_empty());

        assert_eq!(responses_stream.id, "responses/native-basic-stream");
        assert_eq!(
            responses_stream.description,
            "Minimal streaming OpenAI Responses request passed through to a native backend."
        );
        assert_eq!(
            responses_stream.features,
            ["responses.native.request", "responses.native.response.text"]
        );
        let RecordedBody::Json { value } = &responses_stream.turns[0].request.body else {
            panic!("native streaming Responses request body must be JSON");
        };
        assert_eq!(value["input"], "Reply with exactly `4` and nothing else.");
        assert_eq!(value["max_output_tokens"], 16);
        assert_eq!(value["stream"], true);
        assert_eq!(value.as_object().map(serde_json::Map::len), Some(5));
        assert_eq!(responses_stream.turns[0].expect.client_body_kind, BodyKind::Sse);
        assert_eq!(
            responses_stream.turns[0].expect.client_sse_events,
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        assert_eq!(
            responses_stream.turns[0].expect.client_sse_repeatable_events,
            ["response.output_text.delta"]
        );
        assert_eq!(
            responses_stream.turns[0].expect.upstream_sse_events,
            responses_stream.turns[0].expect.client_sse_events
        );
        assert_eq!(
            responses_stream.turns[0].expect.upstream_sse_repeatable_events,
            ["response.output_text.delta"]
        );
        assert!(
            responses_stream.turns[0]
                .expect
                .client_sse_interleaved_events
                .is_empty()
        );
        assert!(
            responses_stream.turns[0]
                .expect
                .upstream_sse_interleaved_events
                .is_empty()
        );

        assert_eq!(responses_tool.id, "responses/native-tool-call");
        assert_eq!(
            responses_tool.description,
            "Forced OpenAI Responses function call passed through to a native backend."
        );
        assert_eq!(
            responses_tool.features,
            ["responses.native.request", "responses.native.tool_call"]
        );
        let RecordedBody::Json { value } = &responses_tool.turns[0].request.body else {
            panic!("native tool-call Responses request body must be JSON");
        };
        assert_eq!(
            value["input"],
            "What is the weather in Boston? Use the get_weather function."
        );
        assert_eq!(value["max_output_tokens"], 64);
        assert_eq!(value["stream"], false);
        assert_eq!(value["tools"][0]["type"], "function");
        assert_eq!(value["tools"][0]["name"], "get_weather");
        assert_eq!(value["tool_choice"], json!({"type": "function", "name": "get_weather"}));
        assert_eq!(value.as_object().map(serde_json::Map::len), Some(7));
        assert_eq!(responses_tool.turns[0].expect.client_body_kind, BodyKind::Json);
        assert!(responses_tool.turns[0].expect.client_sse_events.is_empty());
        assert!(responses_tool.turns[0].expect.upstream_sse_events.is_empty());

        let responses_chat =
            InferenceScenario::load(&root.join("scenarios/responses/chat-basic-nonstream.yaml")).unwrap();
        assert_eq!(responses_chat.version, 1);
        assert_eq!(responses_chat.id, "responses/chat-basic-nonstream");
        assert_eq!(
            responses_chat.description,
            "Finite OpenAI Responses request translated to Chat Completions."
        );
        assert_eq!(responses_chat.protocol, InferenceProtocol::OpenaiResponses);
        assert_eq!(
            responses_chat.example_config,
            "openai/responses/responses-to-chat-completions.yaml"
        );
        assert_eq!(responses_chat.upstream_authority, "127.0.0.1:3001");
        assert_eq!(
            responses_chat.features,
            [
                "responses.chat.request",
                "responses.chat.request.include_logprobs",
                "responses.chat.response.text",
                "responses.chat.continuation",
                "responses.chat.auto_tool_choice_without_tools",
                "responses.chat.shared_controls",
                "responses.chat.text_format_defaults",
                "responses.chat.access_programs",
                "responses.chat.usage.missing_total",
            ]
        );
        assert_eq!(responses_chat.turns.len(), 2);
        let turn = &responses_chat.turns[0];
        assert_eq!(turn.name, "initial");
        assert_eq!(turn.request.method, "POST");
        assert_eq!(turn.request.path, "/v1/responses");
        assert_eq!(turn.expect.client_status, 200);
        assert_eq!(turn.expect.client_body_kind, BodyKind::Json);
        assert_eq!(turn.expect.upstream_path, "/v1/chat/completions");
        assert_eq!(turn.expect.upstream_body_kind, BodyKind::Json);
        let RecordedBody::Json { value } = &turn.request.body else {
            panic!("translated Responses request body must be JSON");
        };
        assert_eq!(value["model"], "${MODEL}");
        assert_eq!(value["input"][0]["role"], "user");
        assert_eq!(
            value["input"][0]["content"][0]["text"],
            "What is 2+2? Reply with just the number."
        );
        assert_eq!(
            value["input"][0]["content"][0]["prompt_cache_breakpoint"],
            serde_json::json!({"mode": "explicit"}),
            "explicit cache breakpoint must survive content conversion"
        );
        assert_eq!(value["store"], true);
        assert_eq!(value["stream"], false);
        assert_eq!(
            value["include"],
            serde_json::json!(["message.output_text.logprobs"]),
            "the non-streaming scenario requests output text logprobs"
        );
        assert_eq!(value["tool_choice"], "auto");
        assert_eq!(
            value["safety_identifier"], "tenant-user",
            "safety_identifier must reach the Chat backend"
        );
        assert_eq!(value["user"], "legacy-user", "user must reach the Chat backend");
        assert_eq!(
            value["prompt_cache_key"], "cache-key",
            "prompt_cache_key must reach the Chat backend"
        );
        assert_eq!(
            value["prompt_cache_retention"], "24h",
            "prompt_cache_retention must reach the Chat backend"
        );
        assert_eq!(
            value["prompt_cache_options"],
            serde_json::json!({"ttl": "30m", "mode": "explicit"}),
            "prompt_cache_options must reach the Chat backend"
        );
        assert_eq!(
            value["text"]["verbosity"], "high",
            "text.verbosity must map to Chat verbosity"
        );
        assert_eq!(
            value.as_object().map(serde_json::Map::len),
            Some(12),
            "client request must carry exactly the expected keys"
        );
        assert!(
            turn.expect.client_sse_events.is_empty(),
            "non-streaming initial turn must have no client SSE events"
        );
        assert!(
            turn.expect.upstream_sse_events.is_empty(),
            "non-streaming initial turn must have no upstream SSE events"
        );

        let continuation = &responses_chat.turns[1];
        assert_eq!(continuation.name, "continuation");
        assert_eq!(continuation.request.path, "/v1/responses");
        assert_eq!(continuation.expect.client_status, 200);
        assert_eq!(continuation.expect.client_body_kind, BodyKind::Json);
        assert_eq!(continuation.expect.upstream_path, "/v1/chat/completions");
        assert_eq!(continuation.expect.upstream_body_kind, BodyKind::Json);
        let RecordedBody::Json { value } = &continuation.request.body else {
            panic!("continuation Responses request body must be JSON");
        };
        assert_eq!(value["model"], "${MODEL}");
        assert_eq!(
            value["input"],
            "What was the previous answer? Reply with just the number."
        );
        assert_eq!(value["previous_response_id"], "${PREVIOUS_RESPONSE_ID}");
        assert_eq!(value["store"], false);
        assert_eq!(value["stream"], false);
        assert_eq!(value.as_object().map(serde_json::Map::len), Some(5));
        assert!(
            continuation.expect.client_sse_events.is_empty(),
            "non-streaming continuation turn must have no client SSE events"
        );
        assert!(
            continuation.expect.upstream_sse_events.is_empty(),
            "non-streaming continuation turn must have no upstream SSE events"
        );

        let native_continuation =
            InferenceScenario::load(&root.join("scenarios/responses/native-continuation.yaml")).unwrap();
        assert_eq!(native_continuation.version, 1);
        assert_eq!(native_continuation.id, "responses/native-continuation");
        assert_eq!(
            native_continuation.description,
            "Native OpenAI Responses continuation. The stored first turn is rehydrated into the outbound history and previous_response_id is stripped from the upstream request, while the caller's previous_response_id is restored into the client response (issue #932)."
        );
        assert_eq!(native_continuation.protocol, InferenceProtocol::OpenaiResponses);
        assert_eq!(
            native_continuation.example_config,
            "openai/responses/rehydrate-fixture.yaml"
        );
        assert_eq!(native_continuation.upstream_authority, "127.0.0.1:3001");
        assert_eq!(native_continuation.features, ["responses.native.continuation"]);
        assert_eq!(native_continuation.turns.len(), 2);

        let initial = &native_continuation.turns[0];
        assert_eq!(initial.name, "initial");
        assert_eq!(initial.request.method, "POST");
        assert_eq!(initial.request.path, "/v1/responses");
        assert_eq!(initial.expect.client_status, 200);
        assert_eq!(initial.expect.client_body_kind, BodyKind::Json);
        assert_eq!(initial.expect.upstream_path, "/v1/responses");
        assert_eq!(initial.expect.upstream_body_kind, BodyKind::Json);
        let RecordedBody::Json { value } = &initial.request.body else {
            panic!("native continuation initial request body must be JSON");
        };
        assert_eq!(value["model"], "${MODEL}");
        assert_eq!(value["input"], "What is 2+2? Reply with just the number.");
        assert_eq!(value["store"], true);
        assert_eq!(value["stream"], false);
        assert_eq!(value.as_object().map(serde_json::Map::len), Some(4));
        assert!(initial.expect.client_sse_events.is_empty());
        assert!(initial.expect.upstream_sse_events.is_empty());

        let native_turn = &native_continuation.turns[1];
        assert_eq!(native_turn.name, "continuation");
        assert_eq!(native_turn.request.path, "/v1/responses");
        assert_eq!(native_turn.expect.client_status, 200);
        assert_eq!(native_turn.expect.client_body_kind, BodyKind::Json);
        assert_eq!(native_turn.expect.upstream_path, "/v1/responses");
        assert_eq!(native_turn.expect.upstream_body_kind, BodyKind::Json);
        let RecordedBody::Json { value } = &native_turn.request.body else {
            panic!("native continuation request body must be JSON");
        };
        assert_eq!(value["model"], "${MODEL}");
        assert_eq!(
            value["input"],
            "What was the previous answer? Reply with just the number."
        );
        assert_eq!(value["previous_response_id"], "${PREVIOUS_RESPONSE_ID}");
        assert_eq!(value["store"], false);
        assert_eq!(value["stream"], false);
        assert_eq!(value.as_object().map(serde_json::Map::len), Some(5));
        assert!(native_turn.expect.client_sse_events.is_empty());
        assert!(native_turn.expect.upstream_sse_events.is_empty());

        let native_continuation_stream =
            InferenceScenario::load(&root.join("scenarios/responses/native-continuation-stream.yaml")).unwrap();
        assert_eq!(native_continuation_stream.version, 1);
        assert_eq!(native_continuation_stream.id, "responses/native-continuation-stream");
        assert_eq!(native_continuation_stream.protocol, InferenceProtocol::OpenaiResponses);
        assert_eq!(
            native_continuation_stream.example_config,
            "openai/responses/rehydrate-fixture.yaml"
        );
        assert_eq!(native_continuation_stream.upstream_authority, "127.0.0.1:3001");
        assert_eq!(native_continuation_stream.features, ["responses.native.continuation"]);
        assert_eq!(native_continuation_stream.turns.len(), 2);

        let stream_initial = &native_continuation_stream.turns[0];
        assert_eq!(stream_initial.name, "initial");
        assert_eq!(stream_initial.expect.client_body_kind, BodyKind::Json);
        let RecordedBody::Json { value } = &stream_initial.request.body else {
            panic!("streaming native continuation initial request body must be JSON");
        };
        assert_eq!(value["stream"], false);

        // The continuation turn streams: the client receives SSE while the upstream
        // request stays JSON, and previous_response_id is restored inside the
        // lifecycle frames (issue #932 streaming follow-up).
        let stream_turn = &native_continuation_stream.turns[1];
        assert_eq!(stream_turn.name, "continuation");
        assert_eq!(stream_turn.request.path, "/v1/responses");
        assert_eq!(stream_turn.expect.client_status, 200);
        assert_eq!(stream_turn.expect.client_body_kind, BodyKind::Sse);
        assert_eq!(stream_turn.expect.upstream_path, "/v1/responses");
        assert_eq!(stream_turn.expect.upstream_body_kind, BodyKind::Json);
        let RecordedBody::Json { value } = &stream_turn.request.body else {
            panic!("streaming native continuation request body must be JSON");
        };
        assert_eq!(value["previous_response_id"], "${PREVIOUS_RESPONSE_ID}");
        assert_eq!(value["store"], false);
        assert_eq!(value["stream"], true);
        assert_eq!(
            stream_turn
                .expect
                .client_sse_events
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            vec![
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );

        let responses_chat_stream =
            InferenceScenario::load(&root.join("scenarios/responses/chat-basic-stream.yaml")).unwrap();
        assert_eq!(responses_chat_stream.version, 1);
        assert_eq!(responses_chat_stream.id, "responses/chat-basic-stream");
        assert_eq!(
            responses_chat_stream.description,
            "Streaming OpenAI Responses request translated to Chat Completions SSE."
        );
        assert_eq!(responses_chat_stream.protocol, InferenceProtocol::OpenaiResponses);
        assert_eq!(
            responses_chat_stream.example_config,
            "openai/responses/responses-to-chat-completions.yaml"
        );
        assert_eq!(responses_chat_stream.upstream_authority, "127.0.0.1:3001");
        assert_eq!(
            responses_chat_stream.features,
            [
                "responses.chat.request",
                "responses.chat.request.include_logprobs",
                "responses.chat.response.text",
                "responses.chat.usage.missing_total",
            ]
        );
        assert_eq!(responses_chat_stream.turns.len(), 1);
        let turn = &responses_chat_stream.turns[0];
        assert_eq!(turn.name, "initial");
        assert_eq!(turn.request.method, "POST");
        assert_eq!(turn.request.path, "/v1/responses");
        assert_eq!(turn.expect.client_status, 200);
        assert_eq!(turn.expect.client_body_kind, BodyKind::Sse);
        assert_eq!(turn.expect.upstream_path, "/v1/chat/completions");
        assert_eq!(turn.expect.upstream_body_kind, BodyKind::Json);
        let RecordedBody::Json { value } = &turn.request.body else {
            panic!("translated streaming Responses request body must be JSON");
        };
        assert_eq!(value["model"], "${MODEL}");
        assert_eq!(value["input"], "Say hello in one sentence.");
        assert_eq!(value["store"], false);
        assert_eq!(value["stream"], true);
        assert_eq!(value["include"], json!(["message.output_text.logprobs"]));
        assert_eq!(value.as_object().map(serde_json::Map::len), Some(5));
        assert_eq!(
            turn.expect.client_sse_events,
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        assert_eq!(turn.expect.client_sse_repeatable_events, ["response.output_text.delta"]);
        assert!(
            turn.expect.upstream_sse_events.is_empty(),
            "Chat Completions upstream chunks are data-only frames"
        );

        let malformed_compaction =
            InferenceScenario::load(&root.join("scenarios/responses/chat-malformed-compaction.yaml")).unwrap();
        assert_eq!(malformed_compaction.version, 1);
        assert_eq!(malformed_compaction.id, "responses/chat-malformed-compaction");
        assert_eq!(
            malformed_compaction.description,
            "Malformed Responses compaction encrypted_content fails closed before Chat Completions translation."
        );
        assert_eq!(malformed_compaction.protocol, InferenceProtocol::OpenaiResponses);
        assert_eq!(
            malformed_compaction.example_config,
            "openai/responses/responses-to-chat-completions.yaml"
        );
        assert_eq!(malformed_compaction.upstream_authority, "127.0.0.1:3001");
        assert_eq!(malformed_compaction.features, ["responses.chat.malformed_compaction"]);
        assert_eq!(malformed_compaction.turns.len(), 1);
        let turn = &malformed_compaction.turns[0];
        assert_eq!(turn.name, "initial");
        assert_eq!(turn.request.method, "POST");
        assert_eq!(turn.request.path, "/v1/responses");
        assert_eq!(turn.expect.client_status, 400);
        assert_eq!(turn.expect.client_body_kind, BodyKind::Json);
        assert_eq!(turn.expect.upstream_path, "");
        assert_eq!(turn.expect.upstream_body_kind, BodyKind::Empty);
        let RecordedBody::Json { value } = &turn.request.body else {
            panic!("malformed compaction request body must be JSON");
        };
        assert_eq!(value["model"], "${MODEL}");
        assert_eq!(value["input"][0]["type"], "compaction");
        assert_eq!(value["input"][0]["id"], "compact_1");
        assert_eq!(value["input"][0]["encrypted_content"], "%%%not-base64%%%");
        assert_eq!(value["input"][1]["role"], "user");
        assert_eq!(value["input"][1]["content"], "What did we decide?");
        assert_eq!(value["store"], false);
        assert_eq!(value["stream"], false);
        assert_eq!(value.as_object().map(serde_json::Map::len), Some(4));
        assert!(
            turn.expect.client_sse_events.is_empty(),
            "finite compaction rejection must have no client SSE events"
        );
        assert!(
            turn.expect.upstream_sse_events.is_empty(),
            "finite compaction rejection must have no upstream SSE events"
        );
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_files_and_directories() {
        use std::os::unix::fs::symlink;

        let root = fixture_root();
        fs::write(root.path().join("outside.yaml"), "version: 1\nid: case/one\n").unwrap();
        symlink(
            root.path().join("outside.yaml"),
            root.path().join("scenarios/link.yaml"),
        )
        .unwrap();
        assert!(discover_scenarios(root.path()).is_err());

        let root = fixture_root();
        fs::create_dir_all(root.path().join("outside")).unwrap();
        symlink(root.path().join("outside"), root.path().join("recordings/link")).unwrap();
        assert!(discover_recordings(root.path()).is_err());
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the helper mirrors the independent scenario assertion contract"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "the helper verifies every externally consumed scenario field"
    )]
    #[expect(
        clippy::cognitive_complexity,
        reason = "the explicit optional-stream assertion keeps fixture checks legible"
    )]
    fn assert_scenario(
        scenario: &InferenceScenario,
        id: &str,
        description: &str,
        features: &[&str],
        prompt: &str,
        stream: bool,
        body_kind: BodyKind,
        status: u16,
        events: &[&str],
    ) {
        assert_eq!(scenario.version, 1);
        assert_eq!(scenario.id, id);
        assert_eq!(scenario.description, description);
        assert_eq!(scenario.protocol, InferenceProtocol::AnthropicMessages);
        assert_eq!(scenario.example_config, "anthropic/messages-to-openai.yaml");
        assert_eq!(scenario.upstream_authority, "127.0.0.1:8000");
        assert_eq!(scenario.features, features);
        assert_eq!(scenario.turns.len(), 1);
        let turn = &scenario.turns[0];
        assert_eq!(turn.name, "initial");
        assert_eq!(turn.request.method, "POST");
        assert_eq!(turn.request.path, "/v1/messages");
        assert_eq!(
            turn.request.headers.get("content-type"),
            Some(&vec!["application/json".to_owned()])
        );
        let RecordedBody::Json { value } = &turn.request.body else {
            panic!("request body must be JSON");
        };
        assert_eq!(value["model"], "${MODEL}");
        assert_eq!(value["max_tokens"], 64);
        if stream {
            assert_eq!(value["stream"], true);
        } else {
            assert_eq!(value["stream"], false);
        }
        assert_eq!(value.as_object().map(serde_json::Map::len), Some(4));
        assert_eq!(value["messages"].as_array().map(Vec::len), Some(1));
        assert_eq!(value["messages"][0]["role"], "user");
        assert_eq!(value["messages"][0]["content"], prompt);
        assert_eq!(turn.expect.client_status, status);
        assert_eq!(turn.expect.client_body_kind, body_kind);
        assert_eq!(turn.expect.upstream_path, "/v1/chat/completions");
        assert_eq!(turn.expect.upstream_body_kind, BodyKind::Json);
        assert_eq!(turn.expect.client_sse_events, events);
        assert_eq!(
            turn.expect.client_sse_repeatable_events,
            if stream {
                vec!["content_block_delta".to_owned()]
            } else {
                Vec::new()
            }
        );
        assert!(turn.expect.upstream_sse_events.is_empty());
        assert!(turn.expect.upstream_sse_repeatable_events.is_empty());
    }

    #[test]
    fn status_matrix_requires_evidence_for_every_linked_scenario() {
        for (status, recordings) in [
            ("covered", vec![]),
            ("live_covered", vec![("source_a", "imported")]),
            ("synthetic_only", vec![("source_a", "live")]),
            ("unsupported", vec![("source_a", "imported")]),
        ] {
            let root = fixture_root();
            write_manifest_document(
                root.path(),
                &format!(
                    "version: 1\nscope: [messages_to_chat_completions]\nfeatures:\n  - id: feature.one\n    scopes: [messages_to_chat_completions]\n    status: {status}\n    reason: reviewed\n    scenarios: [case/one, case/two]\n    providers:\n      source_a: {{status: covered}}\n"
                ),
            );
            write_scenario_at(root.path(), "one.yaml", "case/one", &["feature.one"]);
            write_scenario_at(root.path(), "two.yaml", "case/two", &["feature.one"]);
            for (provider, kind) in recordings {
                write_recording(root.path(), "one.json", "case/one", provider, kind);
            }

            assert!(
                check_coverage(root.path()).is_err(),
                "{status} accepted insufficient evidence"
            );
        }
    }

    #[test]
    fn provider_matrix_rejects_wrong_provenance_and_unsupported_live_evidence() {
        for (provider_status, kind) in [
            ("covered", "synthetic"),
            ("live_covered", "imported"),
            ("synthetic_only", "live"),
            ("provider_unsupported", "live"),
        ] {
            let root = fixture_root();
            write_manifest_document(
                root.path(),
                &format!(
                    "version: 1\nscope: [messages_to_chat_completions]\nfeatures:\n  - id: feature.one\n    scopes: [messages_to_chat_completions]\n    status: covered\n    scenarios: [case/one]\n    providers:\n      source_a:\n        status: {provider_status}\n        reason: reviewed\n"
                ),
            );
            write_scenario(root.path(), "case/one", &["feature.one"]);
            write_recording(root.path(), "one.json", "case/one", "source_a", kind);

            assert!(
                check_coverage(root.path()).is_err(),
                "{provider_status}/{kind} was accepted"
            );
        }
    }

    #[test]
    fn rejects_undeclared_live_evidence_when_provider_policy_is_declared() {
        let root = fixture_root();
        write_manifest_document(
            root.path(),
            "version: 1\nscope: [messages]\nfeatures:\n  - id: feature.one\n    scopes: [messages]\n    status: covered\n    scenarios: [case/one]\n    providers:\n      unavailable: {status: provider_unsupported, reason: absent}\n",
        );
        write_scenario(root.path(), "case/one", &["feature.one"]);
        write_recording(root.path(), "undeclared.json", "case/one", "other", "live");

        assert!(check_coverage(root.path()).is_err());
    }

    #[test]
    fn unsupported_provider_entries_allow_zero_evidence_but_reject_contradictions() {
        for status in ["unsupported", "provider_unsupported"] {
            let root = fixture_root();
            write_manifest_document(
                root.path(),
                &format!(
                    "version: 1\nscope: [messages]\nfeatures:\n  - id: feature.one\n    scopes: [messages]\n    status: synthetic_only\n    scenarios: [case/one]\n    providers:\n      unavailable: {{status: {status}, reason: absent}}\n"
                ),
            );
            write_scenario(root.path(), "case/one", &["feature.one"]);
            write_recording(root.path(), "synthetic.json", "case/one", "fixture", "synthetic");
            assert!(check_coverage(root.path()).is_ok());

            write_recording(root.path(), "contradiction.json", "case/one", "unavailable", "live");
            assert!(check_coverage(root.path()).is_err());
        }
    }

    #[test]
    fn report_counts_multiple_statuses_without_duplicate_inflation() {
        let root = fixture_root();
        write_manifest_document(
            root.path(),
            "version: 1\nscope: [messages]\nfeatures:\n  - id: covered.feature\n    scopes: [messages]\n    status: covered\n    scenarios: [case/covered]\n  - id: live.feature\n    scopes: [messages]\n    status: live_covered\n    scenarios: [case/live]\n    providers:\n      source_a: {status: covered}\n  - id: synthetic.feature\n    scopes: [messages]\n    status: synthetic_only\n    scenarios: [case/synthetic]\n",
        );
        write_scenario_at(root.path(), "covered.yaml", "case/covered", &["covered.feature"]);
        write_scenario_at(root.path(), "live.yaml", "case/live", &["live.feature"]);
        write_scenario_at(root.path(), "synthetic.yaml", "case/synthetic", &["synthetic.feature"]);
        write_recording(root.path(), "covered.json", "case/covered", "source_b", "imported");
        write_recording(root.path(), "live.json", "case/live", "source_a", "live");
        write_recording(root.path(), "synthetic.json", "case/synthetic", "fixture", "synthetic");

        let report = check_coverage(root.path()).unwrap();
        assert_eq!(
            (report.features_total, report.scenarios_total, report.recordings_total),
            (3, 3, 3)
        );
        assert_eq!(
            report.counts_by_status,
            BTreeMap::from([
                (CoverageStatus::Covered, 1),
                (CoverageStatus::LiveCovered, 1),
                (CoverageStatus::SyntheticOnly, 1),
            ])
        );
    }

    #[test]
    fn report_does_not_inflate_shared_scenario_or_recording_totals() {
        let root = fixture_root();
        write_manifest_document(
            root.path(),
            "version: 1\nscope: [messages]\nfeatures:\n  - id: feature.one\n    scopes: [messages]\n    status: covered\n    scenarios: [case/shared]\n  - id: feature.two\n    scopes: [messages]\n    status: covered\n    scenarios: [case/shared]\n",
        );
        write_scenario(root.path(), "case/shared", &["feature.one", "feature.two"]);
        write_recording(root.path(), "shared.json", "case/shared", "source", "imported");

        let report = check_coverage(root.path()).unwrap();
        assert_eq!(
            (report.features_total, report.scenarios_total, report.recordings_total),
            (2, 1, 1)
        );
        assert_eq!(report.counts_by_status, BTreeMap::from([(CoverageStatus::Covered, 2)]));
    }

    #[test]
    fn provider_unsupported_accepts_synthetic_or_supported_alternate_provider_evidence() {
        let root = fixture_root();
        write_manifest_document(
            root.path(),
            "version: 1\nscope: [messages_to_chat_completions]\nfeatures:\n  - id: feature.one\n    scopes: [messages_to_chat_completions]\n    status: provider_unsupported\n    reason: source_a lacks this capability\n    scenarios: [case/one]\n    providers:\n      source_a: {status: provider_unsupported, reason: capability absent}\n      source_b: {status: covered}\n",
        );
        write_scenario(root.path(), "case/one", &["feature.one"]);
        write_recording(root.path(), "alternate.json", "case/one", "source_b", "imported");

        assert!(check_coverage(root.path()).is_ok());
    }

    #[test]
    fn provider_unsupported_requires_declarations_and_rejects_undeclared_alternates() {
        let root = fixture_root();
        write_manifest_document(
            root.path(),
            "version: 1\nscope: [messages]\nfeatures:\n  - id: feature.one\n    scopes: [messages]\n    status: provider_unsupported\n    reason: reviewed\n    scenarios: [case/one]\n",
        );
        write_scenario(root.path(), "case/one", &["feature.one"]);
        write_recording(root.path(), "undeclared.json", "case/one", "other", "live");
        assert!(check_coverage(root.path()).is_err());

        write_manifest_document(
            root.path(),
            "version: 1\nscope: [messages]\nfeatures:\n  - id: feature.one\n    scopes: [messages]\n    status: provider_unsupported\n    reason: reviewed\n    scenarios: [case/one]\n    providers:\n      unavailable: {status: provider_unsupported, reason: absent}\n",
        );
        fs::remove_file(root.path().join("recordings/undeclared.json")).unwrap();
        write_recording(root.path(), "synthetic.json", "case/one", "fixture", "synthetic");
        assert!(check_coverage(root.path()).is_ok());

        write_manifest_document(
            root.path(),
            "version: 1\nscope: [messages]\nfeatures:\n  - id: feature.one\n    scopes: [messages]\n    status: provider_unsupported\n    reason: reviewed\n    scenarios: [case/one]\n    providers:\n      unavailable: {status: provider_unsupported, reason: absent}\n      alternate: {status: covered}\n",
        );
        fs::remove_file(root.path().join("recordings/synthetic.json")).unwrap();
        write_recording(root.path(), "alternate.json", "case/one", "alternate", "imported");
        assert!(check_coverage(root.path()).is_ok());
        fs::remove_file(root.path().join("recordings/alternate.json")).unwrap();
        write_recording(root.path(), "undeclared.json", "case/one", "other", "live");
        assert!(check_coverage(root.path()).is_err());
    }

    #[test]
    fn rejects_invalid_scope_feature_links() {
        // Catches one-way, absent, and duplicate scope membership in the feature denominator.
        for document in [
            "version: 1\nscope: [messages]\nfeatures:\n  - id: feature.one\n    scopes: []\n    status: covered\n    scenarios: [case/one]\n",
            "version: 1\nscope: [messages]\nfeatures:\n  - id: feature.one\n    scopes: [undeclared]\n    status: covered\n    scenarios: [case/one]\n",
            "version: 1\nscope: [messages]\nfeatures:\n  - id: feature.one\n    scopes: [messages, messages]\n    status: covered\n    scenarios: [case/one]\n",
            "version: 1\nscope: [messages, unused]\nfeatures:\n  - id: feature.one\n    scopes: [messages]\n    status: covered\n    scenarios: [case/one]\n",
        ] {
            let root = fixture_root();
            write_manifest_document(root.path(), document);
            write_scenario(root.path(), "case/one", &["feature.one"]);
            write_recording(root.path(), "one.json", "case/one", "source", "imported");

            assert!(
                check_coverage(root.path()).is_err(),
                "accepted invalid manifest:\n{document}"
            );
        }

        let root = fixture_root();
        write_manifest_document(
            root.path(),
            "version: 1\nscope: [messages, shared]\nfeatures:\n  - id: feature.one\n    scopes: [messages, shared]\n    status: covered\n    scenarios: [case/one]\n",
        );
        write_scenario(root.path(), "case/one", &["feature.one"]);
        write_recording(root.path(), "one.json", "case/one", "source", "imported");

        assert!(check_coverage(root.path()).is_ok());
    }

    #[test]
    fn rejects_empty_and_duplicate_coverage_graph_identifiers() {
        for document in [
            "version: 1\nscope: []\nfeatures: []\n",
            "version: 1\nscope: [messages, messages]\nfeatures: []\n",
            "version: 1\nscope: [messages]\nfeatures:\n  - id: ' '\n    scopes: [messages]\n    status: covered\n    scenarios: [case/one]\n",
            "version: 1\nscope: [messages]\nfeatures:\n  - id: feature.one\n    scopes: [messages]\n    status: covered\n    scenarios: []\n",
            "version: 1\nscope: [messages]\nfeatures:\n  - id: feature.one\n    scopes: [messages]\n    status: covered\n    scenarios: [case/one, case/one]\n",
            "version: 1\nscope: [messages]\nfeatures:\n  - id: feature.one\n    scopes: [messages]\n    status: covered\n    scenarios: [case/one]\n    providers:\n      ' ': {status: covered}\n",
        ] {
            let root = fixture_root();
            write_manifest_document(root.path(), document);
            write_scenario(root.path(), "case/one", &["feature.one"]);
            assert!(check_coverage(root.path()).is_err());
        }

        let root = fixture_root();
        write_manifest(root.path(), "covered", "feature.one", "case/one", "");
        write_scenario(root.path(), "case/one", &["feature.one", "feature.one"]);
        assert!(check_coverage(root.path()).is_err());
    }

    #[test]
    fn rejects_duplicate_recording_content_identity_but_allows_distinct_providers() {
        let root = fixture_root();
        write_recording(root.path(), "a.json", "case/one", "source_a", "live");
        write_recording(root.path(), "b.json", "case/one", "source_a", "synthetic");
        let error = discover_recordings(root.path()).unwrap_err();
        assert!(error.to_string().contains("duplicate recording identity"));
        assert!(error.to_string().contains("a.json"));
        assert!(error.to_string().contains("b.json"));

        let root = fixture_root();
        write_recording(root.path(), "a.json", "case/one", "source_a", "live");
        write_recording(root.path(), "b.json", "case/one", "source_b", "live");
        assert_eq!(discover_recordings(root.path()).unwrap().len(), 2);
    }

    fn write_manifest_document(root: &Path, document: &str) {
        fs::write(root.join("coverage.yaml"), document).unwrap();
    }

    fn fixture_root() -> TempDir {
        let root = TempDir::new().unwrap();
        fs::create_dir_all(root.path().join("scenarios")).unwrap();
        fs::create_dir_all(root.path().join("recordings")).unwrap();
        root
    }

    fn write_manifest(root: &Path, status: &str, feature: &str, scenario: &str, extra: &str) {
        let extra = if extra.is_empty() {
            String::new()
        } else {
            format!(
                "\n{}",
                extra
                    .lines()
                    .map(|line| format!("    {line}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            )
        };
        fs::write(
            root.join("coverage.yaml"),
            format!(
                "version: 1\nscope:\n  - messages_to_chat_completions\nfeatures:\n  - id: {feature}\n    scopes:\n      - messages_to_chat_completions\n    status: {status}\n    scenarios:\n      - {scenario}{extra}\n"
            ),
        )
        .unwrap();
    }

    fn write_scenario(root: &Path, id: &str, features: &[&str]) {
        write_scenario_at(root, "scenario.yaml", id, features);
    }

    fn write_scenario_at(root: &Path, relative_path: &str, id: &str, features: &[&str]) {
        let path = root.join("scenarios").join(relative_path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let features = features
            .iter()
            .map(|feature| format!("  - {feature}"))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(
            path,
            format!(
                "version: 1\nid: {id}\ndescription: test scenario\nprotocol: anthropic_messages\nexample_config: example.yaml\nupstream_authority: localhost:8000\nfeatures:\n{features}\nturns:\n  - name: initial\n    request:\n      method: POST\n      path: /v1/messages\n      body:\n        kind: json\n        value: {{}}\n    expect:\n      client_status: 200\n      client_body_kind: json\n      upstream_path: /v1/chat/completions\n      upstream_body_kind: json\n"
            ),
        )
        .unwrap();
    }

    fn write_recording(root: &Path, relative_path: &str, scenario_id: &str, provider: &str, kind: &str) {
        let path = root.join("recordings").join(relative_path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            path,
            serde_json::to_vec_pretty(&json!({
                "version": 1,
                "scenario_id": scenario_id,
                "protocol": "anthropic_messages",
                "provenance": {"kind": kind, "provider": provider, "model": "commit-safe-model", "source_id": null},
                "normalization": {"version": 1, "linked_ids": {}},
                "turns": [{
                    "name": "initial",
                    "client": {
                        "request": {"method": "POST", "path": "/", "headers": {}, "body": {"kind": "empty"}},
                        "response": {"status": 204, "headers": {}, "body": {"kind": "empty"}}
                    },
                    "upstream": {
                        "request": {"method": "POST", "path": "/", "headers": {}, "body": {"kind": "empty"}},
                        "response": {"status": 204, "headers": {}, "body": {"kind": "empty"}}
                    }
                }]
            }))
            .unwrap(),
        )
        .unwrap();
    }
}
