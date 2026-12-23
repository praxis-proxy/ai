// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! `cargo xtask translation-matrix` validates the translation support matrix
//! manifest and regenerates (or verifies) `docs/conformance/translation-matrix.md`
//! and its machine-readable sidecar `docs/conformance/translation-matrix.json`.
//!
//! The manifest is the published contract for what Praxis supports natively,
//! what it translates, and what it refuses. Validation is the point of this
//! task; rendering is a consequence. Two invariants carry the weight:
//!
//! - Every surface answers every feature in the shared catalog, so the table is a matrix rather than a pile of
//!   per-filter notes. A feature added to the catalog fails the check until each surface classifies it.
//! - A `dropped` cell is a defect, not a support level, and must carry a blocker. Those cells never reach the support
//!   table; they render into "Known gaps" so the document cannot claim behavior Praxis lacks. A blocker is an issue URL
//!   in this repository or in Praxis core, never placeholder text, because release notes publish it verbatim.
//!
//! Two further checks tie the manifest to the checkout it describes: every
//! filter it names must be registered in `filters/src/register.rs`, and every
//! `path:lines` citation must point at a file that exists and is long enough.
//! Neither proves a claim; both catch the rename or refactor that silently
//! orphans one.

use std::{
    collections::BTreeSet,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
};

use clap::Parser;
use serde::Deserialize;

// -----------------------------------------------------------------------------
// CLI
// -----------------------------------------------------------------------------

/// CLI arguments for `cargo xtask translation-matrix`.
#[derive(Parser)]
pub(crate) struct Args {
    /// Write the generated document instead of checking for drift.
    #[arg(long)]
    fix: bool,
}

/// Matrix manifest, relative to the workspace root.
const MANIFEST_REL: &str = "docs/conformance/translation-matrix.yaml";

/// Generated document, relative to the workspace root.
const DOC_REL: &str = "docs/conformance/translation-matrix.md";

/// Generated machine-readable sidecar, relative to the workspace root.
///
/// The release support report assembles its translation section from this file
/// with the Python standard library, so it must not require a YAML parser.
const JSON_REL: &str = "docs/conformance/translation-matrix.json";

/// Manifest schema version this task understands.
const SUPPORTED_VERSION: u32 = 1;

/// Filter registry the manifest's filter names are checked against.
const REGISTER_REL: &str = "filters/src/register.rs";

/// Crate the manifest cites for behavior owned by the core protocol layer.
const PROTOCOL_CRATE: &str = "praxis-proxy-protocol";

/// Issue URL prefixes a gap's blocker may use.
const BLOCKER_ISSUE_PREFIXES: [&str; 2] = [
    "https://github.com/praxis-proxy/ai/issues/",
    "https://github.com/praxis-proxy/praxis/issues/",
];

// -----------------------------------------------------------------------------
// Manifest
// -----------------------------------------------------------------------------

/// How a surface handles one feature.
///
/// Seven values rather than three: `native` and `passthrough` are different
/// promises, a lossy translation needs somewhere to record what it loses, and
/// `dropped` needs to exist so the audit has a truthful place to put a field
/// that is accepted and then ignored.
#[derive(Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum Status {
    /// Praxis implements the operation locally and owns the payload.
    Native,
    /// Forwarded to the backend unchanged; backend semantics apply.
    Passthrough,
    /// Converted with no semantic loss.
    Translated,
    /// Converted, with something approximated.
    TranslatedLossy,
    /// Explicit dialect-shaped error at the proxy edge.
    Rejected,
    /// Accepted, then silently ignored or silently wrong. A defect.
    Dropped,
    /// The client API has no such concept.
    #[serde(rename = "n-a")]
    NotApplicable,
}

impl Status {
    /// Manifest spelling, used by the machine-readable sidecar.
    const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Passthrough => "passthrough",
            Self::Translated => "translated",
            Self::TranslatedLossy => "translated-lossy",
            Self::Rejected => "rejected",
            Self::Dropped => "dropped",
            Self::NotApplicable => "n-a",
        }
    }

    /// Short label used in the rendered tables.
    const fn label(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Passthrough => "passthrough",
            Self::Translated => "translated",
            Self::TranslatedLossy => "lossy",
            Self::Rejected => "rejected",
            Self::Dropped => "gap",
            Self::NotApplicable => "n/a",
        }
    }

    /// Whether this status records a defect rather than a support level.
    const fn is_gap(self) -> bool {
        matches!(self, Self::Dropped)
    }

    /// Whether a cell with this status must cite code.
    const fn needs_evidence(self) -> bool {
        !matches!(self, Self::NotApplicable)
    }

    /// Whether a cell with this status must explain itself.
    ///
    /// "Lossy" with no note is a claim with no content, and a gap with no note
    /// cannot be acted on.
    const fn needs_note(self) -> bool {
        matches!(self, Self::TranslatedLossy | Self::Dropped)
    }
}

/// A fact about pipeline composition that changes what every cell means.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Precondition {
    /// Stable identifier.
    id: String,
    /// One-paragraph statement of the precondition.
    summary: String,
    /// Code reference backing the claim.
    evidence: String,
    /// Supporting specifics, rendered as a nested list.
    detail: Vec<String>,
}

/// One row of the matrix, shared by every surface.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Feature {
    /// Stable identifier, used as the key in each surface's `cells` map.
    id: String,
    /// Human-readable row label.
    label: String,
}

/// An inbound surface Praxis serves without translating.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeSurface {
    /// Stable identifier.
    id: String,
    /// Dialect the client speaks.
    client_api: String,
    /// Operation count, where the surface has a bounded registry.
    operations: Option<u32>,
    /// How Praxis handles the surface.
    status: Status,
    /// Qualifications a reader needs.
    note: String,
    /// Code reference backing the claim.
    evidence: String,
}

/// One feature's treatment on one translation surface.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cell {
    /// How the surface handles the feature.
    status: Status,
    /// What is approximated, lost, or silently wrong.
    note: Option<String>,
    /// Code reference backing the claim.
    evidence: Option<String>,
    /// Tracking reference. Required for, and only for, a gap.
    blocker: Option<String>,
}

/// A client dialect translated onto a backend dialect.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Surface {
    /// Stable identifier.
    id: String,
    /// Column header in the matrix table.
    short: String,
    /// Dialect the client speaks.
    client_api: String,
    /// Dialect the backend speaks.
    backend_api: String,
    /// Filters implementing the translation.
    filters: Vec<String>,
    /// Filters that must also be installed for rejections to be dialect-shaped.
    clean_rejection_requires: Vec<String>,
    /// What the surface does with fields it does not recognize.
    unknown_field_policy: String,
    /// Missing or stale documentation for this surface, when known.
    doc_gap: Option<String>,
    /// Feature id to treatment. Must cover the catalog exactly.
    cells: std::collections::BTreeMap<String, Cell>,
}

impl Surface {
    /// Look up the cell for `feature`.
    ///
    /// Rendering runs only after [`validate`] has proven every surface
    /// classifies every catalog feature, so a missing key here is a bug in
    /// that check rather than a manifest problem.
    fn cell(&self, feature: &str) -> &Cell {
        self.cells
            .get(feature)
            .expect("validation guarantees every surface classifies every feature")
    }
}

/// A defect affecting more than one surface, recorded once.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CrossSurfaceGap {
    /// Stable identifier.
    id: String,
    /// Surfaces exhibiting the defect.
    affects: Vec<String>,
    /// What goes wrong, and why it matters to a customer.
    summary: String,
    /// Tracking reference.
    blocker: String,
}

/// The translation support matrix manifest.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    /// Schema version.
    version: u32,
    /// Facts that qualify every cell below.
    preconditions: Vec<Precondition>,
    /// Shared row vocabulary.
    features: Vec<Feature>,
    /// Surfaces served without translation.
    native_surfaces: Vec<NativeSurface>,
    /// Qualification that must accompany the conformance coverage number.
    conformance_claim_caveat: String,
    /// Translation surfaces.
    surfaces: Vec<Surface>,
    /// Defects spanning surfaces.
    cross_surface_gaps: Vec<CrossSurfaceGap>,
}

// -----------------------------------------------------------------------------
// Entry Point
// -----------------------------------------------------------------------------

/// Validate the manifest, then verify or regenerate the rendered document.
pub(crate) fn run(args: &Args) {
    let root = workspace_root();
    let manifest = load_manifest(&root.join(MANIFEST_REL));
    let checkout = Checkout::load(root);

    let problems = validate(&manifest, &checkout);
    if !problems.is_empty() {
        eprintln!("{MANIFEST_REL} is invalid:");
        for problem in &problems {
            eprintln!("  {problem}");
        }
        std::process::exit(1);
    }

    emit(args, &checkout.root, &render_doc(&manifest), &render_json(&manifest));
}

/// Read and parse the manifest, reporting a schema mismatch and exiting.
fn load_manifest(path: &Path) -> Manifest {
    let raw = fs::read_to_string(path).expect("failed to read translation matrix manifest");
    // `cells` is a BTreeMap, which serde fills last-key-wins; parsing through
    // serde_yaml::Value first rejects duplicate keys anywhere in the file.
    if let Err(err) = serde_yaml::from_str::<serde_yaml::Value>(&raw) {
        eprintln!("{MANIFEST_REL} is not valid YAML:\n  {err}");
        std::process::exit(1);
    }
    match serde_yaml::from_str(&raw) {
        Ok(manifest) => manifest,
        Err(err) => {
            eprintln!("{MANIFEST_REL} does not match the schema:\n  {err}");
            std::process::exit(1);
        },
    }
}

/// Write the rendered document and sidecar, or verify both committed copies.
fn emit(args: &Args, root: &Path, doc: &str, json: &str) {
    emit_one(args, root, DOC_REL, doc);
    emit_one(args, root, JSON_REL, json);
}

/// Write one generated file, or fail when its committed copy drifted.
fn emit_one(args: &Args, root: &Path, rel: &str, content: &str) {
    let path = root.join(rel);

    if args.fix {
        fs::write(&path, content).unwrap();
        println!("wrote {}", path.strip_prefix(root).unwrap_or(&path).display());
    } else if fs::read_to_string(&path).unwrap_or_default() == content {
        println!("{rel} is up to date");
    } else {
        eprintln!("{rel} is stale");
        eprintln!("\nrun: cargo xtask translation-matrix --fix");
        std::process::exit(1);
    }
}

/// Facts about the checkout the manifest must agree with.
struct Checkout {
    /// Workspace root.
    root: PathBuf,
    /// Filter names registered with the proxy.
    filters: BTreeSet<String>,
    /// Directory prefix a citation into the core protocol crate must carry,
    /// so a dependency bump marks those citations stale.
    protocol_prefix: String,
}

impl Checkout {
    /// Read the filter registry and the pinned core protocol version.
    fn load(root: PathBuf) -> Self {
        let registry = fs::read_to_string(root.join(REGISTER_REL)).expect("failed to read filter registry");
        let filters =
            regex::Regex::new(r#"(?:\bhttp\s+|register_routing_security_filter\(\s*registry,\s*)"([a-z0-9_]+)""#)
                .expect("filter registration pattern is valid")
                .captures_iter(&registry)
                .map(|found| found[1].to_owned())
                .collect();

        let lock = fs::read_to_string(root.join("Cargo.lock")).expect("failed to read workspace Cargo.lock");
        let lock: toml::Table = toml::from_str(&lock).expect("failed to parse workspace Cargo.lock");
        let version = lock
            .get("package")
            .and_then(toml::Value::as_array)
            .and_then(|packages| {
                packages
                    .iter()
                    .find(|package| package.get("name").and_then(toml::Value::as_str) == Some(PROTOCOL_CRATE))
            })
            .and_then(|package| package.get("version").and_then(toml::Value::as_str))
            .expect("workspace Cargo.lock pins praxis-proxy-protocol");

        Self {
            root,
            filters,
            protocol_prefix: format!("{PROTOCOL_CRATE}-{version}/"),
        }
    }
}

// -----------------------------------------------------------------------------
// Validation
// -----------------------------------------------------------------------------

/// Collect every schema problem, so one run reports all of them.
fn validate(m: &Manifest, checkout: &Checkout) -> Vec<String> {
    let mut problems = Vec::new();

    if m.version != SUPPORTED_VERSION {
        problems.push(format!(
            "version is {}, this task understands {SUPPORTED_VERSION}",
            m.version
        ));
    }

    let feature_ids = validate_features(m, &mut problems);
    let surface_ids = validate_surfaces(m, &feature_ids, checkout, &mut problems);
    validate_native_surfaces(m, checkout, &mut problems);
    validate_preconditions(m, checkout, &mut problems);
    validate_cross_surface_gaps(m, &surface_ids, &mut problems);

    problems
}

/// Check feature id uniqueness and return the catalog every surface answers.
fn validate_features<'a>(m: &'a Manifest, problems: &mut Vec<String>) -> BTreeSet<&'a str> {
    let mut ids = BTreeSet::new();
    for feature in &m.features {
        if !ids.insert(feature.id.as_str()) {
            problems.push(format!("duplicate feature id `{}`", feature.id));
        }
    }
    ids
}

/// Check surface id uniqueness and each surface's cells; return the ids.
fn validate_surfaces<'a>(
    m: &'a Manifest,
    feature_ids: &BTreeSet<&str>,
    checkout: &Checkout,
    problems: &mut Vec<String>,
) -> BTreeSet<&'a str> {
    let mut ids = BTreeSet::new();
    for surface in &m.surfaces {
        if !ids.insert(surface.id.as_str()) {
            problems.push(format!("duplicate surface id `{}`", surface.id));
        }
        validate_surface(surface, feature_ids, checkout, problems);
    }
    ids
}

/// Check native surface id uniqueness and that each carries a native status.
fn validate_native_surfaces(m: &Manifest, checkout: &Checkout, problems: &mut Vec<String>) {
    let mut ids = BTreeSet::new();
    for native in &m.native_surfaces {
        if !ids.insert(native.id.as_str()) {
            problems.push(format!("duplicate native surface id `{}`", native.id));
        }
        validate_evidence(
            &format!("native surface `{}`", native.id),
            &native.evidence,
            checkout,
            problems,
        );
        if !matches!(native.status, Status::Native | Status::Passthrough) {
            problems.push(format!(
                "native surface `{}` has status `{}`; expected native or passthrough",
                native.id,
                native.status.label()
            ));
        }
    }
}

/// Check that every precondition states something and cites real code.
fn validate_preconditions(m: &Manifest, checkout: &Checkout, problems: &mut Vec<String>) {
    for precondition in &m.preconditions {
        if precondition.summary.trim().is_empty() {
            problems.push(format!("precondition `{}` has an empty summary", precondition.id));
        }
        validate_evidence(
            &format!("precondition `{}`", precondition.id),
            &precondition.evidence,
            checkout,
            problems,
        );
    }
}

/// Check that cross-surface gaps name real surfaces and carry a blocker.
fn validate_cross_surface_gaps(m: &Manifest, surface_ids: &BTreeSet<&str>, problems: &mut Vec<String>) {
    for gap in &m.cross_surface_gaps {
        if gap.affects.is_empty() {
            problems.push(format!("cross-surface gap `{}` affects nothing", gap.id));
        }
        for affected in &gap.affects {
            if !surface_ids.contains(affected.as_str()) {
                problems.push(format!(
                    "cross-surface gap `{}` references unknown surface `{affected}`",
                    gap.id
                ));
            }
        }
        if gap.blocker.trim().is_empty() {
            problems.push(format!("cross-surface gap `{}` has no blocker", gap.id));
        } else if let Err(problem) = check_blocker(&gap.blocker) {
            problems.push(format!(
                "cross-surface gap `{}` blocker `{}` {problem}",
                gap.id, gap.blocker
            ));
        }
    }
}

/// Check that every filter a surface names is registered with the proxy.
fn validate_surface_filters(surface: &Surface, checkout: &Checkout, problems: &mut Vec<String>) {
    for filter in surface.filters.iter().chain(&surface.clean_rejection_requires) {
        if !checkout.filters.contains(filter) {
            problems.push(format!(
                "surface `{}` names filter `{filter}`, which is not registered in {REGISTER_REL}",
                surface.id
            ));
        }
    }
}

/// Check one surface's cells against the feature catalog and the cell rules.
fn validate_surface(surface: &Surface, feature_ids: &BTreeSet<&str>, checkout: &Checkout, problems: &mut Vec<String>) {
    validate_surface_filters(surface, checkout, problems);

    let present: BTreeSet<&str> = surface.cells.keys().map(String::as_str).collect();

    for missing in feature_ids.difference(&present) {
        problems.push(format!("surface `{}` does not classify `{missing}`", surface.id));
    }
    for unknown in present.difference(feature_ids) {
        problems.push(format!(
            "surface `{}` classifies `{unknown}`, which is not in the feature catalog",
            surface.id
        ));
    }

    for (feature, cell) in &surface.cells {
        let where_ = format!("surface `{}` feature `{feature}`", surface.id);
        validate_cell(&where_, cell, checkout, problems);
    }
}

/// Check one cell's blocker, evidence, and note against its status.
fn validate_cell(where_: &str, cell: &Cell, checkout: &Checkout, problems: &mut Vec<String>) {
    match (&cell.blocker, cell.status.is_gap()) {
        (None, true) => problems.push(format!("{where_} is a gap with no blocker")),
        (Some(blocker), true) if blocker.trim().is_empty() => {
            problems.push(format!("{where_} is a gap with an empty blocker"));
        },
        (Some(blocker), true) => {
            if let Err(problem) = check_blocker(blocker) {
                problems.push(format!("{where_} blocker `{blocker}` {problem}"));
            }
        },
        (Some(_), false) => problems.push(format!(
            "{where_} has a blocker but status `{}`; only a gap takes a blocker",
            cell.status.label()
        )),
        _ => {},
    }

    match &cell.evidence {
        Some(evidence) if !evidence.trim().is_empty() => {
            validate_evidence(where_, evidence, checkout, problems);
        },
        _ if cell.status.needs_evidence() => {
            problems.push(format!("{where_} has status `{}` but no evidence", cell.status.label()));
        },
        _ => {},
    }

    if cell.status.needs_note() && cell.note.as_ref().is_none_or(|n| n.trim().is_empty()) {
        problems.push(format!("{where_} has status `{}` but no note", cell.status.label()));
    }
}

/// Check that a blocker is a tracking issue rather than free text.
///
/// The release support report publishes blockers verbatim, so a placeholder
/// such as `TODO-ISSUE ...` would ship as a known gap with nothing to follow.
/// Only issues in this repository or in Praxis core are accepted.
fn check_blocker(blocker: &str) -> Result<(), String> {
    let number = BLOCKER_ISSUE_PREFIXES
        .iter()
        .find_map(|prefix| blocker.strip_prefix(prefix))
        .ok_or_else(|| format!("is not an issue URL under {}", BLOCKER_ISSUE_PREFIXES.join(" or ")))?;
    if !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()) && !number.starts_with('0') {
        Ok(())
    } else {
        Err("does not end in an issue number".to_owned())
    }
}

/// Check that every `;`-separated `path:lines` citation in `evidence` resolves.
fn validate_evidence(where_: &str, evidence: &str, checkout: &Checkout, problems: &mut Vec<String>) {
    for citation in evidence.split(';').map(str::trim) {
        if let Err(problem) = check_citation(citation, checkout) {
            problems.push(format!("{where_} evidence `{citation}` {problem}"));
        }
    }
}

/// Resolve one `path:lines` citation against the checkout.
///
/// A repository path must exist and every cited line must fit in the file. A
/// citation into the core protocol crate must carry the version this
/// workspace depends on. Line drift inside a file is not detected; a reader
/// still has to open the citation.
fn check_citation(citation: &str, checkout: &Checkout) -> Result<(), String> {
    let (path, lines) = citation.rsplit_once(':').ok_or("is not `path:lines`")?;

    if path.starts_with(PROTOCOL_CRATE) {
        return if path.starts_with(&checkout.protocol_prefix) {
            Ok(())
        } else {
            Err(format!("cites a {PROTOCOL_CRATE} version other than the pinned one"))
        };
    }

    let source = fs::read_to_string(checkout.root.join(path)).map_err(|_io| "names a file that does not exist")?;
    let available = source.lines().count();
    let cited = lines
        .split([',', '-'])
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_parse| "has malformed line numbers")?;
    if cited.iter().all(|line| (1..=available).contains(line)) {
        Ok(())
    } else {
        Err(format!("cites a line past the end of the file ({available} lines)"))
    }
}

// -----------------------------------------------------------------------------
// Rendering
// -----------------------------------------------------------------------------

/// Collapse a folded-scalar note onto one line so it fits a table cell.
fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Render the machine-readable sidecar consumed by the release support report.
///
/// The shape is deliberately explicit rather than a derive of the internal
/// manifest structs: the report is assembled from committed files by a Python
/// script, so this is a stable interface, not an implementation detail.
#[expect(
    clippy::too_many_lines,
    reason = "one explicit JSON object per report section is easier to audit than nested helpers"
)]
fn render_json(m: &Manifest) -> String {
    let surfaces = m
        .surfaces
        .iter()
        .map(|surface| {
            let cells = m
                .features
                .iter()
                .map(|feature| {
                    let cell = surface.cell(&feature.id);
                    serde_json::json!({
                        "feature": feature.id,
                        "label": feature.label,
                        "status": cell.status.as_str(),
                        "note": cell.note,
                        "evidence": cell.evidence,
                        "blocker": cell.blocker,
                    })
                })
                .collect::<Vec<_>>();
            serde_json::json!({
                "id": surface.id,
                "short": surface.short,
                "client_api": surface.client_api,
                "backend_api": surface.backend_api,
                "filters": surface.filters,
                "clean_rejection_requires": surface.clean_rejection_requires,
                "unknown_field_policy": surface.unknown_field_policy,
                "doc_gap": surface.doc_gap,
                "cells": cells,
            })
        })
        .collect::<Vec<_>>();

    let mut totals = std::collections::BTreeMap::new();
    for surface in &m.surfaces {
        for feature in &m.features {
            *totals.entry(surface.cell(&feature.id).status.as_str()).or_insert(0_u32) += 1;
        }
    }

    let native_surfaces = m
        .native_surfaces
        .iter()
        .map(|native| {
            serde_json::json!({
                "id": native.id,
                "client_api": native.client_api,
                "operations": native.operations,
                "status": native.status.as_str(),
                "note": native.note,
                "evidence": native.evidence,
            })
        })
        .collect::<Vec<_>>();

    let preconditions = m
        .preconditions
        .iter()
        .map(|precondition| {
            serde_json::json!({
                "id": precondition.id,
                "summary": precondition.summary,
                "evidence": precondition.evidence,
                "detail": precondition.detail,
            })
        })
        .collect::<Vec<_>>();

    let gaps = m
        .cross_surface_gaps
        .iter()
        .map(|gap| {
            serde_json::json!({
                "id": gap.id,
                "affects": gap.affects,
                "summary": gap.summary,
                "blocker": gap.blocker,
            })
        })
        .collect::<Vec<_>>();

    let features = m
        .features
        .iter()
        .map(|feature| serde_json::json!({"id": feature.id, "label": feature.label}))
        .collect::<Vec<_>>();

    let document = serde_json::json!({
        "schema_version": 1,
        "source": MANIFEST_REL,
        "conformance_claim_caveat": m.conformance_claim_caveat,
        "preconditions": preconditions,
        "features": features,
        "native_surfaces": native_surfaces,
        "surfaces": surfaces,
        "cross_surface_gaps": gaps,
        "status_totals": totals,
    });

    let mut rendered = serde_json::to_string_pretty(&document).expect("manifest is serializable");
    rendered.push('\n');
    rendered
}

/// Render the full `translation-matrix.md` document.
#[expect(clippy::too_many_lines, reason = "straight-line Markdown document template")]
fn render_doc(m: &Manifest) -> String {
    let mut out = String::new();

    writeln!(out, "# Translation Support Matrix").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "<!-- Generated by `cargo xtask translation-matrix --fix`. Do not edit"
    )
    .unwrap();
    writeln!(out, "     by hand — edit {MANIFEST_REL} and regenerate. -->").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "What Praxis AI serves natively, what it translates between dialects, and"
    )
    .unwrap();
    writeln!(out, "what it refuses.").unwrap();
    writeln!(out).unwrap();

    writeln!(out, "## Reading the matrix").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "| Status | Meaning |").unwrap();
    writeln!(out, "| --- | --- |").unwrap();
    writeln!(
        out,
        "| `native` | Praxis implements the operation locally and owns the payload. |"
    )
    .unwrap();
    writeln!(
        out,
        "| `passthrough` | Forwarded to the backend unchanged; backend semantics apply. |"
    )
    .unwrap();
    writeln!(out, "| `translated` | Converted with no semantic loss. |").unwrap();
    writeln!(
        out,
        "| `lossy` | Converted, with something approximated. The surface section says what. |"
    )
    .unwrap();
    writeln!(out, "| `rejected` | Explicit dialect-shaped error at the proxy edge. |").unwrap();
    writeln!(
        out,
        "| `gap` | Known defect: accepted and then silently ignored or silently wrong. See [Known gaps](#known-gaps). |"
    )
    .unwrap();
    writeln!(out, "| `n/a` | The client API has no such concept. |").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "`gap` is not a support level. A gap cell means the request is accepted and"
    )
    .unwrap();
    writeln!(
        out,
        "the stated behavior does not happen — treat it as unsupported until the"
    )
    .unwrap();
    writeln!(out, "linked blocker closes.").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "When a blocker closes, remove the gap or re-point it in the same change; the"
    )
    .unwrap();
    writeln!(
        out,
        "release process refuses a report whose gaps cite a blocker closed before the"
    )
    .unwrap();
    writeln!(
        out,
        "release commit (see [the release process](../developing/release.md))."
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "A cell takes the status of the feature's main path. `gap` wins whenever any"
    )
    .unwrap();
    writeln!(
        out,
        "accepted input is silently wrong and `lossy` wins whenever any accepted input"
    )
    .unwrap();
    writeln!(
        out,
        "loses information; an explicit rejection of a sub-case is recorded in the"
    )
    .unwrap();
    writeln!(out, "surface notes and does not demote the cell.").unwrap();
    writeln!(out).unwrap();

    render_preconditions(m, &mut out);
    render_matrix(m, &mut out);
    render_gaps(m, &mut out);
    render_surfaces(m, &mut out);
    render_native(m, &mut out);

    out
}

/// Render the pipeline-composition facts that qualify every cell.
fn render_preconditions(m: &Manifest, out: &mut String) {
    writeln!(out, "## Before you read the matrix").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "The cells below describe a pipeline that includes the filters named in each"
    )
    .unwrap();
    writeln!(
        out,
        "surface section. These facts change what a cell means in a given deployment."
    )
    .unwrap();
    writeln!(out).unwrap();

    for precondition in &m.preconditions {
        writeln!(out, "- **{}** — {}", precondition.id, one_line(&precondition.summary)).unwrap();
        for detail in &precondition.detail {
            writeln!(out, "  - {}", one_line(detail)).unwrap();
        }
        writeln!(out, "  - Evidence: `{}`", precondition.evidence).unwrap();
    }
    writeln!(out).unwrap();
}

/// Render the feature-by-surface table.
fn render_matrix(m: &Manifest, out: &mut String) {
    writeln!(out, "## Matrix").unwrap();
    writeln!(out).unwrap();

    write!(out, "| Feature |").unwrap();
    for surface in &m.surfaces {
        write!(out, " {} |", surface.short).unwrap();
    }
    writeln!(out).unwrap();

    write!(out, "| --- |").unwrap();
    for _ in &m.surfaces {
        write!(out, " --- |").unwrap();
    }
    writeln!(out).unwrap();

    for feature in &m.features {
        write!(out, "| {} |", feature.label).unwrap();
        for surface in &m.surfaces {
            let status = surface.cell(&feature.id).status;
            if status.is_gap() {
                write!(out, " [`gap`](#known-gaps) |").unwrap();
            } else {
                write!(out, " `{}` |", status.label()).unwrap();
            }
        }
        writeln!(out).unwrap();
    }
    writeln!(out).unwrap();
}

/// Render every gap cell and every cross-surface defect.
fn render_gaps(m: &Manifest, out: &mut String) {
    writeln!(out, "## Known gaps").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "Behavior Praxis does not provide despite accepting the request. These are"
    )
    .unwrap();
    writeln!(out, "defects, not support levels.").unwrap();
    writeln!(out).unwrap();

    render_cross_surface_gaps(m, out);
    render_per_surface_gaps(m, out);
}

/// Render defects recorded once because they span several surfaces.
fn render_cross_surface_gaps(m: &Manifest, out: &mut String) {
    writeln!(out, "### Spanning several surfaces").unwrap();
    writeln!(out).unwrap();
    for gap in &m.cross_surface_gaps {
        writeln!(out, "- **{}** — {}", gap.id, one_line(&gap.summary)).unwrap();
        writeln!(out, "  - Affects: {}", gap.affects.join(", ")).unwrap();
        writeln!(out, "  - Blocker: {}", gap.blocker).unwrap();
    }
    writeln!(out).unwrap();
}

/// Render one row per gap cell, grouped by surface.
fn render_per_surface_gaps(m: &Manifest, out: &mut String) {
    writeln!(out, "### Per surface").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "| Surface | Feature | Gap | Blocker |").unwrap();
    writeln!(out, "| --- | --- | --- | --- |").unwrap();
    for surface in &m.surfaces {
        for feature in &m.features {
            let cell = surface.cell(&feature.id);
            if !cell.status.is_gap() {
                continue;
            }
            writeln!(
                out,
                "| {} | {} | {} | {} |",
                surface.short,
                feature.label,
                one_line(cell.note.as_deref().unwrap_or_default()),
                cell.blocker.as_deref().unwrap_or_default(),
            )
            .unwrap();
        }
    }
    writeln!(out).unwrap();
}

/// Render the per-surface detail sections.
fn render_surfaces(m: &Manifest, out: &mut String) {
    writeln!(out, "## Surfaces").unwrap();
    writeln!(out).unwrap();

    for surface in &m.surfaces {
        render_surface_header(surface, out);
        render_surface_table(m, surface, out);
    }
}

/// Render one surface's filters, rejection preconditions, and policies.
fn render_surface_header(surface: &Surface, out: &mut String) {
    writeln!(out, "### {} to {}", surface.client_api, surface.backend_api).unwrap();
    writeln!(out).unwrap();
    writeln!(out, "- Filters: {}", surface.filters.join(", ")).unwrap();
    if surface.clean_rejection_requires.is_empty() {
        writeln!(out, "- Dialect-shaped rejection: emitted by the translator itself.").unwrap();
    } else {
        writeln!(
            out,
            "- Dialect-shaped rejection also requires: {}",
            surface.clean_rejection_requires.join(", ")
        )
        .unwrap();
    }
    writeln!(
        out,
        "- Unrecognized fields: {}",
        one_line(&surface.unknown_field_policy)
    )
    .unwrap();
    if let Some(doc_gap) = &surface.doc_gap {
        writeln!(out, "- Documentation gap: {}", one_line(doc_gap)).unwrap();
    }
    writeln!(out).unwrap();
}

/// Render one surface's full feature table.
fn render_surface_table(m: &Manifest, surface: &Surface, out: &mut String) {
    writeln!(out, "| Feature | Status | Notes | Evidence |").unwrap();
    writeln!(out, "| --- | --- | --- | --- |").unwrap();
    for feature in &m.features {
        let cell = surface.cell(&feature.id);
        let evidence = cell.evidence.as_deref().map_or_else(String::new, |e| format!("`{e}`"));
        writeln!(
            out,
            "| {} | `{}` | {} | {} |",
            feature.label,
            cell.status.label(),
            one_line(cell.note.as_deref().unwrap_or_default()),
            evidence,
        )
        .unwrap();
    }
    writeln!(out).unwrap();
}

/// Render the native-surface table and the conformance caveat.
fn render_native(m: &Manifest, out: &mut String) {
    writeln!(out, "## Native surfaces").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "| Surface | Operations | Status | Notes | Evidence |").unwrap();
    writeln!(out, "| --- | --- | --- | --- | --- |").unwrap();
    for native in &m.native_surfaces {
        let operations = native.operations.map_or_else(|| "—".to_owned(), |n| n.to_string());
        writeln!(
            out,
            "| {} | {operations} | `{}` | {} | `{}` |",
            native.client_api,
            native.status.label(),
            one_line(&native.note),
            native.evidence,
        )
        .unwrap();
    }
    writeln!(out).unwrap();
    writeln!(out, "{}", one_line(&m.conformance_claim_caveat)).unwrap();
}

// -----------------------------------------------------------------------------
// Paths
// -----------------------------------------------------------------------------

/// Resolve the workspace root from this crate's manifest directory.
fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask crate always has a parent directory")
        .to_path_buf()
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::expect_used, reason = "tests")]
mod tests {
    use super::*;

    #[test]
    fn blocker_accepts_ai_and_core_issue_urls() {
        assert!(check_blocker("https://github.com/praxis-proxy/ai/issues/2044").is_ok());
        assert!(check_blocker("https://github.com/praxis-proxy/praxis/issues/1564").is_ok());
    }

    #[test]
    fn blocker_rejects_placeholder_text() {
        let problem = check_blocker("TODO-ISSUE emit terminal events at end-of-stream").unwrap_err();
        assert!(problem.contains("is not an issue URL"), "{problem}");
    }

    #[test]
    fn blocker_rejects_other_repositories_and_link_kinds() {
        for blocker in [
            "https://github.com/praxis-proxy/conventions/issues/1",
            "https://github.com/praxis-proxy/ai/pull/1591",
            "http://github.com/praxis-proxy/ai/issues/2044",
            "#2044",
        ] {
            assert!(check_blocker(blocker).is_err(), "{blocker} should be rejected");
        }
    }

    #[test]
    fn blocker_rejects_missing_or_malformed_issue_numbers() {
        for blocker in [
            "https://github.com/praxis-proxy/ai/issues/",
            "https://github.com/praxis-proxy/ai/issues/abc",
            "https://github.com/praxis-proxy/ai/issues/12#issuecomment-3",
            "https://github.com/praxis-proxy/ai/issues/012",
            "https://github.com/praxis-proxy/ai/issues/12 ",
        ] {
            assert_eq!(
                check_blocker(blocker).unwrap_err(),
                "does not end in an issue number",
                "{blocker}"
            );
        }
    }
}
