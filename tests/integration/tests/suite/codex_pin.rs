// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Offline agreement checks for the pinned Codex CLI.
//!
//! The Codex acceptance modules are feature-gated, so these checks live apart
//! from them and run on every PR with no executable present. They keep
//! `tests/integration/fixtures/codex-cli/pin.toml`, [`CODEX_PINNED_VERSION`],
//! the checksum fixture, and every CI `CODEX_VERSION` in agreement.

use super::{
    harness::CODEX_PINNED_VERSION,
    opencode::{fixture_path, pin_value_in, repo_root, workflow_job},
};

/// The Codex pin manifest, relative to this crate's `fixtures/` directory.
const PIN_MANIFEST: &str = "codex-cli/pin.toml";

/// Read one scalar value from the Codex pin manifest.
fn pin_value(key: &str) -> String {
    pin_value_in(PIN_MANIFEST, key)
}

/// Read `key` from the `[codex.default_profile_fixtures."<fixture>"]` table.
///
/// [`pin_value`] returns the first matching line in the whole manifest, and
/// every fixture table repeats the same keys, so this scopes the scan to one
/// table.
fn default_profile_fixture_value(fixture: &str, key: &str) -> String {
    let manifest = std::fs::read_to_string(fixture_path(PIN_MANIFEST)).expect("pin manifest should be readable");
    let header = format!("[codex.default_profile_fixtures.\"{fixture}\"]");
    let needle = format!("{key} =");
    let line = manifest
        .lines()
        .map(str::trim)
        .skip_while(|line| *line != header)
        .skip(1)
        .take_while(|line| !line.starts_with('['))
        .find(|line| line.starts_with(&needle))
        .unwrap_or_else(|| panic!("pin manifest should declare {key} under {header}"));
    line.split_once('=')
        .expect("a pin line should contain =")
        .1
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .to_owned()
}

#[test]
fn pin_toml_version_matches_harness_const() {
    assert_eq!(
        pin_value("version"),
        CODEX_PINNED_VERSION,
        "the pin manifest and CODEX_PINNED_VERSION must agree; a bump must update both"
    );
    assert_eq!(
        pin_value("version_output"),
        format!("codex-cli {CODEX_PINNED_VERSION}"),
        "the manifest's version_output must name the pinned version"
    );
}

#[test]
fn checksum_fixture_names_the_pinned_release_archive() {
    // Every Codex lane verifies the downloaded archive against this file, so a
    // version bump that forgets it fails here rather than as a checksum
    // mismatch in CI.
    let platform = pin_value("platform");
    let archive = pin_value("archive");
    assert_eq!(
        archive,
        format!("codex-{platform}.tar.gz"),
        "the manifest should name the platform archive"
    );

    let relative = format!("codex-cli/{CODEX_PINNED_VERSION}-{platform}.sha256");
    let line = std::fs::read_to_string(fixture_path(&relative))
        .unwrap_or_else(|error| panic!("fixtures/{relative} should exist for the pinned version: {error}"));
    let (digest, file) = line
        .trim()
        .split_once("  ")
        .expect("the checksum fixture should be in `sha256sum` format");
    assert_eq!(digest.len(), 64, "the checksum should be a sha256 hex digest: {digest}");
    assert!(
        digest.chars().all(|c| c.is_ascii_hexdigit()),
        "the checksum should be hex: {digest}"
    );
    assert_eq!(file, archive, "the checksum should name the archive the lanes download");
}

#[test]
fn websocket_recording_matches_the_pinned_version() {
    // The WebSocket lane replays a recording of the pinned client's wire
    // protocol. `bump-pins` carries the old recording forward with metadata
    // naming the version its shapes came from (a bare rename would misstate
    // that provenance); the lane then replays it against the new binary, and a
    // failure there means recapturing it by hand.
    let relative = format!("openai/responses/websocket-codex-{CODEX_PINNED_VERSION}.json");
    assert!(
        fixture_path(&relative).is_file(),
        "fixtures/{relative} should exist; recapture the Codex WebSocket fixture for the pinned version"
    );
}

#[test]
fn codex_lanes_are_wired_in_ci() {
    // Each Codex job derives every path, URL, and version assertion from its
    // job-level CODEX_VERSION, so that env is the only workflow site. Any other
    // literal occurrence of the version is a site a bump would miss.
    let pinned = format!("CODEX_VERSION: \"{CODEX_PINNED_VERSION}\"");
    for (workflow, jobs) in [
        ("integration.yaml", &["codex-http", "codex-websocket"][..]),
        ("vllm-integration.yaml", &["vllm-gpu-codex-acceptance"][..]),
    ] {
        let path = repo_root().join(".github/workflows").join(workflow);
        let yaml = std::fs::read_to_string(&path).expect("workflow should be readable");
        for job in jobs {
            assert_eq!(
                workflow_job(&yaml, job).matches(&pinned).count(),
                1,
                "the `{job}` job in {} must set {pinned:?} once",
                path.display()
            );
        }
        assert_eq!(
            yaml.matches(CODEX_PINNED_VERSION).count(),
            jobs.len(),
            "{} must not hardcode the Codex version outside each Codex job's CODEX_VERSION",
            path.display()
        );
    }
}

/// The `codex-http` job must run the prebuilt suite binary inside its
/// loopback-only namespace, never cargo.
///
/// `sudo`'s environment reset drops `CARGO_PROFILE_DEV_DEBUG` inside the
/// namespace, so a `cargo test` there rebuilds the whole workspace against
/// different fingerprints. That second full build once pushed the job past its
/// timeout after every test had already passed. Mirrors the OpenCode and pi
/// lane-wiring checks.
#[test]
fn codex_http_lane_runs_the_prebuilt_suite_binary() {
    let path = repo_root().join(".github/workflows/integration.yaml");
    let yaml = std::fs::read_to_string(&path).expect("workflow should be readable");
    let job = workflow_job(&yaml, "codex-http");
    for needle in [
        // The build step resolves the suite executable outside the namespace.
        "--no-run --message-format=json-render-diagnostics",
        // The handoff: the build exports the path, the isolated step passes it
        // in as its last argument and binds it to run the prebuilt binary.
        // Each piece is asserted on its own so removing any one fails here.
        "PRAXIS_CODEX_SUITE_BIN=$suite_bin",
        r#""$PRAXIS_CODEX_SUITE_BIN""#,
        "suite_bin=\"$6\"",
        r#"\"$suite_bin\" codex_http::"#,
        r#"\"$suite_bin\" codex_faults::"#,
        r#""$suite_bin" examples::openai_agentic_loop::codex_termination::pinned_codex_guardrail_ --list"#,
        r#"\"$suite_bin\" examples::openai_agentic_loop::codex_termination::pinned_codex_guardrail_ \"#,
    ] {
        assert!(job.contains(needle), "the codex-http job must contain {needle:?}");
    }
    assert_eq!(
        job.matches("cargo test ").count(),
        1,
        "the codex-http job must invoke cargo exactly once, for the build outside the namespace"
    );
}

/// The live web-search steps must propagate the candidate marker to the test.
///
/// Both search steps run on a candidate dispatch when `codex_search_only` is
/// set, and `codex_web_search.sh` re-executes the suite binary through `sudo`,
/// which resets the environment. The candidate marker only reaches
/// `CodexLiveConfig::candidate` when the workflow step exports it AND the
/// script's `--preserve-env` list carries it. Without both, a candidate
/// search-only dispatch parses `candidate: false`, so
/// `allows_web_search_xfail` would grade the qwen3-8B citation fallback as a
/// valid qualification instead of enforcing the exact-citation assertion the
/// candidate lane promises.
#[test]
fn candidate_flag_reaches_the_live_search_steps() {
    let path = repo_root().join(".github/workflows/vllm-integration.yaml");
    let yaml = std::fs::read_to_string(&path).expect("workflow should be readable");
    let job = workflow_job(&yaml, "vllm-gpu-codex-acceptance");
    for step_name in [
        "Run Codex live web search (native)",
        "Run Codex live web search (translated)",
    ] {
        let step = workflow_step(&job, step_name);
        assert!(
            step.contains("PRAXIS_TEST_CODEX_CANDIDATE: ${{ env.CODEX_CANDIDATE }}"),
            "the `{step_name}` step must export PRAXIS_TEST_CODEX_CANDIDATE so a candidate \
             dispatch keeps the full exact-citation assertion"
        );
    }
    let script = std::fs::read_to_string(repo_root().join(".github/scripts/codex_web_search.sh"))
        .expect("codex_web_search.sh should be readable");
    let preserved = script
        .lines()
        .find_map(|line| line.trim_start().strip_prefix("sudo --preserve-env="))
        .map(|rest| {
            rest.trim_end()
                .strip_suffix('\\')
                .unwrap_or_else(|| rest.trim_end())
                .trim()
        })
        .unwrap_or_else(|| panic!("codex_web_search.sh must run the suite binary through `sudo --preserve-env=...`"));
    assert!(
        preserved
            .split(',')
            .map(str::trim)
            .any(|entry| entry == "PRAXIS_TEST_CODEX_CANDIDATE"),
        "codex_web_search.sh's `sudo --preserve-env` list must carry PRAXIS_TEST_CODEX_CANDIDATE across \
         the sudo boundary; preserved entries: {preserved:?}"
    );
}

/// The text of the step named `name` in a workflow job, from its `- name:` line
/// up to the job's next step.
fn workflow_step(job: &str, name: &str) -> String {
    let header = format!("- name: {name}");
    let mut lines = job.lines().skip_while(|line| line.trim() != header);
    let first = lines
        .next()
        .unwrap_or_else(|| panic!("job should have a step named {name:?}"));
    let step_indent = first.len() - first.trim_start().len();
    let body = lines.take_while(|line| {
        let indent = line.len() - line.trim_start().len();
        line.trim().is_empty() || indent > step_indent
    });
    std::iter::once(first).chain(body).collect::<Vec<_>>().join("\n")
}

#[test]
fn default_profile_fixtures_are_captured_and_recorded() {
    // Offline client-tool compatibility tests load these captures of the
    // pinned client's first request. Each must be checked in with provenance
    // naming the version it came from; recapture with the ignored tests in
    // `codex_default_profile_capture`.
    for fixture in [
        "default-profile-first-request.json",
        "default-profile-mcp-first-request.json",
    ] {
        let relative = format!("codex-cli/{fixture}");
        assert!(
            fixture_path(&relative).is_file(),
            "fixtures/{relative} should exist; capture it with codex_default_profile_capture"
        );
        for key in ["captured_with_version", "capture_method"] {
            assert!(
                !default_profile_fixture_value(fixture, key).is_empty(),
                "{fixture} should record {key}"
            );
        }
        assert_eq!(
            default_profile_fixture_value(fixture, "sanitized"),
            "true",
            "{fixture} should be recorded as sanitized"
        );
    }
}
