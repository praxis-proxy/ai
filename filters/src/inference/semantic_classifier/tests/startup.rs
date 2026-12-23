// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Fresh-process OS thread-denial regression; no Rayon operation precedes READY.

use super::*;

#[test]
#[ignore = "requires Linux, Python 3 and the verified pinned ModelCar"]
fn real_model_rayon_startup_failure() {
    let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/test-classifier-startup.py");
    let output = std::process::Command::new("python3")
        .arg(script)
        .arg(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "inference::semantic_classifier::tests::startup::rayon_startup_child",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("PRAXIS_CLASSIFIER_STARTUP_CHILD", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
#[ignore = "child process driven by real_model_rayon_startup_failure"]
fn rayon_startup_child() {
    assert_eq!(std::env::var("PRAXIS_CLASSIFIER_STARTUP_CHILD").as_deref(), Ok("1"));
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(check_startup());
}

/// Coordinate real OS denial/restoration with the Python parent, without test hooks.
#[expect(clippy::too_many_lines, reason = "one fresh-process denial and retry protocol")]
#[expect(clippy::print_stdout, reason = "child protocol completion marker")]
async fn check_startup() {
    use praxis_filter::{FilterEntry, FilterPipeline};
    let dir = std::env::var("EMBEDDED_CLASSIFIER_MODEL_DIR").unwrap();
    let cfg = serde_json::json!({"filter":"semantic_classifier", "model_dir":dir,
        "expected_digest":resident::QUALIFIED_DIGEST, "workers":4, "queue_bound":4,
        "timeout_ms":500, "context_completeness":"full"});
    let mut entries: Vec<FilterEntry> = vec![serde_json::from_value(cfg.clone()).unwrap()];
    let (registry, previous) = executor::tests::previous_pipeline();
    executor::tests::assert_previous_serves(&previous).await;
    checkpoint("CLASSIFIER_STARTUP_READY", "deny");
    let error = FilterPipeline::build(&mut entries, &registry)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("cannot start Rayon pool"), "{error}");
    executor::tests::assert_previous_serves(&previous).await;
    {
        let slot = resident::RESIDENT.lock().unwrap();
        assert!(slot.0.upgrade().is_none() && slot.1.upgrade().is_none());
        drop(slot);
    }
    checkpoint("CLASSIFIER_STARTUP_REJECTED", "retry");
    let enabled = FilterPipeline::build(&mut entries, &registry).unwrap();
    assert!(enabled.contains_filter("semantic_classifier"));
    executor::tests::assert_previous_serves(&previous).await;
    let filter = SemanticClassifierFilter::from_config(&serde_yaml::to_value(cfg).unwrap()).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = crate::test_utils::make_filter_context(&request);
    let mut body = Some(Bytes::from_static(
        br#"{"messages":[{"role":"user","content":"What is the capital of France?"}]}"#,
    ));
    assert!(matches!(
        filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    assert!(matches!(
        ctx.extensions.get::<ComplexityEvidence>(),
        Some(ComplexityEvidence::Classified(_))
    ));
    // This succeeds only if load, warmup and real inference left the global pool untouched.
    rayon::ThreadPoolBuilder::new().num_threads(1).build_global().unwrap();
    println!("CLASSIFIER_STARTUP_RETRY_OK");
}

/// Flush each marker before waiting; the parent applies limits while we are paused.
#[expect(
    clippy::print_stdout,
    clippy::disallowed_methods,
    reason = "fresh child uses parent-controlled pipes, never interactive serving input"
)]
fn checkpoint(marker: &str, expected: &str) {
    use std::io::Write as _;
    println!("\n{marker}");
    std::io::stdout().flush().unwrap();
    let mut command = String::new();
    std::io::stdin().read_line(&mut command).unwrap();
    assert_eq!(command.trim(), expected);
}
