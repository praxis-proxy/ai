// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors


//! Exercise the production server entry point in separate child processes.
//! No client requests are sent until each accounting monitor reports ready.

use std::{
    io::{Read as _, Write as _},
    process::{Child, Command, Stdio},
};

use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

use super::*;

/// Own and reap only the test child, including on assertion failure.
struct Replica(Child);

impl Drop for Replica {
    fn drop(&mut self) {
        let _stopped = self.0.kill();
        let _reaped = self.0.wait();
    }
}

impl Replica {
    /// Use the test executable as a thin launcher so no installed binary or
    /// development path is required. The generated config travels on stdin.
    async fn start(yaml: &str) -> Self {
        let health = format!("127.0.0.1:{}", free_port());
        let mut worker = Self(
            Command::new(std::env::current_exe().unwrap())
                .args(["--ignored", "replicas_share_the_last_reservation", "--nocapture"])
                .env("PRAXIS_TEST_REPLICA", "1")
                .env("PRAXIS_USAGE_READINESS_ADDR", &health)
                .stdout(Stdio::null())
                .stdin(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        worker.0.stdin.take().unwrap().write_all(yaml.as_bytes()).unwrap();
        loop {
            assert!(
                worker.0.try_wait().unwrap().is_none(),
                "replica stopped before readiness"
            );
            if let Ok(mut socket) = TcpStream::connect(&health).await {
                socket
                    .write_all(b"GET /ready HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                    .await
                    .unwrap();
                let mut status = [0; 12];
                socket.read_exact(&mut status).await.unwrap();
                if status.ends_with(b"200") {
                    return worker;
                }
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

/// One provider round trip yields a terminal receipt. A losing replica must
/// reject at admission and cannot even start another provider TLS handshake.
async fn provider(listener: &TcpListener, certs: &TestCertificates) {
    let (stream, _) = listener.accept().await.unwrap();
    let mut socket = Box::pin(accept_provider(&acceptor(certs), stream)).await.unwrap();
    assert!(
        socket.next().await.unwrap().unwrap().is_text(),
        "receive the single winning turn"
    );
    for event in [
        json!({"type":"response.created","response":{"id":"one"}}),
        json!({"type":"response.completed","response":{"id":"one","usage":{"total_tokens":17}}}),
    ] {
        socket.send(Message::text(event.to_string())).await.unwrap();
    }
}

/// Return whether the client received a completed response.
async fn caller(certs: &TestCertificates, port: u16, token: &str, id: &str) -> bool {
    let mut socket = Box::pin(dial(
        &format!("127.0.0.1:{port}"),
        certs.raw_tls_client_config(),
        Some(token.to_owned()),
    ))
    .await
    .unwrap();
    socket
        .send(Message::text(
            json!({"type":"response.create","model":"example-model","input":"hello","event_id":id}).to_string(),
        ))
        .await
        .unwrap();
    let first = socket.next().await.unwrap().unwrap();
    if first.to_text().unwrap().contains("budget_exhausted") {
        return false;
    }
    assert!(first.to_text().unwrap().contains("response.created"), "{first:?}");
    assert!(
        socket
            .next()
            .await
            .unwrap()
            .unwrap()
            .to_text()
            .unwrap()
            .contains("response.completed"),
        "finish the winning turn"
    );
    true
}

#[test]
#[ignore = "requires a disposable PostgreSQL database and schema"]
fn replicas_share_the_last_reservation() {
    if std::env::var_os("PRAXIS_TEST_REPLICA").is_some() {
        let mut yaml = String::new();
        std::io::stdin().read_to_string(&mut yaml).unwrap();
        praxis_ai::run_server(praxis_core::config::Config::from_yaml(&yaml).unwrap(), None);
    }
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        timeout(Duration::from_secs(50), Box::pin(race())).await.unwrap();
    });
}

/// A completion at 17 units leaves 13, too little to reserve another 30.
async fn race() {
    let dir = tempfile::tempdir().unwrap();
    let certs = TestCertificates::generate();
    let key = issuer(dir.path());
    let clock = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let project = format!("race-{}", clock.as_nanos());
    let now = clock.as_secs();
    let token = sign(
        &key,
        &json!({"iss":"https://issuer.example.org","aud":"praxis","sub":"support-agent",
        "jti":"race","iat":now,"exp":now+120,"tenant":"north","project":project,"roles":["inference"]}),
    );
    fs::write(
        dir.path().join("revocations.json"),
        json!({"issuer":"https://issuer.example.org",
        "valid_until":now+120,"jtis":[],"subjects":[]})
        .to_string(),
    )
    .unwrap();
    let backend = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let config = |port| {
        setup(
            &certs,
            dir.path(),
            backend.local_addr().unwrap().port(),
            &project,
            ("localhost", port),
        )
        .replace("subject: 10000", "subject: 30")
    };
    // Terminate the first server during TLS setup. Simulate the recovery
    // delay on this isolated project. The replacement must repair the hold
    // at startup before it can receive any client traffic.
    let pool = Box::pin(database()).await;
    let port = free_port();
    Box::pin(abandon(&certs, &token, &backend, port, config(port))).await;
    Box::pin(age(&pool, &project)).await;
    let left = free_port();
    let _first = Box::pin(Replica::start(&config(left))).await;
    Box::pin(assert_refund(&pool, &project)).await;
    let right = free_port();
    let _second = Box::pin(Replica::start(&config(right))).await;
    let (a, b, ()) = tokio::join!(
        Box::pin(caller(&certs, left, &token, "a55933d2-5dce-4cf0-ab19-6cdc5bc293e4")),
        Box::pin(caller(&certs, right, &token, "b679bb3b-f50f-41af-b113-236fd7912806")),
        Box::pin(provider(&backend, &certs))
    );
    assert_ne!(a, b, "exactly one replica must admit the final turn");
    assert!(
        timeout(Duration::from_millis(150), backend.accept()).await.is_err(),
        "no losing replica can reach the provider"
    );
    Box::pin(assert_receipts(&pool, &project)).await;
}

/// Verify recovery and the winning debit after all three network actors finish.
async fn assert_receipts(pool: &sqlx::PgPool, project: &str) {
    let receipts: Vec<(i64, i64, bool)> =
        sqlx::query_as("SELECT charged,revision,final FROM praxis_usage.operations WHERE project=$1 ORDER BY id")
            .bind(project)
            .fetch_all(pool)
            .await
            .unwrap();
    assert_eq!(
        receipts,
        vec![(0, 1, true), (17, 1, true)],
        "only the winning receipt spends budget"
    );
}

/// Stop only the isolated test process after it has connected to the provider.
async fn abandon(certs: &TestCertificates, token: &str, backend: &TcpListener, failed_port: u16, yaml: String) {
    let failed = Box::pin(Replica::start(&yaml)).await;
    let mut interrupted = Box::pin(caller(
        certs,
        failed_port,
        token,
        "51daec8b-6338-4fcf-b31e-24349136b82d",
    ));
    let (pending, _) = tokio::select! {
        accepted = backend.accept() => accepted.unwrap(),
        result = &mut interrupted => panic!("unexpected dispatch {result}"),
    };
    drop(failed);
    drop(interrupted);
    drop(pending);
}

async fn age(pool: &sqlx::PgPool, project: &str) {
    assert_eq!(sqlx::query("UPDATE praxis_usage.operations SET created_at=now()-interval '6 minutes' WHERE project=$1 AND NOT final AND NOT dispatched")
        .bind(project).execute(pool).await.unwrap().rows_affected(), 1, "age one unused reservation");
}

/// A replacement replica repairs the unused hold before its first request.
async fn assert_refund(pool: &sqlx::PgPool, project: &str) {
    let recovered: (i64, bool) = sqlx::query_as("SELECT charged,final FROM praxis_usage.operations WHERE project=$1")
        .bind(project)
        .fetch_one(pool)
        .await
        .unwrap();
    assert_eq!(recovered, (0, true), "a new replica refunds the unclaimed hold");
}
