// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Exercise a signed access token through the real upgrade and a TLS provider.
//! Keys exist only for this test and are never written into the repository.

mod replicas;

use std::{
    fs,
    path::Path,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD as BASE64};
use futures::{SinkExt as _, StreamExt as _};
use openssl::{
    hash::MessageDigest,
    pkey::{PKey, Private},
    rsa::Rsa,
    sign::Signer,
};
use praxis_test_utils::{TestCertificates, example_config_path, free_port, start_tls_proxy};
use serde_json::{Value, json};
use tokio::{
    net::{TcpListener, TcpStream},
    time::timeout,
};
use tokio_tungstenite::{
    client_async,
    tungstenite::{
        Message,
        client::IntoClientRequest as _,
        handshake::server::{Request, Response},
    },
};

/// Create an independent issuer with a public JWKS.
fn issuer(path: &Path) -> PKey<Private> {
    let rsa = Rsa::generate(2048).unwrap();
    let set = json!({"keys":[{"kid":"a","alg":"RS256","kty":"RSA","use":"sig",
        "n":BASE64.encode(rsa.n().to_vec()),"e":BASE64.encode(rsa.e().to_vec())}]});
    fs::write(path.join("jwks.json"), set.to_string()).unwrap();
    PKey::from_rsa(rsa).unwrap()
}

/// Sign the exact compact input the server receives.
fn sign(key: &PKey<Private>, claims: &Value) -> String {
    let header = BASE64.encode(br#"{"alg":"RS256","kid":"a","typ":"at+jwt"}"#);
    let message = format!("{header}.{}", BASE64.encode(claims.to_string()));
    let mut signer = Signer::new(MessageDigest::sha256(), key).unwrap();
    let bytes = signer.sign_oneshot_to_vec(message.as_bytes()).unwrap();
    format!("{message}.{}", BASE64.encode(bytes))
}

/// The provider presents a server certificate from the fixture CA.
fn acceptor(certs: &TestCertificates) -> tokio_rustls::TlsAcceptor {
    let pem = fs::read(&certs.key_path).unwrap();
    let key = rustls_pemfile::private_key(&mut pem.as_slice()).unwrap().unwrap();
    let tls = rustls::ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(vec![certs.server_cert_der.clone().into()], key)
        .unwrap();
    tokio_rustls::TlsAcceptor::from(Arc::new(tls))
}

/// Use the shipped WSS example with isolated ports and a disposable issuer.
fn setup(certs: &TestCertificates, dir: &Path, port: u16, project: &str, endpoint: (&str, u16)) -> String {
    let (sni, listener) = endpoint;
    let mut yaml = fs::read_to_string(example_config_path("responses-websocket-oidc.yaml"))
        .unwrap()
        .replace("/etc/praxis/tls/tls.crt", certs.cert_path.to_str().unwrap())
        .replace("/etc/praxis/tls/tls.key", certs.key_path.to_str().unwrap())
        .replace("/etc/praxis/tls/provider-ca.crt", certs.ca_cert_path.to_str().unwrap())
        .replace("/etc/praxis/identity", dir.to_str().unwrap())
        .replace("127.0.0.1:8443", &format!("127.0.0.1:{listener}"))
        .replace("provider.example.org:443", &format!("127.0.0.1:{port}"))
        .replace("provider.example.org", sni)
        .replace("project: support", &format!("project: {project}"))
        .replace("env_var: PRAXIS_PROVIDER_KEY", "value: test-provider")
        .replace("reserve_tokens: 1000", "reserve_tokens: 30");
    yaml.push_str("\ninsecure_options:\n  allow_private_endpoints: true\n  allow_private_upstreams: true\n");
    yaml
}

#[test]
#[ignore = "requires PRAXIS_USAGE_DATABASE_URL and the PostgreSQL accounting schema"]
fn signed_upgrade_checks_claims_wss_credentials_limits_and_revocation() {
    exercise("localhost", Scenario::Streaming);
}

#[test]
#[ignore = "requires PRAXIS_USAGE_DATABASE_URL and the PostgreSQL accounting schema"]
fn provider_hostname_mismatch_fails_before_upgrade() {
    exercise("wrong.example.org", Scenario::Streaming);
}

/// Hold the provider TLS handshake open until revocation cancels the turn.
/// The database check is independent of client-visible socket closure.
#[test]
#[ignore = "requires a disposable PostgreSQL database and schema"]
fn revocation_before_dispatch_refunds_the_entire_hold() {
    exercise("localhost", Scenario::BeforeDispatch);
}

/// Hold the operation row lock until the session has been revoked while
/// recording a terminal usage report. The independent settlement must finish.
#[test]
#[ignore = "requires a disposable PostgreSQL database and schema"]
fn revocation_during_settlement_keeps_the_provider_total() {
    exercise("localhost", Scenario::Settlement);
}

/// A terminal can report valid usage even if its snapshot exceeds the byte cap.
#[test]
#[ignore = "requires a disposable PostgreSQL database and schema"]
fn withheld_terminal_settles_provider_total() {
    exercise("localhost", Scenario::Withheld);
}

/// Hold the ledger row longer than the driver's lock timeout.
#[test]
#[ignore = "requires a disposable PostgreSQL database and schema"]
fn observation_retries_after_lock_timeout() {
    exercise("localhost", Scenario::Contention);
}

#[derive(Clone, Copy)]
enum Scenario {
    Revocation,
    Withheld,
    Contention,
    Streaming,
    BeforeDispatch,
    Settlement,
}

/// Read the committed balance on a separate connection. No reconciliation
/// runs in the test process while waiting for the detached settlement.
async fn assert_settled(project: &str, id: &str, expected: i64, sent: bool) {
    let pool = Box::pin(database()).await;
    timeout(Duration::from_secs(4), async {
        loop {
            let (reserved, charged, dispatched, finalized, revision): (i64,i64,bool,bool,i64) =
                sqlx::query_as("SELECT reserved, charged, dispatched, final, revision FROM praxis_usage.operations WHERE project=$1 AND operation_key=$2::text::uuid")
                .bind(project).bind(id).fetch_one(&pool).await.unwrap();
            assert_eq!(dispatched, sent, "dispatch state matches the provider boundary");
            if finalized {
                assert_eq!((reserved, charged, revision), (30, expected, 1), "finalize the exact amount once");
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }).await.unwrap();
}

/// Validate the handshake through the provider callback contract.
struct CheckHeaders;

impl tokio_tungstenite::tungstenite::handshake::server::Callback for CheckHeaders {
    fn on_request(
        self,
        request: &Request,
        response: Response,
    ) -> Result<Response, tokio_tungstenite::tungstenite::handshake::server::ErrorResponse> {
        assert_eq!(
            request.headers()["authorization"],
            "Bearer test-provider",
            "send the configured provider credential"
        );
        assert_eq!(
            request.uri().path(),
            "/v1/responses",
            "upgrade only the configured path"
        );
        Ok(response)
    }
}

/// Keep TLS and upgrade state off the async caller's stack. All three
/// client fixtures use the same verified TLS handshake and request path.
type ClientSocket = Box<tokio_tungstenite::WebSocketStream<Box<tokio_rustls::client::TlsStream<TcpStream>>>>;
type ProviderSocket = Box<tokio_tungstenite::WebSocketStream<Box<tokio_rustls::server::TlsStream<TcpStream>>>>;

pub(super) async fn dial(
    addr: &str,
    config: Arc<rustls::ClientConfig>,
    token: Option<String>,
) -> Result<ClientSocket, u16> {
    let connector = tokio_rustls::TlsConnector::from(config);
    let tcp = TcpStream::connect(addr).await.unwrap();
    let tls = Box::pin(connector.connect("localhost".try_into().unwrap(), tcp))
        .await
        .unwrap();
    let mut request = "wss://localhost/v1/responses".into_client_request().unwrap();
    if let Some(token) = token {
        request
            .headers_mut()
            .insert("authorization", format!("Bearer {token}").parse().unwrap());
    }
    match Box::pin(client_async(request, Box::new(tls))).await {
        Ok((wire, _)) => Ok(Box::new(wire)),
        Err(tokio_tungstenite::tungstenite::Error::Http(response)) => Err(response.status().as_u16()),
        Err(error) => panic!("unexpected handshake failure {error}"),
    }
}

/// Accept the peer only after TLS and provider credential validation.
async fn accept_provider(tls: &tokio_rustls::TlsAcceptor, stream: TcpStream) -> std::io::Result<ProviderSocket> {
    let verified = Box::pin(tls.accept(stream)).await?;
    let socket = Box::pin(tokio_tungstenite::accept_hdr_async(Box::new(verified), CheckHeaders))
        .await
        .unwrap();
    Ok(Box::new(socket))
}

/// Open a connection to the disposable acceptance database.
async fn database() -> sqlx::PgPool {
    sqlx::PgPool::connect(&std::env::var("PRAXIS_USAGE_DATABASE_URL").unwrap())
        .await
        .unwrap()
}

/// Hold the receipt across the provider's terminal event. The returned
/// transaction owns its pool connection until released by the scenario.
async fn block_observation(project: &str, provider: &mut ProviderSocket) -> sqlx::Transaction<'static, sqlx::Postgres> {
    let pool = Box::pin(database()).await;
    let mut lock = Box::pin(pool.begin()).await.unwrap();
    let pid: i32 =
        sqlx::query_scalar("SELECT pg_backend_pid() FROM praxis_usage.operations WHERE project=$1 FOR UPDATE")
            .bind(project)
            .fetch_one(&mut *lock)
            .await
            .unwrap();
    provider
        .send(Message::text(
            json!({"type":"response.completed","response":{"id":"r","usage":{"total_tokens":17}}}).to_string(),
        ))
        .await
        .unwrap();
    Box::pin(wait_for_writer(pool, pid)).await;
    lock
}

/// Observe actual lock contention before driving cancellation or retry.
async fn wait_for_writer(pool: sqlx::PgPool, pid: i32) {
    // Wait until this exact receipt is blocked before continuing the test.
    timeout(Duration::from_secs(1), async {
        while !sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS (SELECT FROM pg_stat_activity WHERE $1=ANY(pg_blocking_pids(pid)))",
        )
        .bind(pid)
        .fetch_one(&pool)
        .await
        .unwrap()
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
}


/// Keep issuer state and the caller's TLS identity together for the entire case.
struct Caller<'a> {
    addr: &'a str,
    certs: &'a TestCertificates,
    dir: &'a Path,
    key: &'a PKey<Private>,
    claims: Value,
    now: u64,
}

impl Caller<'_> {
    fn publish(&self, revoked: bool) {
        let state = json!({"issuer":"https://issuer.example.org","valid_until":self.now+120,
            "jtis":if revoked {vec!["test-id"]}else {vec![]},"subjects":[]});
        fs::write(self.dir.join("revocations.json"), state.to_string()).unwrap();
    }

    async fn connect(&self, token: String) -> Result<ClientSocket, u16> {
        Box::pin(dial(self.addr, self.certs.raw_tls_client_config(), Some(token))).await
    }

    async fn reject_invalid_claims(&self) {
        for (name, value) in [
            ("exp", json!(self.now - 1)),
            ("tenant", json!("other")),
            ("aud", json!("other")),
            ("iss", json!("https://other.example.org")),
            ("roles", json!([])),
            ("nbf", json!(self.now + 60)),
        ] {
            let mut invalid = self.claims.clone();
            invalid[name] = value;
            let err = Box::pin(self.connect(sign(self.key, &invalid))).await.unwrap_err();
            assert!(err == 403, "reject invalid {name}");
        }
        let wrong = PKey::from_rsa(Rsa::generate(2048).unwrap()).unwrap();
        assert!(
            Box::pin(self.connect(sign(&wrong, &self.claims))).await.is_err(),
            "reject a token signed by an unknown issuer key"
        );
    }

    async fn verify_revocation(&self, socket: &mut ClientSocket) {
        self.publish(true);
        let end = timeout(Duration::from_secs(3), socket.next()).await.unwrap();
        assert!(
            !matches!(end, Some(Ok(Message::Text(_)))),
            "revoked sessions stop receiving messages"
        );
        assert!(
            Box::pin(self.connect(sign(self.key, &self.claims))).await.is_err(),
            "deny reconnect with revoked token"
        );
        // Republish a clean snapshot. Retiring the original key, even
        // under the same kid, invalidates previously admitted sessions.
        self.publish(false);
        let mut idle = Box::pin(self.connect(sign(self.key, &self.claims))).await.unwrap();
        let next_key = issuer(self.dir);
        let closed = timeout(Duration::from_secs(3), idle.next()).await.unwrap();
        assert!(
            !matches!(closed, Some(Ok(Message::Text(_)))),
            "key retirement closes the old session"
        );
        assert!(
            Box::pin(self.connect(sign(self.key, &self.claims))).await.is_err(),
            "deny a retired signature"
        );
        let _renewed = Box::pin(self.connect(sign(&next_key, &self.claims))).await.unwrap();
        fs::write(
            self.dir.join("revocations.json"),
            json!({"issuer":"https://issuer.example.org",
    "valid_until":self.now-1,"jtis":[],"subjects":[]})
            .to_string(),
        )
        .unwrap();
        assert!(
            Box::pin(self.connect(sign(&next_key, &self.claims))).await.is_err(),
            "fail closed on stale revocation data"
        );
    }

    /// The cancellation cases deliberately start on opposite sides of dispatch.
    async fn run_turn(&self, backend: &TcpListener, id: &str, scenario: Scenario, wrong_host: bool) {
        let mut socket = Box::pin(self.connect(sign(self.key, &self.claims))).await.unwrap();
        let stream = Box::pin(start_turn(&mut socket, id, backend)).await;
        let project = self.claims["project"].as_str().unwrap();
        if matches!(scenario, Scenario::BeforeDispatch) {
            self.publish(true);
            require_close(&mut socket).await;
            drop(stream);
            Box::pin(assert_settled(project, id, 0, false)).await;
            return;
        }
        let tls = Box::pin(accept_provider(&acceptor(self.certs), stream)).await;
        if wrong_host {
            assert!(tls.is_err(), "hostname mismatch must stop TLS");
            let message = socket.next().await.unwrap().unwrap();
            assert!(
                message.to_text().unwrap().contains("upstream_unavailable"),
                "report the failed provider"
            );
            return;
        }
        let mut provider = tls.unwrap();
        Box::pin(begin_response(&mut socket, &mut provider)).await;
        match scenario {
            Scenario::Streaming => Box::pin(check_stream(&mut socket, &mut provider)).await,
            Scenario::Revocation => Box::pin(self.verify_revocation(&mut socket)).await,
            Scenario::Withheld => Box::pin(check_withheld(&mut socket, &mut provider, project, id)).await,
            Scenario::Contention => Box::pin(check_contention(&mut socket, &mut provider, project, id)).await,
            Scenario::Settlement => {
                let lock = Box::pin(block_observation(project, &mut provider)).await;
                self.publish(true);
                require_close(&mut socket).await;
                lock.commit().await.unwrap();
                Box::pin(assert_settled(project, id, 17, true)).await;
            },
            Scenario::BeforeDispatch => unreachable!("cancelled before dispatch"),
        }
    }
}

fn command(id: &str, input: &str) -> Message {
    Message::text(json!({"type":"response.create","model":"example-model","input":input,"event_id":id}).to_string())
}

/// The rejected prompt must not consume the retry key.
async fn start_turn(socket: &mut ClientSocket, id: &str, backend: &TcpListener) -> TcpStream {
    socket.send(command(id, &"a".repeat(22))).await.unwrap();
    assert!(
        socket
            .next()
            .await
            .unwrap()
            .unwrap()
            .to_text()
            .unwrap()
            .contains("turn_limit_exceeded"),
        "refuse an input that leaves no output capacity"
    );
    socket.send(command(id, "hello")).await.unwrap();
    let (stream, _) = tokio::select! {
        result=backend.accept()=>result.unwrap(),
        result=socket.next()=>panic!("unexpected local decision {result:?}"),
    };
    stream
}

async fn begin_response(socket: &mut ClientSocket, provider: &mut ProviderSocket) {
    let data = provider.next().await.unwrap().unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(data.to_text().unwrap()).unwrap()["max_output_tokens"],
        17,
        "reserve framing and input before forwarding"
    );
    provider
        .send(Message::text(
            json!({"type":"response.created","response":{"id":"r"}}).to_string(),
        ))
        .await
        .unwrap();
    assert!(
        socket.next().await.unwrap().unwrap().is_text(),
        "relay the correlated start event"
    );
}

async fn check_withheld(socket: &mut ClientSocket, provider: &mut ProviderSocket, project: &str, id: &str) {
    let text = "This is a concise answer.";
    let event = json!({"type":"response.completed","response":{"id":"r",
    "output":[{"type":"message","content":[{"type":"output_text","text":text}]}],
    "usage":{"input_tokens":11,"output_tokens":6,"total_tokens":17}}});
    provider.send(Message::text(event.to_string())).await.unwrap();
    let reply = socket.next().await.unwrap().unwrap();
    let body = reply.to_text().unwrap();
    assert!(
        body.contains("turn_limit_exceeded") && !body.contains(text),
        "never forward the blocked text"
    );
    Box::pin(assert_settled(project, id, 17, true)).await;
}

async fn check_contention(socket: &mut ClientSocket, provider: &mut ProviderSocket, project: &str, id: &str) {
    let lock = Box::pin(block_observation(project, provider)).await;
    tokio::time::sleep(Duration::from_millis(2700)).await;
    lock.commit().await.unwrap();
    let reply = socket.next().await.unwrap().unwrap();
    assert!(
        reply.to_text().unwrap().contains("response.completed"),
        "recovered receipt releases the completion"
    );
    Box::pin(assert_settled(project, id, 17, true)).await;
    socket.send(command(id, "hello")).await.unwrap();
    let retry = socket.next().await.unwrap().unwrap();
    assert!(
        retry.to_text().unwrap().contains("duplicate_operation"),
        "the receipt remains unique"
    );
    assert!(
        timeout(Duration::from_millis(150), provider.next()).await.is_err(),
        "no inference replay"
    );
}

async fn check_stream(socket: &mut ClientSocket, provider: &mut ProviderSocket) {
    for text in ["01234567890123456", "x"] {
        provider
            .send(Message::text(
                json!({"type":"response.output_text.delta","response_id":"r","delta":text}).to_string(),
            ))
            .await
            .unwrap();
        let message = socket.next().await.unwrap().unwrap();
        let payload: Value = serde_json::from_str(message.to_text().unwrap()).unwrap();
        if text == "x" {
            assert!(
                payload.get("delta").is_none() && payload.to_string().contains("turn_limit_exceeded"),
                "withhold the oversized delta"
            );
        } else {
            assert_eq!(payload["delta"], text, "relay the in-budget delta");
        }
    }
}

async fn require_close(socket: &mut ClientSocket) {
    let end = timeout(Duration::from_secs(3), socket.next()).await.unwrap();
    assert!(
        !matches!(end, Some(Ok(Message::Text(_)))),
        "revocation must close the receiving client"
    );
}

/// Exercise identity and transport with an isolated project per invocation.
fn exercise(sni: &str, scenario: Scenario) {
    let certs = TestCertificates::generate();
    let dir = tempfile::tempdir().unwrap();
    let key = issuer(dir.path());
    let clock = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let project = format!("oidc-{}", clock.as_nanos());
    let now = clock.as_secs();
    fs::write(
        dir.path().join("revocations.json"),
        json!({"issuer":"https://issuer.example.org","valid_until":now+120,
        "jtis":[],"subjects":[]})
        .to_string(),
    )
    .unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    let backend = rt.block_on(TcpListener::bind("127.0.0.1:0")).unwrap();
    let yaml = setup(
        &certs,
        dir.path(),
        backend.local_addr().unwrap().port(),
        &project,
        (sni, free_port()),
    );
    let config = praxis_core::config::Config::from_yaml(&yaml).unwrap();
    let ws = start_tls_proxy(&config, &certs.client_config());
    let addr = ws.addr();
    let claims = json!({"iss":"https://issuer.example.org","aud":["praxis"],"sub":"support-agent","jti":"test-id",
    "iat":now,"exp":now+120,"tenant":"north","project":project,"roles":["inference"]});

    let caller = Caller {
        addr,
        certs: &certs,
        dir: dir.path(),
        key: &key,
        claims,
        now,
    };
    rt.block_on(async {
        timeout(Duration::from_secs(20), async {
            let wrong_host = sni != "localhost";
            if matches!(scenario, Scenario::Streaming) && !wrong_host {
                Box::pin(caller.reject_invalid_claims()).await;
            }
            Box::pin(caller.run_turn(&backend, "c089a31d-6bbc-4cda-849d-49fe686bc331", scenario, wrong_host)).await;
            if matches!(scenario, Scenario::Streaming) && !wrong_host {
                Box::pin(caller.run_turn(
                    &backend,
                    "b1d1cde6-ca95-4627-9a2a-fce8dbc06193",
                    Scenario::Revocation,
                    false,
                ))
                .await;
            }
        })
        .await
        .unwrap();
    });
}

/// The Praxis classifier for future Kuadrant MCP Gateway integration must
/// coordinate buffered classification with signed request authorization.
#[test]
#[ignore = "requires a disposable PostgreSQL database and schema"]
fn signed_tool_admission_charges_once_after_authorization() {
    use praxis_test_utils::{StatefulCapturingBackend, https_send, parse_status};
    let certs = TestCertificates::generate();
    let dir = tempfile::tempdir().unwrap();
    let key = issuer(dir.path());
    let clock = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let project = format!("tools-{}", clock.as_nanos());
    let now = clock.as_secs();
    fs::write(
        dir.path().join("revocations.json"),
        json!({"issuer":"https://issuer.example.org",
        "valid_until":now+120,"jtis":[],"subjects":[]})
        .to_string(),
    )
    .unwrap();
    let tool =
        StatefulCapturingBackend::new(vec![(200, "{}".to_owned()), (200, "{}".to_owned())]).start_with_shutdown();
    let mut config: serde_yaml::Value = serde_yaml::from_str(
        &fs::read_to_string(example_config_path("mcp-tool-budgets.yaml"))
            .unwrap()
            .replace("/etc/praxis/tls/tls.crt", certs.cert_path.to_str().unwrap())
            .replace("/etc/praxis/tls/tls.key", certs.key_path.to_str().unwrap())
            .replace("project: support", &format!("project: {project}"))
            .replace("127.0.0.1:8444", &format!("127.0.0.1:{}", free_port()))
            .replace("127.0.0.1:9001", &format!("127.0.0.1:{}", tool.port())),
    )
    .unwrap();
    let tls = config["listeners"][0]["tls"].as_mapping_mut().unwrap();
    tls.remove("client_ca");
    tls.remove("client_cert_mode");
    let signed: serde_yaml::Value = serde_yaml::from_str(&setup(
        &certs,
        dir.path(),
        tool.port(),
        &project,
        ("localhost", free_port()),
    ))
    .unwrap();
    config["filter_chains"][0]["filters"][0]["accounting"]["policy"]["identity"] =
        signed["filter_chains"][1]["filters"][1]["accounting"]["policy"]["identity"].clone();
    let server = start_tls_proxy(
        &praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&config).unwrap()).unwrap(),
        &certs.client_config(),
    );
    let invoke = |method: &str, tenant: &str| {
        let token = sign(
            &key,
            &json!({"iss":"https://issuer.example.org","aud":"praxis","sub":"support-agent",
            "jti":"tool","iat":now,"exp":now+120,"tenant":tenant,"project":project,"roles":["inference"]}),
        );
        let body =
            json!({"jsonrpc":"2.0","method":method,"params":{"name":"lookup","arguments":{}},"id":1}).to_string();
        let request = format!(
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nAuthorization: Bearer {token}\r\nX-Tenant-Organization-Id: north\r\nIdempotency-Key: f197a973-bf95-4583-aa9b-05ed47650546\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        parse_status(&https_send(server.addr(), &request, &certs.raw_tls_client_config()))
    };
    assert_eq!(
        invoke("tools/call", "wrong"),
        403,
        "deny an invalid tenant before debiting"
    );
    assert_eq!(
        invoke("tools/list", "north"),
        200,
        "discovery must leave the operation key available"
    );
    assert_eq!(invoke("tools/call", "north"), 200, "a valid bearer must reach the tool");
    assert_eq!(invoke("tools/call", "north"), 409, "reject an exact retry");
    let requests = tool.requests();
    assert_eq!(requests.len(), 2, "forward discovery and one call only");
    assert!(
        requests
            .iter()
            .all(|r| !r.headers.to_ascii_lowercase().contains("authorization")),
        "strip the caller bearer"
    );
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let pool = sqlx::PgPool::connect(&std::env::var("PRAXIS_USAGE_DATABASE_URL").unwrap())
            .await
            .unwrap();
        let rows: Vec<(i64, bool)> =
            sqlx::query_as("SELECT charged,final FROM praxis_usage.operations WHERE project=$1")
                .bind(&project)
                .fetch_all(&pool)
                .await
                .unwrap();
        assert_eq!(rows, vec![(25, true)], "exactly one final fee");
    });
}
