// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Tests for the authenticated provider-route example configuration.

use std::{
    collections::HashMap,
    fmt::Write as _,
    io::Write as _,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

use praxis_core::config::Config;

const CANDIDATE_ID: &str = "inference_model/mock-model/site-us-west/provider-us-west";
const ANTHROPIC_CANDIDATE_ID: &str = "inference_model/mock-anthropic-model/site-us-west/provider-us-west";
/// Longest wait for a changed key file to reach the backend.
const KEY_CHANGE_TIMEOUT: Duration = Duration::from_secs(20);

/// Resolve the complete AI pipeline, including provider-boundary validation.
fn resolve(yaml: &str) -> Result<(), String> {
    let config = Config::from_yaml(yaml).map_err(|error| error.to_string())?;
    let health = Arc::new(HashMap::new());
    let kv_stores = praxis_core::kv::KvStoreRegistry::new();
    let subrequest_client = praxis_test_utils::test_subrequest_client();
    let registry = praxis_ai::build_full_registry(&subrequest_client);
    praxis_ai::resolve_pipelines(
        &config,
        &registry,
        &health,
        &kv_stores,
        &praxis_ai::InFlightRegistry::new(),
        &subrequest_client,
    )
    .map(|_pipelines| ())
    .map_err(|error| error.to_string())
}

/// Load `provider-route.yaml` with its policy reading keys from a temporary
/// directory.
fn example_yaml() -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().expect("create credential directory");
    for (secret, value) in [
        ("openai-provider/token", "provider-secret\n"),
        ("anthropic-provider/api-key", "provider-api-key\n"),
    ] {
        let path = dir.path().join(secret);
        std::fs::create_dir_all(path.parent().expect("Secret directory")).expect("create Secret directory");
        std::fs::write(&path, value).expect("write provider key");
    }
    let policy = praxis_test_utils::copy_example_policy("provider-route.ppe.yaml", dir.path(), dir.path())
        .expect("copy the example policy");

    let path = praxis_test_utils::example_config_path("provider-route.yaml");
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path}: {error}"));
    let yaml = yaml.replace(
        "examples/configs/provider-route.ppe.yaml",
        policy.to_str().expect("temporary policy path must be UTF-8"),
    );
    (dir, yaml)
}

/// The example, running behind generated certificates and a header echo backend.
struct Gateway {
    _backend: praxis_test_utils::BackendGuard,
    certificates: praxis_test_utils::TestCertificates,
    client: Arc<rustls::ClientConfig>,
    proxy: praxis_test_utils::ProxyGuard,
    secrets: tempfile::TempDir,
}

impl Gateway {
    /// Start the example after `edit` has changed its YAML.
    fn start(edit: fn(String) -> String) -> Self {
        let backend = praxis_test_utils::start_header_echo_backend();
        let certificates = praxis_test_utils::TestCertificates::generate();
        let client_certificate = certificates.generate_client_cert();
        let client_digest = certificate_digest(&client_certificate.cert_path);
        let proxy_port = praxis_test_utils::free_port();

        let (secrets, yaml) = example_yaml();
        let yaml = edit(yaml)
            .replace("0.0.0.0:8443", &format!("127.0.0.1:{proxy_port}"))
            .replace(
                "/etc/praxis/tls/tls.crt",
                certificates.cert_path.to_str().expect("certificate path must be UTF-8"),
            )
            .replace(
                "/etc/praxis/tls/tls.key",
                certificates.key_path.to_str().expect("key path must be UTF-8"),
            )
            .replace(
                "/etc/praxis/tls/client-ca.crt",
                certificates
                    .ca_cert_path
                    .to_str()
                    .expect("CA certificate path must be UTF-8"),
            )
            .replace(
                "          - organization: ai-grid",
                &format!("          - cert_digest: {client_digest}"),
            )
            .replace(
                "mock-backend.grid-demo.svc.cluster.local:8080",
                &format!("127.0.0.1:{}", backend.port()),
            );

        resolve(&yaml).expect("runtime example must satisfy provider-boundary validation");
        let config = Config::from_yaml(&yaml).expect("runtime example must parse");
        let ready_client = certificates.client_config_with_cert(&client_certificate);
        let proxy = praxis_test_utils::start_tls_proxy(&config, &ready_client);
        let request_client = certificates.raw_tls_client_config_with_cert(&client_certificate);

        Self {
            _backend: backend,
            certificates,
            client: request_client,
            proxy,
            secrets,
        }
    }

    /// Send `request` as the trusted peer.
    fn send(&self, request: &str) -> String {
        praxis_test_utils::https_send(self.proxy.addr(), request, &self.client)
    }

    /// Wait until the backend receives `key` as its bearer token.
    fn wait_for_key(&self, key: &str) {
        let deadline = Instant::now() + KEY_CHANGE_TIMEOUT;
        loop {
            let response = self.send(&provider_request(CANDIDATE_ID));
            if response.contains(&format!("authorization: Bearer {key}")) {
                return;
            }
            assert!(Instant::now() < deadline, "the new key never arrived: {response}");
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

/// Return the SHA-256 digest Praxis derives from a PEM certificate's DER bytes.
fn certificate_digest(path: &Path) -> String {
    let pem = std::fs::read(path).expect("read client certificate");
    let certificate = rustls_pemfile::certs(&mut pem.as_slice())
        .next()
        .expect("client certificate must be present")
        .expect("parse client certificate");
    let digest = openssl::hash::hash(openssl::hash::MessageDigest::sha256(), certificate.as_ref())
        .expect("SHA-256 digest of the client certificate");
    let mut value = String::with_capacity(digest.len() * 2);
    for byte in digest.as_ref() {
        write!(value, "{byte:02x}").expect("writing to String cannot fail");
    }
    value
}

/// Build one provider request carrying authenticated routing context.
fn provider_request(candidate: &str) -> String {
    provider_request_for(candidate, "/v1/chat/completions", "mock-model")
}

/// Build one provider request for a specific path and promoted model.
fn provider_request_for(candidate: &str, path: &str, model: &str) -> String {
    let body = format!(r#"{{"model":"{model}","messages":[]}}"#);
    format!(
        "POST {path} HTTP/1.1\r\n\
         Host: localhost\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         X-AI-Routing-Candidate: {candidate}\r\n\
         X-AI-Routing-Request-Id: provider-example-test\r\n\
         Authorization: Bearer caller-secret\r\n\
         Connection: close\r\n\
         \r\n\
         {body}",
        body.len()
    )
}

#[test]
fn provider_route_example_resolves_authenticated_pipeline() {
    let (_credentials, yaml) = example_yaml();
    resolve(&yaml).expect("provider example must satisfy the complete AI pipeline contract");
}

#[test]
fn provider_route_example_accepts_authenticated_route_and_replaces_credential() {
    let gateway = Gateway::start(|yaml| yaml);

    let allowed = gateway.send(&provider_request(CANDIDATE_ID));
    assert_eq!(praxis_test_utils::parse_status(&allowed), 200, "{allowed}");
    let body = praxis_test_utils::parse_body(&allowed);
    assert!(
        body.contains("authorization: Bearer provider-secret"),
        "provider credential must replace caller authorization: {body}"
    );
    assert!(
        !body.contains("x-api-key:"),
        "a bearer candidate must get no API key: {body}"
    );
    assert!(
        !body.contains("caller-secret"),
        "caller authorization must not reach the private backend: {body}"
    );

    let anthropic = gateway.send(&provider_request_for(
        ANTHROPIC_CANDIDATE_ID,
        "/v1/messages",
        "mock-anthropic-model",
    ));
    assert_eq!(praxis_test_utils::parse_status(&anthropic), 200, "{anthropic}");
    let anthropic_body = praxis_test_utils::parse_body(&anthropic);
    assert!(
        anthropic_body.contains("x-api-key: provider-api-key"),
        "apikey credential must be injected into the default header: {anthropic_body}"
    );
    assert!(
        !anthropic_body.contains("caller-secret") && !anthropic_body.contains("authorization:"),
        "apikey injection must strip the caller authorization: {anthropic_body}"
    );

    let unauthenticated_client = gateway.certificates.raw_tls_client_config();
    assert!(
        praxis_test_utils::tls_connection_rejected(
            gateway.proxy.addr(),
            provider_request(CANDIDATE_ID).as_bytes(),
            &unauthenticated_client,
        ),
        "provider listener must reject clients without a certificate"
    );

    let rejected = gateway.send(&provider_request("unknown-candidate"));
    assert_eq!(
        praxis_test_utils::parse_status(&rejected),
        403,
        "unknown authenticated candidate must fail closed: {rejected}"
    );
}

#[test]
fn provider_route_example_follows_the_logical_upstream() {
    let gateway = Gateway::start(|yaml| {
        yaml.replace(
            "- filter: load_balancer\n",
            "- filter: load_balancer\n        cluster_source: bound_upstream\n",
        )
    });

    let response = gateway.send(&provider_request(CANDIDATE_ID));

    assert_eq!(praxis_test_utils::parse_status(&response), 200, "{response}");
    assert!(
        response.contains("authorization: Bearer provider-secret"),
        "the bound cluster must get its own key: {response}"
    );
}

#[test]
fn provider_route_example_binds_a_swapped_key_without_a_restart() {
    let gateway = Gateway::start(|yaml| yaml);
    let mut replacement = tempfile::NamedTempFile::new_in(gateway.secrets.path()).expect("new key file");
    replacement.write_all(b"rotated-secret\n").expect("write the new key");

    replacement
        .persist(gateway.secrets.path().join("openai-provider/token"))
        .expect("swap the key file");

    gateway.wait_for_key("rotated-secret");
}

#[test]
fn provider_route_example_binds_the_last_key_while_a_refresh_is_blocked() {
    let gateway = Gateway::start(|yaml| yaml);
    let pipe = gateway.secrets.path().join("pipe");
    let made = std::process::Command::new("mkfifo")
        .arg(&pipe)
        .status()
        .expect("run mkfifo");
    assert!(made.success(), "mkfifo must succeed");
    let key = gateway.secrets.path().join("openai-provider/token");
    std::fs::rename(&pipe, &key).expect("swap the key file for a pipe");
    let (opened, reading) = std::sync::mpsc::channel();
    std::thread::spawn(move || opened.send(std::fs::OpenOptions::new().write(true).open(key)));
    let mut writer = reading
        .recv_timeout(KEY_CHANGE_TIMEOUT)
        .expect("the refresh must start reading the pipe")
        .expect("open the pipe");

    for _ in 0..3 {
        let response = gateway.send(&provider_request(CANDIDATE_ID));
        assert!(
            response.contains("authorization: Bearer provider-secret"),
            "a request must not wait for the refresh: {response}"
        );
    }

    writer.write_all(b"rotated-secret\n").expect("write the new key");
    drop(writer);
    gateway.wait_for_key("rotated-secret");
}

#[test]
fn provider_route_example_rejects_a_cluster_no_balancer_serves() {
    let (_credentials, yaml) = example_yaml();
    let error = resolve(&yaml.replacen("cluster: mock-backend", "cluster: elsewhere", 1))
        .expect_err("a route to an unserved cluster must fail");
    assert!(error.contains("elsewhere"), "the error must name the cluster: {error}");
}

#[test]
fn provider_route_example_rejects_missing_peer_trust() {
    let (_credentials, yaml) = example_yaml();
    let peer_filter = "      - filter: peer_identity_trust\n\
                       \x20       trusted_peers:\n\
                       \x20         - organization: ai-grid\n\
                       \n";
    let without_peer = yaml.replacen(peer_filter, "", 1);
    assert_ne!(without_peer, yaml, "test must remove the example peer-trust filter");

    let error = resolve(&without_peer).expect_err("provider pipeline without peer trust must fail");
    assert!(
        error.contains("requires a preceding peer_identity_trust"),
        "unexpected validation error: {error}"
    );
}

#[test]
fn provider_route_example_narrows_by_fetched_subscription() {
    let (credentials, yaml) = example_yaml();
    let path = credentials.path().join("policy.ppe.yaml");
    let mut policy: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).expect("read the policy copy")).expect("parse the policy");
    let additions: serde_yaml::Value = serde_yaml::from_str(
        "plugins:\n\
         \x20 - name: subscription\n\
         \x20   kind: metadata/http\n\
         \x20   hooks: [metadata.fetch]\n\
         \x20   mode: sequential\n\
         \x20   on_error: fail\n\
         \x20   capabilities: [perform_http, read_subject]\n\
         \x20   config:\n\
         \x20     request:\n\
         \x20       method: GET\n\
         \x20       url: https://subscriptions.example\n\
         \x20       path_segments: [v1, subscribers, \"{subject.id}\"]\n\
         authorization:\n\
         \x20 pre_invocation:\n\
         \x20   - \"fetch(subscription)\"\n\
         \x20   - restrict: { allow_credentials: metadata.subscription.credentials }\n",
    )
    .expect("parse the additions");
    let map = policy.as_mapping_mut().expect("the policy is a mapping");
    map.insert("plugins".into(), additions["plugins"].clone());
    let route = map
        .get_mut("routes")
        .and_then(|routes| routes.get_mut(0))
        .and_then(serde_yaml::Value::as_mapping_mut)
        .expect("the example has a route");
    route.insert("authorization".into(), additions["authorization"].clone());
    std::fs::write(&path, serde_yaml::to_string(&policy).expect("serialize the policy")).expect("write the policy");

    resolve(&yaml).expect("the default build must register metadata/http, so a subscription can narrow the keys");
}
