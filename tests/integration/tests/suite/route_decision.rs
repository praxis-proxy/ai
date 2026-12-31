// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! `intelligent_route` decisions, as `policy` and `load_balancer` read them.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use praxis_core::config::Config;
use praxis_test_utils::{
    StatefulCapturingBackend, StatefulCapturingGuard, free_port, http_send, json_post, parse_status,
};
use tempfile::TempDir;

/// Keys for the two providers, and the clusters each may go to.
const POLICY: &str = "
secrets:
  providers:
    mounts: { kind: file, base_dir: MOUNT }
  values:
    openai_key: { provider: mounts, ref: openai-provider/token }
    anthropic_key: { provider: mounts, ref: anthropic-provider/api-key }
global:
  assertions:
    request:
      credential:
        mapping:
          - ref: { kubernetes_secret: { name: openai-provider, namespace: grid, key: token } }
            secret: openai_key
            clusters: [openai]
            present: bearer
          - ref: { kubernetes_secret: { name: anthropic-provider, namespace: grid, key: api-key } }
            secret: anthropic_key
            clusters: [anthropic]
            present: { api_key: x-api-key }
routes:
  - llm: \"*\"
    assertions:
      request:
        credential: { allow: [openai_key, anthropic_key] }
";

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn the_balancer_and_the_policy_follow_the_frozen_decision() {
    let gateway = Gateway::start();

    for model in ["gpt-4o", "claude-sonnet"] {
        let raw = http_send(
            gateway.proxy.addr(),
            &json_post(
                "/v1/chat/completions",
                &format!(r#"{{"model":"{model}","messages":[]}}"#),
            ),
        );
        assert_eq!(parse_status(&raw), 200, "{model}: {raw}");
    }

    assert_eq!(credentials(&gateway.openai), [["authorization: Bearer sk-openai"]]);
    assert_eq!(credentials(&gateway.anthropic), [["x-api-key: sk-anthropic"]]);
}

#[test]
fn a_management_path_reaches_its_cluster_through_the_binding() {
    let gateway = Gateway::start();

    let raw = http_send(
        gateway.proxy.addr(),
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );

    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert_eq!(
        credentials(&gateway.management),
        [Vec::<String>::new()],
        "management must be reached without a provider key"
    );
}

#[test]
fn a_fallback_step_may_leave_the_cluster_its_parent_bound() {
    let primary = StatefulCapturingBackend::new(vec![(503, "{}".to_owned())]).start_with_shutdown();
    let fallback = StatefulCapturingBackend::new(vec![(200, "{}".to_owned())]).start_with_shutdown();
    let yaml = fallback_chain(primary.port(), fallback.port());
    let config = Config::from_yaml(&yaml).expect("the chain must parse");
    let proxy = praxis_test_utils::start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/chat/completions", r#"{"model":"gpt-4o","messages":[]}"#),
    );

    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert_eq!(primary.requests().len(), 1, "the bound cluster is tried first");
    assert_eq!(fallback.requests().len(), 1, "the fallback answers");
}

#[test]
fn a_management_path_reaches_its_cluster_without_a_binding_reader() {
    let management = StatefulCapturingBackend::new(vec![(200, "{}".to_owned())]).start_with_shutdown();
    let secrets = provider_secrets();
    let policy = secrets.path().join("policy.yaml");
    let rules = format!(
        "{POLICY}  - http: /v1/models\n    assertions:\n      request:\n        credential: {{ allow: [openai_key], allow_uncredentialed: true }}\n"
    );
    std::fs::write(&policy, rules.replace("MOUNT", &secrets.path().display().to_string())).expect("write policy");
    let yaml = chain(&policy, "", [1, 2, management.port()]).replace("cluster_source: bound_upstream", "");
    let proxy = praxis_test_utils::start_proxy(&Config::from_yaml(&yaml).expect("the chain must parse"));

    let raw = http_send(
        proxy.addr(),
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );

    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert_eq!(credentials(&management), [Vec::<String>::new()]);
}

#[test]
fn a_fallback_policy_binds_its_provider_under_the_parent_binding() {
    let primary = StatefulCapturingBackend::new(vec![(503, "{}".to_owned())]).start_with_shutdown();
    let anthropic = StatefulCapturingBackend::new(vec![(200, "{}".to_owned())]).start_with_shutdown();
    let secrets = provider_secrets();
    let yaml = fallback_policy_chain(&write_policy(&secrets), primary.port(), anthropic.port());
    let proxy = praxis_test_utils::start_proxy(&Config::from_yaml(&yaml).expect("the chain must parse"));

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/chat/completions", r#"{"model":"claude-sonnet","messages":[]}"#),
    );

    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert_eq!(primary.requests().len(), 1, "the bound primary is tried first");
    assert_eq!(credentials(&anthropic), [["x-api-key: sk-anthropic"]]);
}

#[test]
fn a_filter_with_its_own_upstream_credential_is_refused() {
    let injectors = [
        (
            "credential_inject",
            "credentials: [{ name: openai-provider, namespace: grid, key: token, value: own-key }]",
        ),
        #[cfg(feature = "aws-sigv4-filter")]
        (
            "aws_sigv4_sign",
            "{ region: us-east-1, service: bedrock, host: bedrock.example.com, \
             access_key_env_var: CARGO_PKG_NAME, secret_key_env_var: CARGO_PKG_VERSION }",
        ),
        #[cfg(feature = "azure-ad-filter")]
        (
            "azure_ad",
            "{ tenant_id: tenant, client_id: client, scope: \"https://cognitiveservices.azure.com/.default\", \
             client_secret_env_var: CARGO_PKG_NAME }",
        ),
        #[cfg(feature = "gcp-adc-filter")]
        ("gcp_adc", "source: metadata"),
    ];
    let secrets = provider_secrets();
    let policy = write_policy(&secrets);

    resolve(&chain(&policy, "", [1, 2, 3])).expect("the chain must build without another injector");
    for (name, config) in injectors {
        let mut entry: serde_yaml::Mapping = serde_yaml::from_str(config).expect("injector config");
        entry.insert("filter".into(), name.into());
        let entry = serde_json::to_string(&entry).expect("injector entry");

        let error = resolve(&chain(&policy, &format!("- {entry}"), [1, 2, 3]))
            .expect_err("a second upstream credential must fail the build");

        assert!(
            error.contains(&format!("filter '{name}' injects an upstream credential")),
            "{name}: {error}"
        );
    }
}

// -----------------------------------------------------------------------------
// Test Utilities
// -----------------------------------------------------------------------------

/// A running gateway and the backends behind it.
struct Gateway {
    anthropic: StatefulCapturingGuard,
    management: StatefulCapturingGuard,
    openai: StatefulCapturingGuard,
    proxy: praxis_test_utils::ProxyGuard,
    _secrets: TempDir,
}

impl Gateway {
    /// Start a chain whose balancer reads the logical upstream binding.
    fn start() -> Self {
        let [openai, anthropic, management] =
            std::array::from_fn(|_| StatefulCapturingBackend::new(vec![(200, "{}".to_owned())]).start_with_shutdown());
        let secrets = provider_secrets();
        let yaml = chain(
            &write_policy(&secrets),
            "",
            [openai.port(), anthropic.port(), management.port()],
        );
        let config = Config::from_yaml(&yaml).expect("the chain must parse");
        let proxy = praxis_test_utils::start_proxy(&config);
        Self {
            anthropic,
            management,
            openai,
            proxy,
            _secrets: secrets,
        }
    }
}

/// A chain that binds routed credentials, with `injector` as one more filter.
fn chain(policy: &Path, injector: &str, [openai, anthropic, management]: [u16; 3]) -> String {
    format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{listener}"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: model_to_header
        header: X-Model
      - filter: intelligent_route
        local_site: site-a
        management_cluster: management
        skip_paths: [/v1/models]
        candidates:
          - kind: inference_model
            name: gpt-4o
            site: site-a
            cluster: openai
            credential:
              strategy: bearer_token
              secretRef: {{ name: openai-provider, namespace: grid, key: token }}
          - kind: inference_model
            name: claude-sonnet
            site: site-a
            cluster: anthropic
            credential:
              strategy: apikey
              secretRef: {{ name: anthropic-provider, namespace: grid, key: api-key }}
      - filter: policy
        config_path: {policy}
      {injector}
      - filter: load_balancer
        cluster_source: bound_upstream
        clusters:
          - {{ name: openai, endpoints: ["127.0.0.1:{openai}"] }}
          - {{ name: anthropic, endpoints: ["127.0.0.1:{anthropic}"] }}
          - {{ name: management, endpoints: ["127.0.0.1:{management}"] }}
insecure_options:
  allow_private_endpoints: true
"#,
        listener = free_port(),
        policy = policy.display(),
    )
}

/// A chain that binds `primary`, then falls back to a step that routes itself.
fn fallback_chain(primary: u16, fallback: u16) -> String {
    format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{listener}"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: router
        routes: [{{ path_prefix: /, cluster: primary }}]
      - filter: iterative_request_router
        initial_step: primary
        steps:
          - name: primary
            filters:
              - filter: load_balancer
                cluster_source: bound_upstream
                clusters: [{{ name: primary, endpoints: ["127.0.0.1:{primary}"] }}]
            on_result: [{{ status: [503], next: fallback }}, {{ default: true, done: true }}]
          - name: fallback
            filters:
              - filter: model_to_header
                header: X-Model
              - filter: intelligent_route
                local_site: site-a
                candidates: [{{ kind: inference_model, name: gpt-4o, site: site-a, cluster: fallback }}]
              - filter: load_balancer
                clusters: [{{ name: fallback, endpoints: ["127.0.0.1:{fallback}"] }}]
            on_result: [{{ default: true, done: true }}]
insecure_options:
  allow_private_endpoints: true
"#,
        listener = free_port(),
    )
}

/// A chain that binds `primary`, then falls back to a step that routes to
/// Anthropic and sets its key with `policy`.
fn fallback_policy_chain(policy: &Path, primary: u16, anthropic: u16) -> String {
    format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{listener}"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: router
        routes: [{{ path_prefix: /, cluster: primary }}]
      - filter: iterative_request_router
        initial_step: primary
        steps:
          - name: primary
            filters:
              - filter: load_balancer
                cluster_source: bound_upstream
                clusters: [{{ name: primary, endpoints: ["127.0.0.1:{primary}"] }}]
            on_result: [{{ status: [503], next: fallback }}, {{ default: true, done: true }}]
          - name: fallback
            filters:
              - filter: model_to_header
                header: X-Model
              - filter: intelligent_route
                local_site: site-a
                candidates:
                  - kind: inference_model
                    name: claude-sonnet
                    site: site-a
                    cluster: anthropic
                    credential:
                      strategy: apikey
                      secretRef: {{ name: anthropic-provider, namespace: grid, key: api-key }}
              - filter: policy
                config_path: {policy}
              - filter: load_balancer
                clusters: [{{ name: anthropic, endpoints: ["127.0.0.1:{anthropic}"] }}]
            on_result: [{{ default: true, done: true }}]
insecure_options:
  allow_private_endpoints: true
"#,
        listener = free_port(),
        policy = policy.display(),
    )
}

/// Build every filter of `yaml` without serving it.
fn resolve(yaml: &str) -> Result<(), String> {
    let config = Config::from_yaml(yaml).map_err(|error| error.to_string())?;
    let client = praxis_test_utils::test_subrequest_client();
    praxis_ai::resolve_pipelines(
        &config,
        &praxis_ai::build_full_registry(&client),
        &Arc::new(HashMap::new()),
        &praxis_core::kv::KvStoreRegistry::new(),
        &praxis_ai::InFlightRegistry::new(),
        &client,
    )
    .map(drop)
    .map_err(|error| error.to_string())
}

/// Write the policy beside the keys it reads.
fn write_policy(secrets: &TempDir) -> PathBuf {
    let path = secrets.path().join("policy.yaml");
    std::fs::write(&path, POLICY.replace("MOUNT", &secrets.path().display().to_string())).expect("write policy");
    path
}

/// Both providers' keys, laid out as Secret mounts.
fn provider_secrets() -> TempDir {
    let dir = tempfile::tempdir().expect("temporary directory");
    for (secret, key, value) in [
        ("openai-provider", "token", "sk-openai"),
        ("anthropic-provider", "api-key", "sk-anthropic"),
    ] {
        std::fs::create_dir(dir.path().join(secret)).expect("create the Secret's directory");
        std::fs::write(dir.path().join(secret).join(key), value).expect("write the key");
    }
    dir
}

/// The credential headers of every request a backend received.
fn credentials(backend: &StatefulCapturingGuard) -> Vec<Vec<String>> {
    backend
        .requests()
        .iter()
        .map(|request| {
            request
                .headers
                .lines()
                .map(|line| line.trim().to_owned())
                .filter(|line| {
                    let name = line.split(':').next().unwrap_or_default();
                    name.eq_ignore_ascii_case("authorization") || name.eq_ignore_ascii_case("x-api-key")
                })
                .collect()
        })
        .collect()
}
