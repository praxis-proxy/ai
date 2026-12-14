// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! `intelligent_route` decisions, as `policy` and `load_balancer` read them.

use praxis_core::config::Config;
use praxis_test_utils::{
    StatefulCapturingBackend, StatefulCapturingGuard, free_port, http_send, json_post, parse_status,
};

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

// -----------------------------------------------------------------------------
// Test Utilities
// -----------------------------------------------------------------------------

/// A running gateway and the backends behind it.
struct Gateway {
    anthropic: StatefulCapturingGuard,
    management: StatefulCapturingGuard,
    openai: StatefulCapturingGuard,
    proxy: praxis_test_utils::ProxyGuard,
    _secrets: tempfile::TempDir,
}

impl Gateway {
    /// Start a chain whose balancer reads the logical upstream binding.
    fn start() -> Self {
        let [openai, anthropic, management] =
            std::array::from_fn(|_| StatefulCapturingBackend::new(vec![(200, "{}".to_owned())]).start_with_shutdown());
        let secrets = provider_secrets();
        let policy = secrets.path().join("policy.yaml");
        std::fs::write(&policy, POLICY.replace("MOUNT", &secrets.path().display().to_string())).expect("write policy");
        let yaml = format!(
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
            openai = openai.port(),
            anthropic = anthropic.port(),
            management = management.port(),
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

/// Both providers' keys, laid out as Secret mounts.
fn provider_secrets() -> tempfile::TempDir {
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
