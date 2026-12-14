// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Protocol, budget, connection and nested pipeline regression tests.

use serde_json::Value;

use super::{ingress::parse_turn, *};
use crate::responses_websocket::{config::IngressLimits, metering::Usage};

/// Build real bound chains twice to model a reload. Both operations must
/// observe the selected generation's registry, even as health flips.
#[tokio::test]
async fn quota_chain_tracks_health_across_reloads() {
    use ppe::praxis_policy_core::http::{HttpRequest, HttpTransport as _};
    use praxis_core::config::{Cluster, InsecureOptions};
    use praxis_filter::{FilterEntry, FilterPipeline};
    use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};
    let servers = [MockServer::start().await, MockServer::start().await];
    for (index, server) in servers.iter().enumerate() {
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_string(index.to_string()))
            .mount(server)
            .await;
    }
    let clusters: Vec<Cluster> = serde_yaml::from_str(&format!(
        "- name: quota\n  endpoints: ['{}','{}']\n  health_check:\n    type: tcp\n    interval_ms: 60000",
        servers[0].address(),
        servers[1].address()
    ))
    .unwrap();
    for initial in [0, 1] {
        let health = praxis_core::health::build_health_registry(&clusters);
        let state = health.get("quota").unwrap();
        let captured = Arc::new(std::sync::Mutex::new(None));
        let slot = Arc::clone(&captured);
        let registry_health = Arc::clone(&health);
        let mut registry = FilterRegistry::with_builtins();
        registry
            .register_chain_binding(
                FILTER_NAME,
                Arc::new(move |value, binding| {
                    let mut filter = QuotaFilter::from_config_with_binding(
                        value,
                        binding,
                        Some(crate::isolated_subrequest_client(2)),
                        None,
                    )?;
                    filter.visit_nested_pipelines(&mut |chain| {
                        chain.set_allow_private_upstreams(true);
                        chain.set_health_registry(Arc::clone(&registry_health));
                    });
                    *slot.lock().unwrap() = filter.0.transport.clone();
                    Ok(Box::new(filter))
                }),
            )
            .unwrap();
        let mut entries: Vec<FilterEntry> = serde_yaml::from_str(
            "- filter: responses_websocket\n  upstream: '127.0.0.1:9000'\n  subjects: [alice]\n  models: [model]\n  quota: {enabled: true, cluster: quota}"
        ).unwrap();
        let options = InsecureOptions {
            allow_private_endpoints: true,
            allow_private_upstreams: true,
            ..Default::default()
        };
        let _pipeline =
            FilterPipeline::build_with_chains(&mut entries, &registry, &HashMap::new(), &options, &clusters).unwrap();
        let transport = captured.lock().unwrap().take().unwrap();
        for good in [initial, 1 - initial] {
            state.endpoints()[good].mark_healthy();
            state.endpoints()[1 - good].mark_unhealthy();
            for method in ["check", "report"] {
                let request = HttpRequest::post(format!("https://quota.invalid/{method}"), Default::default());
                let reply = transport.execute(request).await.unwrap();
                assert_eq!(
                    reply.body.as_ref(),
                    good.to_string().as_bytes(),
                    "{method} must follow cluster health"
                );
            }
        }
    }
}

#[derive(Default)]
struct Peer {
    replies: Vec<String>,
    incoming: Option<tokio::sync::mpsc::Receiver<ManagedWebSocketMessage>>,
}

#[async_trait]
impl ManagedWebSocketIo for Peer {
    async fn receive(&mut self) -> Result<Option<ManagedWebSocketMessage>, FilterError> {
        match &mut self.incoming {
            Some(queue) => Ok(queue.recv().await),
            None => Ok(None),
        }
    }

    async fn send(&mut self, message: ManagedWebSocketMessage) -> Result<(), FilterError> {
        let ManagedWebSocketMessage::Text(text) = message else {
            panic!("expected an error event");
        };
        self.replies.push(text);
        Ok(())
    }
}

#[tokio::test]
async fn closed_peer_wins_over_a_ready_provider_write() -> Result<()> {
    let meter = Meter::new(
        crate::responses_websocket::metering::MeterConfig::default(),
        Some(12),
        None,
    )?;
    let session = meter.session("alice");
    let mut peer = Peer::default();
    let mut socket = Socket {
        io: &mut peer,
        session: &session,
        ingress: Ingress::new(IngressLimits::default(), Instant::now()),
    };
    let mut turn = session.turn(Some("example-model"));
    let sent = socket
        .while_open(async {
            turn.account("cancelled", Usage::default());
        })
        .await?;
    assert!(sent.is_none());
    assert!(!turn.dispatched);
    assert!(peer.replies.is_empty());
    Ok(())
}

#[tokio::test]
async fn overlapping_input_does_not_cancel_or_restart_pending_work() -> Result<()> {
    let meter = Meter::new(crate::responses_websocket::metering::MeterConfig::default(), None, None)?;
    let session = meter.session("alice");
    let (tx, rx) = tokio::sync::mpsc::channel(1);
    let mut peer = Peer {
        incoming: Some(rx),
        ..Peer::default()
    };
    let mut socket = Socket {
        io: &mut peer,
        session: &session,
        ingress: Ingress::new(IngressLimits::default(), Instant::now()),
    };
    let mut starts = 0;
    let work = async {
        starts += 1;
        tx.try_send(ManagedWebSocketMessage::Text("overlap".into())).unwrap();
        tokio::task::yield_now().await;
        42
    };
    assert_eq!(
        timeout(Duration::from_secs(1), socket.while_open(work)).await??,
        Some(42)
    );
    assert_eq!(starts, 1);
    assert_eq!(peer.replies.len(), 1);
    let reply: Value = serde_json::from_str(&peer.replies[0])?;
    assert_eq!(reply["error"]["code"], "inference_in_progress");
    Ok(())
}

#[test]
fn only_configured_text_turns_are_admitted() {
    let models = ["custom-model".to_owned()];
    let valid = r#"{"type":"response.create","model":"custom-model","input":"hello"}"#;
    assert!(parse_turn(valid, &models).is_ok());
    for rejected in [
        valid.replace("response.create", "response.cancel"),
        valid.replace("custom-model", "different-model"),
        valid.replace("hello", ""),
        valid.replace(r#""input":"hello""#, r#""input":"hello","tools":[]"#),
        valid.replace(r#""model":"custom-model""#, r#""model":"fake","model":"custom-model""#),
    ] {
        assert!(parse_turn(&rejected, &models).is_err());
    }
}

#[test]
fn ingress_limits_and_window_are_independent() {
    let limits = IngressLimits {
        max_message_bytes: 6,
        messages_per_second: 2,
        bytes_per_second: 9,
    };
    let now = Instant::now();
    let mut messages = Ingress::new(limits, now);
    assert!(messages.accept(1, now));
    assert!(messages.accept(1, now));
    assert!(!messages.accept(1, now));
    assert!(messages.accept(1, now + Duration::from_secs(1)));

    let mut bytes = Ingress::new(limits, now);
    assert!(bytes.accept(5, now));
    assert!(!bytes.accept(5, now));
    assert!(bytes.accept(5, now + Duration::from_secs(1)));
}

#[test]
fn missing_or_invalid_usage_requires_fallback() {
    let usage = |event: &Value| Usage::from_event(event).total_tokens;
    assert_eq!(usage(&json!({"response":{"usage":{"total_tokens":6}}})), Some(6));
    for invalid in [json!(null), json!(-1), json!("6"), json!(u64::MAX)] {
        assert_eq!(usage(&json!({"response":{"usage":{"total_tokens":invalid}}})), None);
    }
    assert_eq!(usage(&json!({"response":{}})), None);
}
