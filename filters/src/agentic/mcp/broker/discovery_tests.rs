// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Unit tests for per-caller tool discovery, driven through a scripted
//! backend that answers the handshake and serves `tools/list` pages.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use bytes::Bytes;
use futures::FutureExt as _;
use http::HeaderValue;
use metrics_util::debugging::{DebugValue, DebuggingRecorder};
use praxis_ai_apis::mcp_session::McpToolPage;
use praxis_filter::{FilterAction, FilterPipeline, FilterRegistry, HttpFilter as _};
use serde_json::{Value, json};
use tokio::sync::{Notify, Semaphore};

use super::{
    BackendSessions, McpBrokerFilter,
    backend::{
        BackendCallout, BackendInit, BackendTarget, InitializeFailure, IssuedSession, McpBackendClient, McpBackendError,
    },
    config::{McpBrokerConfig, build_config},
    discovery::{
        BrokerView, CatalogCaller, Discovery, ListingScope, METRIC_DISCOVERY_FAILURES_TOTAL, McpToolPages, RunScope,
    },
    request_callout,
};

// -----------------------------------------------------------------------------
// Scripted Backend
// -----------------------------------------------------------------------------

/// Scripted listing for one cluster.
enum Script {
    /// Serve these pages in order, then the last one again.
    Pages(Vec<Vec<Value>>),
    /// Fail every page.
    Fail(McpBackendError),
}

/// One `tools/list` page request.
#[derive(Clone, Debug)]
struct PageRequest {
    cluster: String,
    authorization: String,
    cursor: Option<String>,
    /// Backend session id, or `stateless:<version>`.
    scope: String,
    deadline: Instant,
}

/// A backend session the broker tried to terminate.
struct CleanupRequest {
    cluster: String,
    session_id: Option<HeaderValue>,
    endpoint: Option<Arc<str>>,
    authorization: String,
    deadline: Instant,
}

/// Backend answering the handshake and serving scripted listings.
#[derive(Default)]
struct ScriptedBackend {
    initialized: Mutex<Vec<String>>,
    pages: Mutex<Vec<PageRequest>>,
    scripts: Mutex<HashMap<String, Script>>,
    /// Pending one-off failures returned before the script, by cluster.
    once: Mutex<HashMap<String, McpBackendError>>,
    page_gate: Option<Semaphore>,
    page_requested: Notify,
    initialized_error: Option<McpBackendError>,
    cleanup_gate: Option<(Notify, Notify)>,
    cleanup_requests: Mutex<Vec<CleanupRequest>>,
    outbound_chain: Option<FilterPipeline>,
}

impl ScriptedBackend {
    fn gated() -> Self {
        Self {
            page_gate: Some(Semaphore::new(0)),
            ..Self::default()
        }
    }

    fn release_pages(&self) {
        self.page_gate.as_ref().unwrap().close();
    }

    async fn wait_for_page(&self) {
        tokio::time::timeout(Duration::from_secs(1), async {
            while self.pages.lock().unwrap().is_empty() {
                self.page_requested.notified().await;
            }
        })
        .await
        .unwrap();
    }

    fn serve(&self, cluster: &str, tools: &[&str]) {
        let page = tools
            .iter()
            .map(|name| json!({"name": name, "description": format!("{name} from {cluster}"), "inputSchema": {"type": "object"}}))
            .collect();
        self.scripts
            .lock()
            .unwrap()
            .insert(cluster.to_owned(), Script::Pages(vec![page]));
    }

    fn serve_pages(&self, cluster: &str, pages: Vec<Vec<Value>>) {
        self.scripts
            .lock()
            .unwrap()
            .insert(cluster.to_owned(), Script::Pages(pages));
    }

    fn fail(&self, cluster: &str, error: McpBackendError) {
        self.scripts
            .lock()
            .unwrap()
            .insert(cluster.to_owned(), Script::Fail(error));
    }

    fn page_requests(&self, cluster: &str) -> Vec<PageRequest> {
        self.pages
            .lock()
            .unwrap()
            .iter()
            .filter(|page| page.cluster == cluster)
            .cloned()
            .collect()
    }

    fn initialize_count(&self, cluster: &str) -> usize {
        self.initialized
            .lock()
            .unwrap()
            .iter()
            .filter(|c| *c == cluster)
            .count()
    }
}

fn authorization(callout: &BackendCallout) -> String {
    callout
        .forwarded_headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_owned()
}

#[async_trait]
impl McpBackendClient for ScriptedBackend {
    async fn initialize(
        &self,
        target: BackendTarget<'_>,
        protocol_version: &str,
        _callout: &BackendCallout,
    ) -> Result<BackendInit, InitializeFailure> {
        let mut initialized = self.initialized.lock().unwrap();
        initialized.push(target.cluster.to_string());
        let n = initialized.len();
        drop(initialized);
        Ok(BackendInit {
            protocol_version: Box::from(protocol_version),
            session_id: Some(HeaderValue::from_str(&format!("{}-{n}", target.cluster)).unwrap()),
            endpoint: Some(Arc::from("10.0.0.1:3001")),
        })
    }

    async fn send_initialized(
        &self,
        _target: BackendTarget<'_>,
        _session: &BackendInit,
        _callout: &BackendCallout,
    ) -> Result<(), McpBackendError> {
        self.initialized_error.clone().map_or(Ok(()), Err)
    }

    async fn terminate(
        &self,
        target: BackendTarget<'_>,
        session: &BackendInit,
        callout: &BackendCallout,
    ) -> Result<(), McpBackendError> {
        if let Some((started, release)) = &self.cleanup_gate {
            self.cleanup_requests.lock().unwrap().push(CleanupRequest {
                cluster: target.cluster.to_string(),
                session_id: session.session_id.clone(),
                endpoint: session.endpoint.clone(),
                authorization: authorization(callout),
                deadline: callout.deadline,
            });
            started.notify_one();
            tokio::time::timeout_at(callout.deadline.into(), release.notified())
                .await
                .map_err(|_elapsed| McpBackendError::Timeout)?;
        }
        Ok(())
    }

    async fn terminate_issued(
        &self,
        _target: BackendTarget<'_>,
        _session: &IssuedSession,
        _callout: &BackendCallout,
    ) -> Result<(), McpBackendError> {
        Ok(())
    }
}

#[async_trait]
impl McpToolPages for ScriptedBackend {
    fn chain(&self) -> Option<&FilterPipeline> {
        self.outbound_chain.as_ref()
    }

    async fn list_tools_page(
        &self,
        target: BackendTarget<'_>,
        scope: ListingScope<'_>,
        cursor: Option<String>,
        callout: &BackendCallout,
    ) -> Result<McpToolPage<Value>, McpBackendError> {
        let cluster = target.cluster.to_string();
        let scope = match scope {
            ListingScope::Session(init) => init.session_id.as_ref().unwrap().to_str().unwrap().to_owned(),
            ListingScope::Stateless { protocol_version } => format!("stateless:{protocol_version}"),
        };
        self.pages.lock().unwrap().push(PageRequest {
            cluster: cluster.clone(),
            authorization: authorization(callout),
            cursor: cursor.clone(),
            scope,
            deadline: callout.deadline,
        });
        self.page_requested.notify_one();
        if let Some(gate) = &self.page_gate {
            assert!(
                tokio::time::timeout_at(callout.deadline.into(), gate.acquire())
                    .await
                    .map_err(|_elapsed| McpBackendError::Timeout)?
                    .is_err(),
                "the gate opens by closing the semaphore"
            );
        }
        let once = self.once.lock().unwrap().remove(&cluster);
        if let Some(error) = once {
            return Err(error);
        }
        let scripts = self.scripts.lock().unwrap();
        match scripts.get(&cluster) {
            Some(Script::Pages(pages)) => {
                let index = cursor.map_or(0, |c| c.parse::<usize>().unwrap());
                let page = pages.get(index).cloned().unwrap_or_default();
                let next_cursor = (index + 1 < pages.len()).then(|| (index + 1).to_string());
                Ok(McpToolPage {
                    tools: page,
                    next_cursor,
                })
            },
            Some(Script::Fail(error)) => Err(error.clone()),
            None => Err(McpBackendError::Transport),
        }
    }
}

// -----------------------------------------------------------------------------
// Fixtures
// -----------------------------------------------------------------------------

const CURRENT_YAML: &str = r#"
backend_sessions:
  max_sessions: 16
servers:
  - name: weather
    cluster: weather-mcp
    tool_prefix: "weather_"
    discover: true
    tool_overrides:
      - name: forecast
        description: operator description
      - name: admin
        hidden: true
  - name: calendar
    cluster: calendar-mcp
    tool_prefix: "cal_"
    tools:
      - name: create_event
"#;

fn current_broker(backend: &Arc<ScriptedBackend>, yaml: &str) -> McpBrokerFilter {
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let servers = cfg.servers.clone();
    let (validated, catalog) = build_config(cfg).unwrap();
    let settings = validated.backend_sessions.clone().unwrap();
    let sessions = BackendSessions::new(
        Arc::<ScriptedBackend>::clone(backend),
        Some(crate::isolated_subrequest_client(1)),
        &settings,
        validated.supported_versions.clone(),
    )
    .unwrap();
    let discovery = validated
        .discovery
        .as_ref()
        .map(|settings| Discovery::new(settings, None, Some(crate::isolated_subrequest_client(1))));
    *McpBrokerFilter::build(&validated, catalog, &servers, Some(sessions), discovery)
}

const STATELESS_YAML: &str = r#"
protocol_profile: stateless
servers:
  - name: weather
    cluster: weather-mcp
    tool_prefix: "weather_"
    discover: true
"#;

fn stateless_broker(backend: &Arc<ScriptedBackend>, yaml: &str) -> McpBrokerFilter {
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let servers = cfg.servers.clone();
    let (validated, catalog) = build_config(cfg).unwrap();
    let pages: Arc<dyn McpToolPages> = Arc::<ScriptedBackend>::clone(backend);
    let discovery = Discovery::new(
        validated.discovery.as_ref().unwrap(),
        Some(pages),
        Some(crate::isolated_subrequest_client(1)),
    );
    *McpBrokerFilter::build(&validated, catalog, &servers, None, Some(discovery))
}

fn request(session: Option<&str>, auth: &str) -> praxis_filter::Request {
    let mut req = crate::test_utils::make_request(http::Method::POST, "/mcp");
    req.headers.insert("content-type", "application/json".parse().unwrap());
    req.headers
        .insert("mcp-protocol-version", "2025-03-26".parse().unwrap());
    req.headers.insert("authorization", auth.parse().unwrap());
    if let Some(session) = session {
        req.headers.insert("mcp-session-id", session.parse().unwrap());
    }
    req
}

/// Run one request body; return the action, the forwarded body, and the
/// routed cluster and backend session header.
async fn send(
    filter: &McpBrokerFilter,
    req: &praxis_filter::Request,
    body: &str,
) -> (FilterAction, Option<Bytes>, Option<String>, Option<String>) {
    let mut ctx = crate::test_utils::make_filter_context(req);
    ctx.current_filter_id = Some(0);
    let mut body = Some(Bytes::from(body.to_owned()));
    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    let session = ctx
        .request_headers_to_set
        .iter()
        .find(|(name, _)| name.as_str() == "mcp-session-id")
        .map(|(_, value)| value.to_str().unwrap().to_owned());
    (action, body, ctx.cluster.as_deref().map(str::to_owned), session)
}

async fn issue(filter: &McpBrokerFilter) -> String {
    let req = crate::test_utils::make_request(http::Method::POST, "/mcp");
    let (action, ..) = send(
        filter,
        &req,
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#,
    )
    .await;
    let FilterAction::Reject(rejection) = action else {
        panic!("initialize must answer locally");
    };
    rejection
        .headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("mcp-session-id"))
        .map(|(_, value)| value.clone())
        .unwrap()
}

fn json_of(action: &FilterAction) -> (u16, Value) {
    let FilterAction::Reject(rejection) = action else {
        panic!("expected a local answer");
    };
    (
        rejection.status,
        serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap(),
    )
}

const TOOLS_LIST: &str = r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#;

fn call(tool: &str) -> String {
    format!(r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"{tool}","arguments":{{}}}}}}"#)
}

async fn listed_names(filter: &McpBrokerFilter, req: &praxis_filter::Request) -> Vec<String> {
    let (action, ..) = send(filter, req, TOOLS_LIST).await;
    list_names(&action)
}

fn list_names(action: &FilterAction) -> Vec<String> {
    let (status, body) = json_of(action);
    assert_eq!(status, 200, "{body}");
    body["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["name"].as_str().unwrap().to_owned())
        .collect()
}

// -----------------------------------------------------------------------------
// Shared Discovery
// -----------------------------------------------------------------------------

#[tokio::test]
async fn concurrent_requests_share_discovery_only_without_outbound_filters() {
    for (stateless, outbound) in [(false, false), (true, false), (false, true), (true, true)] {
        let backend = Arc::new(ScriptedBackend {
            outbound_chain: outbound.then(|| {
                let mut config: Vec<praxis_core::config::FilterEntry> =
                    serde_yaml::from_str("- filter: trace_context").unwrap();
                FilterPipeline::build(&mut config, &FilterRegistry::with_builtins()).unwrap()
            }),
            ..ScriptedBackend::gated()
        });
        backend.serve("weather-mcp", &["radar"]);
        let (filter, req, body) = if stateless {
            (
                stateless_broker(&backend, STATELESS_YAML),
                stateless_request("tools/list", None),
                stateless_body("tools/list", ""),
            )
        } else {
            let filter = current_broker(&backend, CURRENT_YAML);
            let gateway = issue(&filter).await;
            (filter, request(Some(&gateway), "Bearer alice"), TOOLS_LIST.to_owned())
        };
        let mut requests = Box::pin(futures::future::join_all((0..5).map(|_| send(&filter, &req, &body))));
        assert!(futures::poll!(&mut requests).is_pending());
        backend.wait_for_page().await;
        backend.release_pages();

        let expected = if stateless {
            &["weather_radar"][..]
        } else {
            &["weather_radar", "cal_create_event"][..]
        };
        for (action, ..) in requests.await {
            assert_eq!(list_names(&action), expected);
        }
        let (action, ..) = send(&filter, &req, &body).await;
        assert_eq!(list_names(&action), expected);
        assert_eq!(backend.page_requests("weather-mcp").len(), if outbound { 6 } else { 1 });
    }
}

#[tokio::test]
async fn calls_use_the_listed_tool_when_discovery_has_outbound_filters() {
    const SERVERS: &str = "
servers:
  - name: weather
    cluster: weather-mcp
    discover: true
  - name: fallback
    cluster: fallback-mcp
    tools:
      - name: forecast
        description: static forecast
";

    for stateless in [true, false] {
        let mut config: Vec<praxis_core::config::FilterEntry> =
            serde_yaml::from_str("- filter: trace_context").unwrap();
        let backend = Arc::new(ScriptedBackend {
            outbound_chain: Some(FilterPipeline::build(&mut config, &FilterRegistry::with_builtins()).unwrap()),
            ..ScriptedBackend::default()
        });
        backend.serve("weather-mcp", &["forecast"]);
        let (filter, mut req, list_body) = if stateless {
            (
                stateless_broker(&backend, &format!("protocol_profile: stateless\n{SERVERS}")),
                stateless_request("tools/list", None),
                stateless_body("tools/list", ""),
            )
        } else {
            let filter = current_broker(&backend, &format!("backend_sessions: {{}}\n{SERVERS}"));
            let gateway = issue(&filter).await;
            (filter, request(Some(&gateway), "Bearer alice"), TOOLS_LIST.to_owned())
        };

        let (action, ..) = send(&filter, &req, &list_body).await;
        let (status, body) = json_of(&action);
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body["result"]["tools"],
            json!([{"name": "forecast", "description": "forecast from weather-mcp", "inputSchema": {"type": "object"}}])
        );

        let call_body = if stateless {
            req = stateless_request("tools/call", Some("forecast"));
            stateless_body("tools/call", r#""name":"forecast","arguments":{},"#)
        } else {
            call("forecast")
        };
        let (action, _, cluster, _) = send(&filter, &req, &call_body).await;
        assert!(matches!(action, FilterAction::Release));
        assert_eq!(cluster.as_deref(), Some("weather-mcp"));
        assert_eq!(backend.page_requests("weather-mcp").len(), 2);
    }
}

#[tokio::test]
async fn different_callers_do_not_share_a_discovery() {
    let backend = Arc::new(ScriptedBackend::gated());
    backend.serve("weather-mcp", &["radar"]);
    let filter = current_broker(&backend, CURRENT_YAML);
    let alice = request(Some(&issue(&filter).await), "Bearer alice");
    let bob = request(Some(&issue(&filter).await), "Bearer bob");
    let mut requests = Box::pin(async { tokio::join!(listed_names(&filter, &alice), listed_names(&filter, &bob)) });
    assert!(futures::poll!(&mut requests).is_pending());
    backend.wait_for_page().await;
    backend.release_pages();

    let (alice_names, bob_names) = requests.await;
    assert_eq!(alice_names, ["weather_radar", "cal_create_event"]);
    assert_eq!(bob_names, alice_names);
    let mut credentials: Vec<_> = backend
        .page_requests("weather-mcp")
        .into_iter()
        .map(|page| page.authorization)
        .collect();
    credentials.sort_unstable();
    assert_eq!(credentials, ["Bearer alice", "Bearer bob"]);
}

#[tokio::test]
async fn a_call_joins_a_list_discovery_in_flight() {
    let backend = Arc::new(ScriptedBackend::gated());
    backend.serve("weather-mcp", &["radar"]);
    let filter = current_broker(&backend, CURRENT_YAML);
    let gateway = issue(&filter).await;
    let req = request(Some(&gateway), "Bearer alice");
    let mut list = Box::pin(listed_names(&filter, &req));
    assert!(futures::poll!(&mut list).is_pending());
    backend.wait_for_page().await;

    let body = call("weather_radar");
    let mut call = Box::pin(send(&filter, &req, &body));
    assert!(futures::poll!(&mut call).is_pending());
    backend.release_pages();

    let (names, (action, _, cluster, session)) = tokio::join!(list, call);
    assert_eq!(names, ["weather_radar", "cal_create_event"]);
    assert!(matches!(action, FilterAction::Release));
    assert_eq!(cluster.as_deref(), Some("weather-mcp"));
    assert_eq!(session.as_deref(), Some("weather-mcp-1"));
    assert_eq!(backend.page_requests("weather-mcp").len(), 1);
}

#[tokio::test]
async fn unresolved_calls_report_discovery_capacity_and_can_retry() {
    const NAME: &str = "weather_radar";
    for stateless in [false, true] {
        let backend = Arc::new(ScriptedBackend::default());
        backend.serve("weather-mcp", &["radar"]);
        let (filter, mut req, body) = if stateless {
            (
                stateless_broker(&backend, STATELESS_YAML),
                stateless_request("tools/call", Some(NAME)),
                stateless_body("tools/call", r#""name":"weather_radar","arguments":{},"#),
            )
        } else {
            let filter = current_broker(&backend, CURRENT_YAML);
            let gateway = issue(&filter).await;
            (filter, request(Some(&gateway), "Bearer alice"), call(NAME))
        };
        let admission = filter.discovery.as_ref().unwrap().admission();
        let occupied = admission
            .try_acquire_many(u32::try_from(admission.available_permits()).unwrap())
            .unwrap();

        let (action, ..) = send(&filter, &req, &body).await;
        let (status, reply) = json_of(&action);
        assert_eq!(reply["error"]["data"]["reason"], "discovery_capacity", "{reply}");
        assert_eq!(reply["error"]["code"], -32603);
        assert_eq!(status, if stateless { 503 } else { 200 });
        assert!(backend.page_requests("weather-mcp").is_empty());

        drop(occupied);
        let (action, ..) = send(&filter, &req, &body).await;
        assert!(matches!(action, FilterAction::Release));
        assert_eq!(backend.page_requests("weather-mcp").len(), 1);

        let body = if stateless {
            req.headers
                .insert("mcp-name", HeaderValue::from_static("weather_missing"));
            stateless_body("tools/call", r#""name":"weather_missing","arguments":{},"#)
        } else {
            call("weather_missing")
        };
        let (action, ..) = send(&filter, &req, &body).await;
        let (status, reply) = json_of(&action);
        assert_eq!(reply["error"]["message"], "unknown tool");
        assert_eq!(status, if stateless { 400 } else { 200 });
    }
}

#[tokio::test]
async fn an_admission_failure_is_logged_and_counted_without_cache_backoff() {
    let backend = Arc::new(ScriptedBackend::gated());
    backend.serve("weather-mcp", &["radar"]);
    let filter = current_broker(&backend, CURRENT_YAML);
    let alice = request(Some(&issue(&filter).await), "Bearer alice");
    let bob = request(Some(&issue(&filter).await), "Bearer admission-test-marker");
    let admission = filter.discovery.as_ref().unwrap().admission();
    let occupied = admission
        .try_acquire_many(u32::try_from(admission.available_permits() - 1).unwrap())
        .unwrap();
    let recorder = DebuggingRecorder::new();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let mut first = Box::pin(listed_names(&filter, &alice));
    assert!(futures::poll!(&mut first).is_pending());
    backend.wait_for_page().await;
    let mut joined = Box::pin(listed_names(&filter, &alice));
    assert!(futures::poll!(&mut joined).is_pending());

    let logs = crate::test_utils::capture_log_output(|| {
        let (action, ..) = send(&filter, &bob, TOOLS_LIST).now_or_never().unwrap();
        let (_, body) = json_of(&action);
        assert_eq!(
            body["result"]["_meta"]["io.github.praxis-proxy/discoveryFailures"],
            json!([{"server": "weather", "reason": "discovery_capacity"}])
        );
    });

    backend.release_pages();
    let (first, joined) = tokio::join!(first, joined);
    assert_eq!(first, ["weather_radar", "cal_create_event"]);
    assert_eq!(joined, first);
    assert_eq!(backend.page_requests("weather-mcp").len(), 1);
    drop(occupied);
    assert_eq!(listed_names(&filter, &bob).await, first);

    let counts: Vec<_> = recorder
        .snapshotter()
        .snapshot()
        .into_vec()
        .into_iter()
        .filter(|(key, ..)| key.key().name() == METRIC_DISCOVERY_FAILURES_TOTAL)
        .collect();
    let [(key, _, _, count)] = counts.as_slice() else {
        panic!("expected one discovery failure counter");
    };
    assert_eq!(*count, DebugValue::Counter(1));
    let labels: HashMap<_, _> = key.key().labels().map(|label| (label.key(), label.value())).collect();
    assert_eq!(
        labels,
        HashMap::from([("server", "weather"), ("reason", "discovery_capacity")])
    );
    assert_eq!(logs.matches("reason=\"discovery_capacity\"").count(), 1, "{logs}");
    assert!(!logs.contains("admission-test-marker"));
}

#[tokio::test]
async fn waiters_receive_a_shared_failure_counted_once() {
    let backend = Arc::new(ScriptedBackend::gated());
    backend.fail("weather-mcp", McpBackendError::Rejected { status: 500 });
    let filter = current_broker(&backend, CURRENT_YAML);
    let gateway = issue(&filter).await;
    let req = request(Some(&gateway), "Bearer alice");
    let recorder = DebuggingRecorder::new();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let mut requests = Box::pin(futures::future::join_all(
        (0..5).map(|_| send(&filter, &req, TOOLS_LIST)),
    ));
    assert!(futures::poll!(&mut requests).is_pending());
    backend.wait_for_page().await;
    backend.release_pages();

    let expected = json!([{"server": "weather", "reason": "rejected"}]);
    for (action, ..) in requests.await {
        let (status, body) = json_of(&action);
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body["result"]["_meta"]["io.github.praxis-proxy/discoveryFailures"],
            expected
        );
    }
    assert_eq!(backend.page_requests("weather-mcp").len(), 1);
    let counts: Vec<_> = recorder
        .snapshotter()
        .snapshot()
        .into_vec()
        .into_iter()
        .filter(|(key, ..)| key.key().name() == METRIC_DISCOVERY_FAILURES_TOTAL)
        .map(|(_, _, _, value)| value)
        .collect();
    assert_eq!(counts, [DebugValue::Counter(1)]);
}

#[tokio::test]
async fn a_discovery_finishes_after_every_waiter_leaves() {
    let backend = Arc::new(ScriptedBackend::gated());
    backend.serve("weather-mcp", &["radar"]);
    let filter = stateless_broker(&backend, STATELESS_YAML);
    let req = stateless_request("tools/list", None);
    let body = stateless_body("tools/list", "");
    let mut request = Box::pin(send(&filter, &req, &body));
    assert!(futures::poll!(&mut request).is_pending());
    backend.wait_for_page().await;
    drop(request);
    backend.release_pages();

    let discovery = filter.discovery.as_ref().unwrap();
    let caller = Some(CatalogCaller::from_forwarded(&http::HeaderMap::new()));
    tokio::time::timeout(Duration::from_secs(1), async {
        while !discovery.cached(caller).needed.is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let (action, ..) = send(&filter, &req, &body).await;
    assert_eq!(list_names(&action), ["weather_radar"]);
    assert_eq!(backend.page_requests("weather-mcp").len(), 1);
}

#[tokio::test]
async fn a_waiter_stops_at_its_own_deadline() {
    let backend = Arc::new(ScriptedBackend::gated());
    backend.serve("weather-mcp", &["radar"]);
    let filter = stateless_broker(&backend, STATELESS_YAML);
    let req = stateless_request("tools/list", None);
    let body = stateless_body("tools/list", "");
    let ctx = crate::test_utils::make_filter_context(&req);
    let discovery = filter.discovery.as_ref().unwrap();
    let settings = discovery.stateless_transport().unwrap();
    // Give the request the shorter deadline an enclosing loop can impose.
    let callout = request_callout(
        &ctx,
        settings.fallback_client,
        settings.forward_headers,
        Duration::from_millis(50),
    )
    .unwrap();
    let view = BrokerView {
        servers: &filter.servers,
        static_tools: &filter.static_tools,
    };
    let caller = Some(CatalogCaller::from_forwarded(&callout.forwarded_headers));
    let mut listings = discovery.cached(caller);
    discovery
        .discover(
            view,
            RunScope::Stateless { version: "2026-07-28" },
            callout,
            &mut listings,
        )
        .await;

    let catalog = discovery.catalog(view, &listings, true);
    let failures = catalog.outage().unwrap();
    assert_eq!(failures[0].reason, "timeout");
    assert_eq!(backend.page_requests("weather-mcp").len(), 1);
    assert_eq!(discovery.cached(caller).needed, [0]);

    let mut patient = Box::pin(send(&filter, &req, &body));
    assert!(futures::poll!(&mut patient).is_pending());
    backend.release_pages();
    let (action, ..) = patient.await;
    assert_eq!(list_names(&action), ["weather_radar"]);
    let (action, ..) = send(&filter, &req, &body).await;
    assert_eq!(list_names(&action), ["weather_radar"]);
    assert_eq!(backend.page_requests("weather-mcp").len(), 1);
}

#[tokio::test]
async fn request_specific_discovery_keeps_the_callout_deadline() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.serve("weather-mcp", &["radar"]);
    let filter = stateless_broker(&backend, STATELESS_YAML);
    let req = stateless_request("tools/list", None);
    let ctx = crate::test_utils::make_filter_context(&req);
    let discovery = filter.discovery.as_ref().unwrap();
    let settings = discovery.stateless_transport().unwrap();
    let callout = request_callout(
        &ctx,
        settings.fallback_client,
        settings.forward_headers,
        Duration::from_secs(1),
    )
    .unwrap();
    let deadline = callout.deadline;
    let mut listings = discovery.cached(None);
    discovery
        .discover(
            BrokerView {
                servers: &filter.servers,
                static_tools: &filter.static_tools,
            },
            RunScope::Stateless { version: "2026-07-28" },
            callout,
            &mut listings,
        )
        .await;

    let pages = backend.page_requests("weather-mcp");
    assert_eq!(pages.len(), 1);
    assert_eq!(pages[0].deadline, deadline);
}

#[tokio::test]
async fn failed_discovery_publishes_while_session_cleanup_waits() {
    let backend = Arc::new(ScriptedBackend {
        initialized_error: Some(McpBackendError::Rejected { status: 503 }),
        cleanup_gate: Some((Notify::new(), Notify::new())),
        ..ScriptedBackend::default()
    });
    let filter = current_broker(&backend, CURRENT_YAML);
    let gateway = issue(&filter).await;
    let req = request(Some(&gateway), "Bearer alice");

    let Ok((action, ..)) = tokio::time::timeout(Duration::from_secs(1), send(&filter, &req, TOOLS_LIST)).await else {
        panic!("discovery must report the failure without waiting for termination");
    };
    let (status, body) = json_of(&action);
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["result"]["_meta"]["io.github.praxis-proxy/discoveryFailures"],
        json!([{"server": "weather", "reason": "rejected"}])
    );

    let (started, release) = backend.cleanup_gate.as_ref().unwrap();
    tokio::time::timeout(Duration::from_secs(1), started.notified())
        .await
        .unwrap();
    release.notify_one();
}

#[tokio::test]
async fn failed_discovery_retains_cleanup_when_the_pool_is_full() {
    let backend = Arc::new(ScriptedBackend {
        initialized_error: Some(McpBackendError::Rejected { status: 503 }),
        cleanup_gate: Some((Notify::new(), Notify::new())),
        ..ScriptedBackend::default()
    });
    let filter = current_broker(&backend, CURRENT_YAML);
    let sessions = filter.backend.as_ref().unwrap();
    let admission = filter.discovery.as_ref().unwrap().admission();
    let discovery_slots = admission.available_permits();
    let full = sessions
        .cleanup
        .try_acquire_many(u32::try_from(sessions.cleanup.available_permits()).unwrap())
        .unwrap();
    let gateway = issue(&filter).await;
    let req = request(Some(&gateway), "Bearer alice");

    let Ok((action, ..)) = tokio::time::timeout(Duration::from_secs(1), send(&filter, &req, TOOLS_LIST)).await else {
        panic!("discovery must report the failure while cleanup is queued");
    };
    let (_, body) = json_of(&action);
    assert_eq!(
        body["result"]["_meta"]["io.github.praxis-proxy/discoveryFailures"],
        json!([{"server": "weather", "reason": "rejected"}])
    );
    assert!(backend.cleanup_requests.lock().unwrap().is_empty());
    assert_eq!(admission.available_permits(), discovery_slots - 1);

    let released = Instant::now();
    drop(full);
    let (started, release) = backend.cleanup_gate.as_ref().unwrap();
    assert!(
        tokio::time::timeout(Duration::from_secs(1), started.notified())
            .await
            .is_ok(),
        "cleanup must run once there is room"
    );
    let attempts = backend.cleanup_requests.lock().unwrap();
    let [attempt] = attempts.as_slice() else {
        panic!("expected one cleanup attempt");
    };
    assert_eq!(attempt.cluster, "weather-mcp");
    assert_eq!(attempt.session_id.as_ref().unwrap(), "weather-mcp-1");
    assert_eq!(attempt.endpoint.as_deref(), Some("10.0.0.1:3001"));
    assert_eq!(attempt.authorization, "Bearer alice");
    assert!(attempt.deadline >= released + sessions.handshake_timeout);
    drop(attempts);
    release.notify_one();
}

// -----------------------------------------------------------------------------
// Current Profile
// -----------------------------------------------------------------------------

#[tokio::test]
async fn tools_list_discovers_inside_the_callers_backend_session() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.serve("weather-mcp", &["forecast", "radar", "admin"]);
    let filter = current_broker(&backend, CURRENT_YAML);
    let gateway = issue(&filter).await;
    let req = request(Some(&gateway), "Bearer alice");

    let (action, ..) = send(&filter, &req, TOOLS_LIST).await;
    let (_, body) = json_of(&action);
    let tools = body["result"]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["weather_forecast", "weather_radar", "cal_create_event"]);
    assert_eq!(
        tools[0]["description"], "operator description",
        "the override description wins"
    );
    assert_eq!(tools[1]["description"], "radar from weather-mcp");

    assert_eq!(
        backend.initialize_count("weather-mcp"),
        1,
        "discovery opens the session"
    );
    assert_eq!(
        backend.initialize_count("calendar-mcp"),
        0,
        "static servers are not contacted"
    );
    let pages = backend.page_requests("weather-mcp");
    assert_eq!(pages.len(), 1);
    assert_eq!(pages[0].scope, "weather-mcp-1", "listed inside the backend session");
    assert_eq!(pages[0].authorization, "Bearer alice", "with the caller's credential");

    let (action, body, cluster, session) = send(&filter, &req, &call("weather_radar")).await;
    assert!(matches!(action, FilterAction::Release), "the discovered tool routes");
    assert_eq!(cluster.as_deref(), Some("weather-mcp"));
    assert_eq!(session.as_deref(), Some("weather-mcp-1"), "the call reuses the session");
    let forwarded: Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
    assert_eq!(forwarded["params"]["name"], "radar", "the prefix is stripped");
    assert_eq!(backend.initialize_count("weather-mcp"), 1);
    assert_eq!(
        backend.page_requests("weather-mcp").len(),
        1,
        "the call uses the cached listing"
    );

    let (action, ..) = send(&filter, &req, &call("weather_admin")).await;
    let (_, body) = json_of(&action);
    assert_eq!(
        body["error"]["message"], "unknown tool",
        "a hidden tool cannot be called"
    );
}

#[tokio::test]
async fn the_catalog_is_cached_per_caller() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.serve("weather-mcp", &["radar"]);
    let filter = current_broker(&backend, CURRENT_YAML);
    let gateway = issue(&filter).await;

    listed_names(&filter, &request(Some(&gateway), "Bearer alice")).await;
    listed_names(&filter, &request(Some(&gateway), "Bearer alice")).await;
    assert_eq!(
        backend.page_requests("weather-mcp").len(),
        1,
        "a fresh listing is reused"
    );

    listed_names(&filter, &request(Some(&gateway), "Bearer bob")).await;
    let pages = backend.page_requests("weather-mcp");
    assert_eq!(pages.len(), 2, "another credential discovers its own catalog");
    assert_eq!(pages[1].authorization, "Bearer bob");
}

#[tokio::test]
async fn a_call_to_an_unlisted_name_discovers_first() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.serve("weather-mcp", &["radar"]);
    let filter = current_broker(&backend, CURRENT_YAML);
    let gateway = issue(&filter).await;
    let req = request(Some(&gateway), "Bearer alice");

    let (action, ..) = send(&filter, &req, &call("cal_create_event")).await;
    assert!(matches!(action, FilterAction::Release));
    assert!(
        backend.page_requests("weather-mcp").is_empty(),
        "a name the catalog already exposes needs no discovery"
    );

    let (action, _, cluster, _) = send(&filter, &req, &call("weather_radar")).await;
    assert!(matches!(action, FilterAction::Release), "discovery finds the name");
    assert_eq!(cluster.as_deref(), Some("weather-mcp"));
    assert_eq!(backend.page_requests("weather-mcp").len(), 1);
}

#[tokio::test]
async fn pagination_follows_next_cursor() {
    let backend = Arc::new(ScriptedBackend::default());
    let tool = |name: &str| json!({"name": name, "inputSchema": {"type": "object"}});
    backend.serve_pages("weather-mcp", vec![vec![tool("a")], vec![tool("b")], vec![tool("c")]]);
    let filter = current_broker(&backend, CURRENT_YAML);
    let gateway = issue(&filter).await;

    let names = listed_names(&filter, &request(Some(&gateway), "Bearer alice")).await;
    assert_eq!(names, ["weather_a", "weather_b", "weather_c", "cal_create_event"]);
    let cursors: Vec<Option<String>> = backend
        .page_requests("weather-mcp")
        .into_iter()
        .map(|page| page.cursor)
        .collect();
    assert_eq!(cursors, [None, Some("1".to_owned()), Some("2".to_owned())]);
}

#[tokio::test]
async fn a_failing_server_keeps_the_last_good_tools_and_is_counted() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.serve("weather-mcp", &["radar"]);
    let yaml = CURRENT_YAML.replace("backend_sessions:", "discovery:\n  max_age_ms: 20\nbackend_sessions:");
    let mut filter = current_broker(&backend, &yaml);
    let start = Instant::now();
    filter.discovery.as_mut().unwrap().set_cache_time(start);
    let gateway = issue(&filter).await;
    let req = request(Some(&gateway), "Bearer alice");
    let before = listed_names(&filter, &req).await;
    assert!(before.contains(&"weather_radar".to_owned()));

    backend.fail("weather-mcp", McpBackendError::Rejected { status: 503 });
    filter
        .discovery
        .as_mut()
        .unwrap()
        .set_cache_time(start + Duration::from_millis(30));
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    let (action, ..) = {
        let _guard = metrics::set_default_local_recorder(&recorder);
        send(&filter, &req, TOOLS_LIST).await
    };
    let (_, body) = json_of(&action);
    let names: Vec<&str> = body["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, before, "the stale listing is served while the server fails");
    assert_eq!(
        backend.page_requests("weather-mcp").len(),
        2,
        "the stale listing was retried"
    );
    let failures: Vec<String> = snapshotter
        .snapshot()
        .into_vec()
        .into_iter()
        .filter(|(key, ..)| key.key().name() == METRIC_DISCOVERY_FAILURES_TOTAL)
        .flat_map(|(key, ..)| {
            key.key()
                .labels()
                .map(|label| format!("{}={}", label.key(), label.value()))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(failures, ["server=weather", "reason=rejected"]);

    let other = listed_names(&filter, &request(Some(&gateway), "Bearer bob")).await;
    assert_eq!(
        other,
        ["cal_create_event"],
        "a caller without a good listing sees only the other servers"
    );
    assert_eq!(backend.page_requests("weather-mcp").len(), 3);

    // Failed discovery at 30 ms defers each caller's next attempt until 50 ms.
    filter
        .discovery
        .as_mut()
        .unwrap()
        .set_cache_time(start + Duration::from_millis(49));
    assert_eq!(listed_names(&filter, &req).await, before);
    listed_names(&filter, &request(Some(&gateway), "Bearer bob")).await;
    assert_eq!(
        backend.page_requests("weather-mcp").len(),
        3,
        "a failed server is not retried on every request"
    );

    filter
        .discovery
        .as_mut()
        .unwrap()
        .set_cache_time(start + Duration::from_millis(50));
    assert_eq!(listed_names(&filter, &req).await, before);
    assert_eq!(
        listed_names(&filter, &request(Some(&gateway), "Bearer bob")).await,
        ["cal_create_event"]
    );
    assert_eq!(
        backend.page_requests("weather-mcp").len(),
        5,
        "both callers retry at the cutoff"
    );
}

#[tokio::test]
async fn a_changed_listing_replaces_the_catalog_after_max_age() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.serve("weather-mcp", &["radar"]);
    let yaml = CURRENT_YAML.replace("backend_sessions:", "discovery:\n  max_age_ms: 20\nbackend_sessions:");
    let filter = current_broker(&backend, &yaml);
    let gateway = issue(&filter).await;
    let req = request(Some(&gateway), "Bearer alice");
    listed_names(&filter, &req).await;

    backend.serve("weather-mcp", &["alerts"]);
    tokio::time::sleep(Duration::from_millis(30)).await;
    let names = listed_names(&filter, &req).await;
    assert_eq!(names, ["weather_alerts", "cal_create_event"]);

    let (action, ..) = send(&filter, &req, &call("weather_radar")).await;
    let (_, body) = json_of(&action);
    assert_eq!(
        body["error"]["message"], "unknown tool",
        "a tool that left the listing gets the unknown-tool error"
    );
}

#[tokio::test]
async fn a_call_after_max_age_refreshes_only_the_owning_server() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.serve("weather-mcp", &["radar"]);
    let yaml = CURRENT_YAML.replace("backend_sessions:", "discovery:\n  max_age_ms: 20\nbackend_sessions:");
    let filter = current_broker(&backend, &yaml);
    let gateway = issue(&filter).await;
    let req = request(Some(&gateway), "Bearer alice");
    listed_names(&filter, &req).await;
    backend.serve("weather-mcp", &["alerts"]);
    tokio::time::sleep(Duration::from_millis(30)).await;

    let (action, ..) = send(&filter, &req, &call("cal_create_event")).await;
    assert!(matches!(action, FilterAction::Release));
    assert_eq!(
        backend.page_requests("weather-mcp").len(),
        1,
        "a call to another server does not wait on this one"
    );

    // No tools/list in between: the call itself refreshes the aged listing.
    let (action, ..) = send(&filter, &req, &call("weather_radar")).await;
    let (_, body) = json_of(&action);
    assert_eq!(
        body["error"]["message"], "unknown tool",
        "a call never routes on a listing past max_age"
    );
    assert_eq!(backend.page_requests("weather-mcp").len(), 2);
    let (action, _, cluster, _) = send(&filter, &req, &call("weather_alerts")).await;
    assert!(matches!(action, FilterAction::Release), "the refreshed listing routes");
    assert_eq!(cluster.as_deref(), Some("weather-mcp"));
}

#[tokio::test]
async fn a_refused_caller_loses_its_tools_at_once() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.serve("weather-mcp", &["radar"]);
    let yaml = CURRENT_YAML.replace("backend_sessions:", "discovery:\n  max_age_ms: 20\nbackend_sessions:");
    let filter = current_broker(&backend, &yaml);
    let gateway = issue(&filter).await;
    let req = request(Some(&gateway), "Bearer alice");
    assert!(listed_names(&filter, &req).await.contains(&"weather_radar".to_owned()));

    backend.fail("weather-mcp", McpBackendError::Rejected { status: 403 });
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(
        listed_names(&filter, &req).await,
        ["cal_create_event"],
        "a refusal drops the listing instead of serving it stale"
    );
    let (action, ..) = send(&filter, &req, &call("weather_radar")).await;
    let (_, body) = json_of(&action);
    assert_eq!(body["error"]["message"], "unknown tool");
}

#[tokio::test]
async fn an_expired_backend_session_is_reopened_once() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.serve("weather-mcp", &["radar"]);
    backend
        .once
        .lock()
        .unwrap()
        .insert("weather-mcp".to_owned(), McpBackendError::Rejected { status: 404 });
    let filter = current_broker(&backend, CURRENT_YAML);
    let gateway = issue(&filter).await;
    let req = request(Some(&gateway), "Bearer alice");

    let names = listed_names(&filter, &req).await;
    assert!(names.contains(&"weather_radar".to_owned()));
    let scopes: Vec<String> = backend
        .page_requests("weather-mcp")
        .into_iter()
        .map(|page| page.scope)
        .collect();
    assert_eq!(
        scopes,
        ["weather-mcp-1", "weather-mcp-2"],
        "the listing moves to a new session"
    );

    let (_, _, _, session) = send(&filter, &req, &call("weather_radar")).await;
    assert_eq!(session.as_deref(), Some("weather-mcp-2"), "calls use the new session");
}

#[tokio::test]
async fn discovery_without_a_gateway_session_is_rejected() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.serve("weather-mcp", &["radar"]);
    let filter = current_broker(&backend, CURRENT_YAML);

    let (action, ..) = send(&filter, &request(None, "Bearer alice"), TOOLS_LIST).await;
    let (status, body) = json_of(&action);
    assert_eq!(status, 400, "{body}");
    assert!(backend.page_requests("weather-mcp").is_empty());

    // A cached listing for the same credential does not bypass the check.
    let gateway = issue(&filter).await;
    listed_names(&filter, &request(Some(&gateway), "Bearer alice")).await;
    let (action, ..) = send(&filter, &request(None, "Bearer alice"), TOOLS_LIST).await;
    let (status, body) = json_of(&action);
    assert_eq!(status, 400, "a cache hit still needs a gateway session: {body}");
}

#[tokio::test]
async fn a_server_without_discovery_behaves_as_before() {
    let backend = Arc::new(ScriptedBackend::default());
    let filter = current_broker(
        &backend,
        "
backend_sessions: {}
servers:
  - name: calendar
    cluster: calendar-mcp
    tools:
      - name: create_event
",
    );
    assert!(filter.discovery.is_none());
    let names = listed_names(&filter, &request(None, "Bearer alice")).await;
    assert_eq!(names, ["create_event"]);
    assert!(backend.pages.lock().unwrap().is_empty());

    let gateway = issue(&filter).await;
    let (action, ..) = send(&filter, &request(Some(&gateway), "Bearer alice"), &call("missing")).await;
    let (status, body) = json_of(&action);
    assert_eq!(
        status, 200,
        "an unknown tool stays a JSON-RPC error on HTTP 200: {body}"
    );
    assert_eq!(body["error"]["code"], -32602);
    assert_eq!(body["error"]["message"], "unknown tool");
}

// -----------------------------------------------------------------------------
// Stateless Profile
// -----------------------------------------------------------------------------

fn stateless_request(method: &str, name: Option<&str>) -> praxis_filter::Request {
    let mut req = crate::test_utils::make_request(http::Method::POST, "/mcp");
    req.headers.insert("content-type", "application/json".parse().unwrap());
    req.headers
        .insert("mcp-protocol-version", "2026-07-28".parse().unwrap());
    req.headers.insert("mcp-method", method.parse().unwrap());
    req.headers.insert("authorization", "Bearer alice".parse().unwrap());
    if let Some(name) = name {
        req.headers.insert("mcp-name", name.parse().unwrap());
    }
    req
}

fn stateless_body(method: &str, params: &str) -> String {
    format!(
        r#"{{"jsonrpc":"2.0","id":4,"method":"{method}","params":{{{params}"_meta":{{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientInfo":{{"name":"t","version":"1"}},"io.modelcontextprotocol/clientCapabilities":{{}}}}}}}}"#
    )
}

#[tokio::test]
async fn stateless_discovery_lists_without_a_session() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.serve("weather-mcp", &["radar"]);
    let filter = stateless_broker(&backend, STATELESS_YAML);

    let (action, ..) = send(
        &filter,
        &stateless_request("tools/list", None),
        &stateless_body("tools/list", ""),
    )
    .await;
    let (status, body) = json_of(&action);
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["result"]["tools"][0]["name"], "weather_radar");
    assert!(body["result"].get("_meta").is_none(), "{body}");
    assert_eq!(
        body["result"]["cacheScope"], "private",
        "per-caller listings are private"
    );
    let pages = backend.page_requests("weather-mcp");
    assert_eq!(pages[0].scope, "stateless:2026-07-28");
    assert_eq!(pages[0].authorization, "", "no client credential reaches the server");
    assert_eq!(backend.initialize_count("weather-mcp"), 0, "no session is opened");

    let (action, body, cluster, _) = send(
        &filter,
        &stateless_request("tools/call", Some("weather_radar")),
        &stateless_body("tools/call", r#""name":"weather_radar","arguments":{},"#),
    )
    .await;
    assert!(matches!(action, FilterAction::Release), "the discovered tool routes");
    assert_eq!(cluster.as_deref(), Some("weather-mcp"));
    let forwarded: Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
    assert_eq!(forwarded["params"]["name"], "radar");
}

#[tokio::test]
async fn a_stale_stateless_catalog_is_not_cacheable() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.serve("weather-mcp", &["radar"]);
    let yaml = format!("{STATELESS_YAML}discovery:\n  max_age_ms: 20\n");
    let filter = stateless_broker(&backend, &yaml);
    let req = stateless_request("tools/list", None);
    let body = stateless_body("tools/list", "");
    let list = || send(&filter, &req, &body);
    let (action, ..) = list().await;
    let (_, body) = json_of(&action);
    assert_eq!(
        body["result"]["ttlMs"], 300_000,
        "a fresh catalog keeps the configured TTL"
    );

    backend.fail("weather-mcp", McpBackendError::Timeout);
    tokio::time::sleep(Duration::from_millis(30)).await;
    let (action, ..) = list().await;
    let (_, body) = json_of(&action);
    assert_eq!(
        body["result"]["tools"][0]["name"], "weather_radar",
        "served within the grace"
    );
    assert_eq!(body["result"]["ttlMs"], 0, "an aged catalog must not be reused");
    assert_eq!(
        body["result"]["_meta"]["io.github.praxis-proxy/discoveryFailures"],
        json!([{"server": "weather", "reason": "timeout"}])
    );
}

// -----------------------------------------------------------------------------
// Discovery Outage
// -----------------------------------------------------------------------------

/// Two discovering servers and no static one.
const DISCOVER_ONLY_YAML: &str = r#"
backend_sessions:
  max_sessions: 16
servers:
  - name: weather
    cluster: weather-mcp
    tool_prefix: "weather_"
    discover: true
  - name: maps
    cluster: maps-mcp
    tool_prefix: "maps_"
    discover: true
"#;

/// The expected outage answer: `-32603` naming each failed server.
fn assert_outage(body: &Value, servers: &Value) {
    assert_eq!(body["error"]["code"], -32603, "{body}");
    assert_eq!(body["error"]["message"], "tool discovery failed", "{body}");
    assert_eq!(&body["error"]["data"]["servers"], servers, "{body}");
    assert_eq!(body["id"], 2, "{body}");
    assert!(body.get("result").is_none(), "an outage carries no tool list: {body}");
}

#[tokio::test]
async fn an_outage_of_every_discovering_server_is_an_error() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.fail("weather-mcp", McpBackendError::Timeout);
    backend.fail("maps-mcp", McpBackendError::Rejected { status: 503 });
    let filter = current_broker(&backend, DISCOVER_ONLY_YAML);
    let gateway = issue(&filter).await;
    let req = request(Some(&gateway), "Bearer alice");
    let expected = json!([
        {"server": "weather", "reason": "timeout"},
        {"server": "maps", "reason": "rejected"},
    ]);

    let (action, ..) = send(&filter, &req, TOOLS_LIST).await;
    let (status, body) = json_of(&action);
    assert_eq!(status, 200, "the current profile answers JSON-RPC errors with 200");
    assert_outage(&body, &expected);

    let (action, ..) = send(&filter, &req, TOOLS_LIST).await;
    let (_, body) = json_of(&action);
    assert_outage(&body, &expected);
    assert_eq!(
        backend.page_requests("weather-mcp").len(),
        1,
        "a deferred retry still reports the outage instead of an empty list"
    );
}

#[tokio::test]
async fn a_partial_outage_lists_the_surviving_tools() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.fail("weather-mcp", McpBackendError::Timeout);
    backend.serve("maps-mcp", &["route"]);
    let filter = current_broker(&backend, DISCOVER_ONLY_YAML);
    let gateway = issue(&filter).await;

    let req = request(Some(&gateway), "Bearer alice");
    let expected = json!([{"server": "weather", "reason": "timeout"}]);

    for _ in 0..2 {
        let (action, ..) = send(&filter, &req, TOOLS_LIST).await;
        let (status, body) = json_of(&action);
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["result"]["tools"][0]["name"], "maps_route");
        assert_eq!(
            body["result"]["_meta"]["io.github.praxis-proxy/discoveryFailures"], expected,
            "{body}"
        );
    }
    assert_eq!(backend.page_requests("weather-mcp").len(), 1);
}

#[tokio::test]
async fn an_empty_listing_is_not_an_outage() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.serve("weather-mcp", &[]);
    backend.fail("maps-mcp", McpBackendError::Timeout);
    let filter = current_broker(&backend, DISCOVER_ONLY_YAML);
    let gateway = issue(&filter).await;

    let (action, ..) = send(&filter, &request(Some(&gateway), "Bearer alice"), TOOLS_LIST).await;
    let (_, body) = json_of(&action);

    assert_eq!(body["result"]["tools"], json!([]), "{body}");
    assert_eq!(
        body["result"]["_meta"]["io.github.praxis-proxy/discoveryFailures"],
        json!([{"server": "maps", "reason": "timeout"}])
    );
}

#[tokio::test]
async fn stateless_partial_outage_reports_the_failed_server() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.fail("weather-mcp", McpBackendError::Transport);
    backend.serve("maps-mcp", &["route"]);
    let yaml = DISCOVER_ONLY_YAML.replace("backend_sessions:\n  max_sessions: 16", "protocol_profile: stateless");
    let filter = stateless_broker(&backend, &yaml);

    let (action, ..) = send(
        &filter,
        &stateless_request("tools/list", None),
        &stateless_body("tools/list", ""),
    )
    .await;
    let (status, body) = json_of(&action);
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["result"]["tools"][0]["name"], "maps_route");
    assert_eq!(
        body["result"]["_meta"]["io.github.praxis-proxy/discoveryFailures"],
        json!([{"server": "weather", "reason": "transport"}])
    );
}

#[tokio::test]
async fn a_static_server_keeps_an_outage_a_success() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.fail("weather-mcp", McpBackendError::Timeout);
    let filter = current_broker(&backend, CURRENT_YAML);
    let gateway = issue(&filter).await;

    let names = listed_names(&filter, &request(Some(&gateway), "Bearer alice")).await;

    assert_eq!(names, ["cal_create_event"]);
}

#[tokio::test]
async fn a_refused_caller_with_no_other_server_gets_an_outage() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.serve("weather-mcp", &["radar"]);
    let yaml = STATELESS_YAML.replace("protocol_profile: stateless\n", "backend_sessions: {}\n");
    let filter = current_broker(&backend, &yaml);
    let gateway = issue(&filter).await;
    let req = request(Some(&gateway), "Bearer alice");
    assert_eq!(listed_names(&filter, &req).await, ["weather_radar"]);

    backend.fail("weather-mcp", McpBackendError::Rejected { status: 403 });
    let (action, ..) = send(&filter, &request(Some(&gateway), "Bearer bob"), TOOLS_LIST).await;
    let (_, body) = json_of(&action);

    assert_outage(&body, &json!([{"server": "weather", "reason": "rejected"}]));
}

#[tokio::test]
async fn a_stateless_outage_is_a_502() {
    let backend = Arc::new(ScriptedBackend::default());
    backend.fail("weather-mcp", McpBackendError::Transport);
    let filter = stateless_broker(&backend, STATELESS_YAML);

    let (action, ..) = send(
        &filter,
        &stateless_request("tools/list", None),
        &stateless_body("tools/list", ""),
    )
    .await;
    let (status, body) = json_of(&action);

    assert_eq!(status, 502, "{body}");
    assert_eq!(body["error"]["code"], -32603, "{body}");
    assert_eq!(body["error"]["message"], "tool discovery failed", "{body}");
    assert_eq!(
        body["error"]["data"]["servers"],
        json!([{"server": "weather", "reason": "transport"}]),
        "{body}"
    );
}

// -----------------------------------------------------------------------------
// Config
// -----------------------------------------------------------------------------

fn config_error(yaml: &str) -> String {
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    build_config(cfg).err().unwrap().to_string()
}

#[test]
fn discovery_config_is_validated() {
    let cases = [
        (
            "servers:\n  - {name: s, cluster: c, discover: true}\n",
            "discover: true requires backend_sessions",
        ),
        (
            "servers:\n  - {name: s, cluster: c, tool_overrides: [{name: t, hidden: true}]}\n",
            "tool_overrides requires discover: true",
        ),
        (
            "backend_sessions: {}\nservers:\n  - {name: s, cluster: c, discover: true, tools: [{name: t}]}\n",
            "tools are not allowed with discover: true",
        ),
        (
            "backend_sessions: {}\nservers:\n  - name: s\n    cluster: c\n    discover: true\n    tool_overrides: \
             [{name: t}, {name: t, hidden: true}]\n",
            "two tool overrides for 't'",
        ),
        (
            "discovery: {}\nservers:\n  - {name: s, cluster: c}\n",
            "discovery requires at least one server",
        ),
        (
            "backend_sessions: {}\ndiscovery: {outbound_filters: []}\nservers:\n  - {name: s, cluster: c, discover: \
             true}\n",
            "discovery.outbound_filters requires protocol_profile 'stateless'",
        ),
        (
            "backend_sessions: {}\ndiscovery: {max_entries: 0}\nservers:\n  - {name: s, cluster: c, discover: true}\n",
            "discovery.max_entries must be between",
        ),
        (
            "backend_sessions: {}\ndiscovery: {timeout_ms: 0}\nservers:\n  - {name: s, cluster: c, discover: true}\n",
            "discovery.timeout_ms must be greater than 0",
        ),
        (
            "protocol_profile: stateless\ncache_scope: public\nservers:\n  - {name: s, cluster: c, discover: true}\n",
            "cache_scope 'public' conflicts",
        ),
    ];
    for (yaml, expected) in cases {
        let error = config_error(yaml);
        assert!(error.contains(expected), "{yaml}: {error}");
    }
}

#[test]
fn removed_discovery_fields_are_unknown() {
    let cases = [
        "servers:\n  - {name: s, cluster: c, discover: true, tool_policy: read_only}\n",
        "servers:\n  - name: s\n    cluster: c\n    tools: [{name: t, hidden: true}]\n",
        "discovery: {forward_headers: [authorization]}\nservers: []\n",
        "discovery: {idle_timeout_ms: 1}\nservers: []\n",
        "discovery: {max_concurrency: 1}\nservers: []\n",
    ];
    for yaml in cases {
        let error = serde_yaml::from_str::<McpBrokerConfig>(yaml).unwrap_err().to_string();
        assert!(error.contains("unknown field"), "{yaml}: {error}");
    }
}

#[test]
fn discovery_defaults_apply_without_a_discovery_block() {
    let cfg: McpBrokerConfig =
        serde_yaml::from_str("protocol_profile: stateless\nservers:\n  - {name: s, cluster: c, discover: true}\n")
            .unwrap();
    let (validated, _) = build_config(cfg).unwrap();
    let discovery = validated.discovery.unwrap();
    assert_eq!(discovery.max_entries, 1_024);
    assert_eq!(discovery.max_age, Duration::from_secs(300));
    assert_eq!(discovery.max_tools, 128);
    assert_eq!(discovery.timeout, Duration::from_secs(5));
    assert_eq!(discovery.stateless.unwrap().max_response_bytes, 1_048_576);
    assert!(discovery.servers[0].is_some());

    let cfg: McpBrokerConfig = serde_yaml::from_str(
        "backend_sessions: {}\ndiscovery: {timeout_ms: 2000}\nservers:\n  - {name: s, cluster: c, discover: true}\n",
    )
    .unwrap();
    let (validated, _) = build_config(cfg).unwrap();
    assert_eq!(
        validated.discovery.unwrap().timeout,
        Duration::from_secs(2),
        "the current profile takes the discovery deadline too"
    );
}
