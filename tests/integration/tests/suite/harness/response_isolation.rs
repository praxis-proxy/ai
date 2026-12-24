// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Loopback fixture for testing stored Responses with two authenticated clients.

use std::{collections::HashMap, time::Duration};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use http::{HeaderName, HeaderValue, header::AUTHORIZATION};
use praxis_filter::{FilterAction, FilterError, HttpFilter, HttpFilterContext};
use praxis_test_utils::{
    CapturedHttpRequest, HttpBackendEvent, HttpBackendGuard, ProxyGuard, TempSqlite, example_config_path, free_port,
    http_send, parse_body, parse_status, patch_yaml, registry_with, start_proxy_with_registry,
};
use serde_json::{Value, json};

pub(crate) const RESPONSES_PATH: &str = "/v1/responses";
// Subrequests strip reserved prefixes, so use a regular fixture header.
pub(crate) const ORIGINAL_STORE_HEADER: &str = "x-test-original-store";
const OWNER_HEADER: &str = "x-authenticated-state-owner";
const TEST_OWNER_FILTER: &str = "test_responses_owner";

#[derive(Clone, Copy)]
pub(crate) enum TestOwner {
    A,
    B,
}

impl TestOwner {
    pub(crate) fn fixture_value(self) -> &'static str {
        match self {
            Self::A => "synthetic-responses-key-a",
            Self::B => "synthetic-responses-key-b",
        }
    }

    fn assertion(self) -> String {
        // Keep tenant and issuer identical so the scope must distinguish subjects.
        let subject = match self {
            Self::A => "owner-a",
            Self::B => "owner-b",
        };
        let owner = serde_json::to_vec(&["test-tenant", "https://issuer.example", subject]).unwrap();
        format!("v1.{}", URL_SAFE_NO_PAD.encode(owner))
    }
}

pub(crate) struct StoredResponses {
    proxy: ProxyGuard,
    // Drop the proxy before removing its database.
    _db: TempSqlite,
}

impl StoredResponses {
    /// Reuse the streaming Responses pipeline with a fresh store and a synthetic
    /// bearer-to-owner boundary. `opt_in_storage` rewrites explicit `store`
    /// values to `true` before classification on this test listener only.
    pub(crate) fn start(backend_port: u16, opt_in_storage: bool) -> Self {
        let db = TempSqlite::new("response_isolation");
        let proxy_port = free_port();
        let yaml = std::fs::read_to_string(example_config_path("openai/responses/client-tool-compat.yaml"))
            .expect("streaming Responses example should exist");
        let patched = patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3001", backend_port)]));
        let mut pipeline: serde_yaml::Value = serde_yaml::from_str(&patched).expect("example YAML should parse");
        let filters = pipeline["filter_chains"][0]["filters"]
            .as_sequence_mut()
            .expect("example should have a Responses pipeline");
        let owner_index = filters
            .iter()
            .position(|filter| filter["filter"] == "state_owner")
            .expect("example should install a state owner");
        filters.remove(owner_index);
        let store = filters
            .iter_mut()
            .find(|filter| filter["filter"] == "openai_responses_store")
            .expect("example should install a Responses store");
        store["database_url"] = serde_yaml::Value::from(db.url());
        filters.splice(..0, owner_boundary(opt_in_storage));
        let yaml = serde_yaml::to_string(&pipeline).expect("owned pipeline should serialize");
        let config = praxis_core::config::Config::from_yaml(&yaml).expect("owned pipeline config should parse");
        let registry = registry_with(TEST_OWNER_FILTER, || Box::new(TestOwnerBoundary));
        Self {
            proxy: start_proxy_with_registry(&config, &registry),
            _db: db,
        }
    }

    pub(crate) fn addr(&self) -> &str {
        self.proxy.addr()
    }

    pub(crate) fn get(&self, owner: TestOwner, id: &str) -> (u16, Value) {
        self.request(owner, "GET", &format!("{RESPONSES_PATH}/{id}"), None)
    }

    pub(crate) fn create(&self, owner: TestOwner, body: &Value) -> (u16, Value) {
        self.request(owner, "POST", RESPONSES_PATH, Some(body))
    }

    pub(crate) fn assert_foreign_response_hidden(&self, owner: TestOwner, model: &str, id: &str, markers: &[&str]) {
        let (retrieve_status, retrieve_body) = self.get(owner, id);
        assert_rejected("retrieve", retrieve_status, 404, &retrieve_body, markers);
        let (items_status, items_body) =
            self.request(owner, "GET", &format!("{RESPONSES_PATH}/{id}/input_items"), None);
        assert_rejected("input_items", items_status, 404, &items_body, markers);
        let (replay_status, replay_body) =
            self.request(owner, "GET", &format!("{RESPONSES_PATH}/{id}?stream=true"), None);
        assert_rejected("replay", replay_status, 404, &replay_body, markers);
        let (continue_status, continue_body) = self.create(
            owner,
            &json!({"model": model, "input": "Continue the response", "previous_response_id": id}),
        );
        assert_rejected("continue", continue_status, 404, &continue_body, markers);
        let (delete_status, delete_body) = self.request(owner, "DELETE", &format!("{RESPONSES_PATH}/{id}"), None);
        assert_rejected("delete", delete_status, 404, &delete_body, markers);
    }

    fn request(&self, owner: TestOwner, method: &str, path: &str, body: Option<&Value>) -> (u16, Value) {
        let bear = owner.fixture_value();
        let raw_request = match body {
            Some(payload) => {
                let encoded = payload.to_string();
                format!(
                    "{method} {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {bear}\r\n\
                     Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{encoded}",
                    encoded.len(),
                )
            },
            None => format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {bear}\r\n\
                 Connection: close\r\n\r\n",
            ),
        };
        let raw = http_send(self.addr(), &raw_request);
        let status = parse_status(&raw);
        let body_text = parse_body(&raw);
        let parsed = serde_json::from_str(&body_text).unwrap_or_else(|err| {
            panic!("Responses lifecycle probe {method} {path} returned non-JSON (status {status}): {err}\n{body_text}")
        });
        (status, parsed)
    }
}

/// Authenticate only the two synthetic keys. Publish the assertion before
/// body pre-read, where `state_owner` can already be called.
struct TestOwnerBoundary;

#[async_trait::async_trait]
impl HttpFilter for TestOwnerBoundary {
    fn name(&self) -> &'static str {
        TEST_OWNER_FILTER
    }

    fn runs_request_head(&self) -> bool {
        true
    }

    async fn on_request_head(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        let assertion_header = HeaderName::from_static(OWNER_HEADER);
        ctx.request_headers_to_remove.extend([
            AUTHORIZATION,
            HeaderName::from_static("x-api-key"),
            assertion_header.clone(),
            HeaderName::from_static(ORIGINAL_STORE_HEADER),
        ]);
        let mut credentials = ctx.request.headers.get_all(AUTHORIZATION).iter();
        let key = credentials
            .next()
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix("Bearer "));
        if credentials.next().is_none()
            && let Some(owner) = [TestOwner::A, TestOwner::B]
                .into_iter()
                .find(|owner| key == Some(owner.fixture_value()))
        {
            let value = HeaderValue::from_str(&owner.assertion()).expect("synthetic owner assertion should be ASCII");
            ctx.request_headers_to_set.push((assertion_header, value));
        }
        Ok(FilterAction::Continue)
    }

    async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }
}

fn owner_boundary(opt_in_storage: bool) -> Vec<serde_yaml::Value> {
    // state_owner consumes its assertion on the first body chunk, before
    // json_body evaluates this condition again at EOF.
    let storage_opt_in = if opt_in_storage {
        format!(
            r#"
- filter: json_body
  conditions:
    - when:
        methods: [POST]
        path: {RESPONSES_PATH}
  request_extract:
    - pointer: /store
      header: {ORIGINAL_STORE_HEADER}
  request_replace:
    - pointer: /store
      value: true
  on_invalid: reject
"#,
        )
    } else {
        String::new()
    };
    let yaml = format!(
        r#"
- filter: {TEST_OWNER_FILTER}
{storage_opt_in}
- filter: state_owner
  mode: trusted_owner
  header: {OWNER_HEADER}
"#,
    );
    serde_yaml::from_str(&yaml).expect("test owner boundary should parse")
}

fn assert_rejected(operation: &str, status: u16, expected: u16, body: &Value, markers: &[&str]) {
    assert_eq!(status, expected, "foreign response {operation} should be rejected");
    assert!(body["error"].is_object(), "{operation} should return an error object");
    for marker in markers {
        assert!(!json_contains_marker(body, marker), "{operation} leaked stored content");
    }
}

fn json_contains_marker(value: &Value, marker: &str) -> bool {
    match value {
        Value::String(text) => text.contains(marker),
        Value::Array(items) => items.iter().any(|item| json_contains_marker(item, marker)),
        Value::Object(fields) => fields
            .iter()
            .any(|(key, value)| key.contains(marker) || json_contains_marker(value, marker)),
        _ => false,
    }
}

/// Consume the next inference call. All other backend events are failures,
/// including attempts to forward a local lifecycle probe.
pub(crate) async fn next_inference(backend: &mut HttpBackendGuard) -> CapturedHttpRequest {
    let event = tokio::time::timeout(Duration::from_secs(5), backend.next_event())
        .await
        .expect("expected inference request should arrive")
        .expect("backend observation channel should stay open");
    let HttpBackendEvent::Request(request) = event else {
        panic!("unexpected backend event: {event:?}");
    };
    assert_eq!(request.method, "POST", "only inference should reach the backend");
    assert_eq!(
        request.path, RESPONSES_PATH,
        "inference must use the Responses endpoint"
    );
    for name in ["authorization", "x-api-key", OWNER_HEADER] {
        assert!(
            !request.headers.contains_key(name),
            "{name} reached the inference backend"
        );
    }
    request
}

pub(crate) async fn assert_no_extra_inference(backend: &mut HttpBackendGuard) {
    assert!(
        tokio::time::timeout(Duration::from_millis(250), backend.next_event())
            .await
            .is_err(),
        "a local operation or extra inference turn reached the backend"
    );
}

#[test]
#[should_panic(expected = "continue leaked stored content")]
fn rejects_leaked_multiline_content() {
    let marker = "First line\nSay \"hello\".";
    let body = json!({"error": {"details": [{"message": format!("Stored turn: {marker}")}]}});
    assert_rejected("continue", 400, 400, &body, &[marker]);
}
