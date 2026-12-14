// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Unit tests for MCP static catalog filter.

use base64::Engine as _;
use bytes::Bytes;
use praxis_filter::PreparedMcpTool;

use super::{
    config::{McpBrokerConfig, McpServerConfig, build_config, validate_server_clusters, validate_server_paths},
    *,
};
use crate::agentic::mcp::{
    config::DEFAULT_MAX_BODY_BYTES,
    protocol::{
        PROTOCOL_VERSION_CURRENT, PROTOCOL_VERSION_STATELESS_2026_07_28, ProtocolProfile, SUPPORTED_VERSIONS_CURRENT,
    },
};

// -----------------------------------------------------------------------------
// Config Tests
// -----------------------------------------------------------------------------

#[test]
fn parse_minimal_config() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
    let filter = McpBrokerFilter::from_config(&yaml).unwrap();
    assert_eq!(filter.name(), "mcp", "filter name should be mcp");
}

#[test]
fn reject_zero_max_body_bytes() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("max_body_bytes: 0").unwrap();
    let err = McpBrokerFilter::from_config(&yaml).err().expect("should fail");
    assert!(
        err.to_string().contains("must be greater than 0"),
        "error should mention max_body_bytes: {err}"
    );
}

#[test]
fn duplicate_server_names_rejected() {
    let yaml = r#"
servers:
  - name: weather
    cluster: weather-mcp
    tools:
      - name: get_weather
  - name: weather
    cluster: weather2-mcp
    tools:
      - name: forecast
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "duplicate server names should fail");
    assert!(
        result.err().unwrap().to_string().contains("duplicate server name"),
        "error should mention duplicate server name"
    );
}

#[test]
fn empty_server_name_rejected() {
    let yaml = r#"
servers:
  - name: ""
    cluster: cluster1
    tools: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "empty server name should fail");
    assert!(
        result.err().unwrap().to_string().contains("must not be empty"),
        "error should mention empty name"
    );
}

#[test]
fn empty_cluster_rejected() {
    let yaml = r#"
servers:
  - name: weather
    cluster: ""
    tools: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "empty cluster should fail");
    assert!(
        result.err().unwrap().to_string().contains("cluster must not be empty"),
        "error should mention empty cluster"
    );
}

#[test]
fn server_path_must_start_with_slash() {
    let yaml = r#"
servers:
  - name: bad
    cluster: c
    path: "no-leading-slash"
    tools: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "path without leading slash should fail");
    assert!(
        result.err().unwrap().to_string().contains("must start with /"),
        "error should mention leading slash"
    );
}

#[test]
fn server_path_rejects_double_slash() {
    let yaml = r#"
servers:
  - name: bad
    cluster: c
    path: "//evil"
    tools: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "path starting with // should fail");
    assert!(
        result.err().unwrap().to_string().contains("must not start with //"),
        "error should mention double slash"
    );
}

#[test]
fn server_path_rejects_traversal() {
    let yaml = r#"
servers:
  - name: bad
    cluster: c
    path: "/backend/../etc/passwd"
    tools: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "path with .. traversal should fail");
    assert!(
        result.err().unwrap().to_string().contains("traversal"),
        "error should mention traversal"
    );
}

#[test]
fn server_path_rejects_percent_encoded_traversal() {
    let yaml = r#"
servers:
  - name: bad
    cluster: c
    path: "/backend/%2e%2e/secret"
    tools: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "percent-encoded .. should fail");
    assert!(
        result.err().unwrap().to_string().contains("traversal"),
        "error should mention traversal"
    );
}

#[test]
fn server_path_rejects_mixed_encoded_traversal() {
    let yaml = r#"
servers:
  - name: bad
    cluster: c
    path: "/backend/.%2e/secret"
    tools: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "mixed-encoded .. should fail");
    assert!(
        result.err().unwrap().to_string().contains("traversal"),
        "error should mention traversal"
    );
}

#[test]
fn server_path_rejects_reverse_mixed_traversal() {
    let yaml = r#"
servers:
  - name: bad
    cluster: c
    path: "/backend/%2e./secret"
    tools: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "reverse mixed-encoded .. should fail");
    assert!(
        result.err().unwrap().to_string().contains("traversal"),
        "error should mention traversal"
    );
}

#[test]
fn server_path_allows_long_dot_segment() {
    let long_encoded_dot_segment = "%2e".repeat(258);
    let yaml = format!(
        r#"
servers:
  - name: ok
    cluster: c
    path: "/backend/{long_encoded_dot_segment}/resource"
    tools: []
"#
    );
    let cfg: McpBrokerConfig = serde_yaml::from_str(&yaml).unwrap();
    let result = build_config(cfg);
    assert!(
        result.is_ok(),
        "long dot-only segments are not '..' traversal and should not overflow"
    );
}

#[test]
fn server_path_rejects_scheme_authority() {
    let yaml = r#"
servers:
  - name: bad
    cluster: c
    path: "http://example.com/mcp"
    tools: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "path with scheme/authority should fail");
    assert!(
        result.err().unwrap().to_string().contains("scheme/authority"),
        "error should mention scheme/authority"
    );
}

#[test]
fn public_path_with_query_rejected() {
    let yaml = r#"
path: "/mcp?x=1"
servers: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "public path with query should fail");
    assert!(
        result.err().unwrap().to_string().contains("query string"),
        "error should mention query string"
    );
}

#[test]
fn server_path_with_query_rejected() {
    let yaml = r#"
servers:
  - name: bad
    cluster: c
    path: "/mcp?session=abc"
    tools: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "server path with query should fail");
    assert!(
        result.err().unwrap().to_string().contains("query string"),
        "error should mention query string"
    );
}

#[test]
fn server_path_with_spaces_rejected() {
    let yaml = r#"
servers:
  - name: bad
    cluster: c
    path: "/backend/my path"
    tools: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "path with spaces should fail URI parsing");
    assert!(
        result.err().unwrap().to_string().contains("not a valid URI"),
        "error should mention invalid URI"
    );
}

#[test]
fn public_path_no_leading_slash_rejected() {
    let yaml = r#"
path: "no-slash"
servers: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "public path without leading slash should fail");
    assert!(
        result.err().unwrap().to_string().contains("must start with /"),
        "error should mention leading slash"
    );
}

#[test]
fn public_path_double_slash_rejected() {
    let yaml = r#"
path: "//evil"
servers: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "public path with // should fail");
}

#[test]
fn valid_server_path_accepted() {
    let yaml = r#"
servers:
  - name: ok
    cluster: c
    path: "/backend/v1/mcp"
    tools: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    assert!(build_config(cfg).is_ok(), "valid path should be accepted");
}

#[test]
fn duplicate_exposed_tool_names_rejected() {
    let yaml = r#"
servers:
  - name: server1
    cluster: cluster1
    tools:
      - name: search
  - name: server2
    cluster: cluster2
    tools:
      - name: search
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "duplicate exposed tool names should fail");
    assert!(
        result
            .err()
            .unwrap()
            .to_string()
            .contains("duplicate exposed tool name"),
        "error should mention duplicate exposed tool name"
    );
}

#[test]
fn same_tool_name_different_prefixes_valid() {
    let yaml = r#"
servers:
  - name: server1
    cluster: cluster1
    tool_prefix: "s1_"
    tools:
      - name: search
  - name: server2
    cluster: cluster2
    tool_prefix: "s2_"
    tools:
      - name: search
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_ok(), "same tool name with different prefixes should be valid");
    let (_, catalog) = result.unwrap();
    assert_eq!(catalog.len(), 2, "catalog should have two tools");
    assert_eq!(catalog[0].exposed_name, "s1_search", "first tool should be s1_search");
    assert_eq!(catalog[1].exposed_name, "s2_search", "second tool should be s2_search");
}

#[test]
fn invalid_schema_rejected_by_default() {
    let yaml = r#"
servers:
  - name: server1
    cluster: cluster1
    tools:
      - name: bad_tool
        inputSchema: "not-an-object"
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "non-object schema should fail with reject_server");
    assert!(
        result
            .err()
            .unwrap()
            .to_string()
            .contains("inputSchema must be a JSON object"),
        "error should mention JSON object schema"
    );
}

#[test]
fn input_schema_type_must_be_object() {
    let yaml = r#"
servers:
  - name: server1
    cluster: cluster1
    tools:
      - name: bad_tool
        inputSchema:
          type: string
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "inputSchema.type other than object should fail");
    assert!(
        result
            .err()
            .unwrap()
            .to_string()
            .contains("inputSchema.type must be 'object'"),
        "error should mention inputSchema object type"
    );
}

#[test]
fn invalid_schema_filtered_out() {
    let yaml = r#"
invalid_tool_policy: filter_out
servers:
  - name: server1
    cluster: cluster1
    tools:
      - name: bad_tool
        inputSchema: "not-an-object"
      - name: good_tool
        inputSchema:
          type: object
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_ok(), "filter_out should not reject config");
    let (_, catalog) = result.unwrap();
    assert_eq!(catalog.len(), 1, "only the valid tool should remain");
    assert_eq!(
        catalog[0].exposed_name, "good_tool",
        "the valid tool should be good_tool"
    );
}

#[test]
fn schema_alias_still_builds_input_schema() {
    let yaml = r#"
servers:
  - name: server1
    cluster: cluster1
    tools:
      - name: alias_tool
        schema:
          type: object
          properties:
            city:
              type: string
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let (_, catalog) = build_config(cfg).unwrap();
    assert_eq!(
        catalog[0].input_schema["type"], "object",
        "schema alias should populate MCP inputSchema"
    );
}

#[test]
fn missing_input_schema_defaults_to_object() {
    let yaml = r#"
servers:
  - name: server1
    cluster: cluster1
    tools:
      - name: no_params
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let (_, catalog) = build_config(cfg).unwrap();
    assert_eq!(
        catalog[0].input_schema,
        serde_json::json!({"type": "object", "additionalProperties": false}),
        "tools without configured schema should expose a valid MCP inputSchema"
    );
}

#[test]
fn tool_name_empty_rejected() {
    let yaml = r#"
servers:
  - name: server1
    cluster: cluster1
    tools:
      - name: ""
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "empty tool name should fail");
    assert!(
        result.err().unwrap().to_string().contains("empty name"),
        "error should mention empty name"
    );
}

#[test]
fn build_config_minimal() {
    let yaml = "{}";
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let (validated, catalog) = build_config(cfg).unwrap();
    assert!(catalog.is_empty(), "empty config should produce no catalog tools");
    assert_eq!(validated.path, "/mcp", "default public path");
    assert_eq!(
        validated.default_version, PROTOCOL_VERSION_CURRENT,
        "minimal config should default to current protocol version"
    );
    assert_eq!(
        validated.supported_versions,
        SUPPORTED_VERSIONS_CURRENT
            .iter()
            .map(|s| (*s).to_owned())
            .collect::<Vec<_>>(),
        "minimal config should default to current profile supported versions"
    );
}

#[test]
fn validate_server_paths_rejects_no_leading_slash() {
    let servers = vec![McpServerConfig {
        name: "bad".to_owned(),
        cluster: "c".to_owned(),
        path: "no-slash".to_owned(),
        discover: false,
        tool_prefix: None,
        tool_overrides: vec![],
        tools: vec![],
    }];
    let result = validate_server_paths(&servers);
    assert!(result.is_err(), "path without leading slash should fail");
    assert!(
        result.err().unwrap().to_string().contains("must start with /"),
        "error should mention leading slash"
    );
}

#[test]
fn validate_server_paths_rejects_second_server_bad_path() {
    let servers = vec![
        McpServerConfig {
            name: "ok".to_owned(),
            cluster: "c1".to_owned(),
            path: "/valid".to_owned(),
            discover: false,
            tool_prefix: None,
            tool_overrides: vec![],
            tools: vec![],
        },
        McpServerConfig {
            name: "bad".to_owned(),
            cluster: "c2".to_owned(),
            path: "missing-slash".to_owned(),
            discover: false,
            tool_prefix: None,
            tool_overrides: vec![],
            tools: vec![],
        },
    ];
    let result = validate_server_paths(&servers);
    assert!(
        result.is_err(),
        "should reject config when only the second server has an invalid path"
    );
    assert!(
        result.err().unwrap().to_string().contains("must start with /"),
        "error should mention leading slash"
    );
}

#[test]
fn valid_cluster_name_passes() {
    let servers = vec![McpServerConfig {
        name: "s".to_owned(),
        cluster: "my-cluster".to_owned(),
        path: "/mcp".to_owned(),
        discover: false,
        tool_prefix: None,
        tool_overrides: vec![],
        tools: vec![],
    }];
    assert!(
        validate_server_clusters(&servers).is_ok(),
        "valid non-empty cluster name should pass"
    );
}

#[test]
#[expect(clippy::too_many_lines, reason = "comprehensive catalog entry assertions")]
fn build_config_with_tools_and_prefix() {
    let yaml = r#"
servers:
  - name: weather
    cluster: weather-mcp
    path: /backend/mcp
    tool_prefix: "wx_"
    tools:
      - name: get_forecast
        description: Get the forecast
        inputSchema:
          type: object
          properties:
            city:
              type: string
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let (_, catalog) = build_config(cfg).unwrap();
    assert_eq!(catalog.len(), 1, "should produce one catalog tool");
    assert_eq!(
        catalog[0].exposed_name, "wx_get_forecast",
        "exposed name should be prefixed"
    );
    assert_eq!(
        catalog[0].original_name, "get_forecast",
        "original name should be preserved"
    );
    assert_eq!(catalog[0].server_name, "weather", "server_name should match config");
    assert!(
        catalog[0].input_schema.get("properties").is_some(),
        "input_schema should preserve configured schema with properties"
    );
    assert_eq!(
        catalog[0].input_schema["type"], "object",
        "input_schema type should be object"
    );
    assert_eq!(
        catalog[0].input_schema["properties"]["city"]["type"], "string",
        "input_schema should preserve property types"
    );
    assert_eq!(
        catalog[0].cluster, "weather-mcp",
        "cluster should be preserved in catalog entry"
    );
    assert_eq!(
        catalog[0].backend_path, "/backend/mcp",
        "backend_path should be preserved in catalog entry"
    );
}

// -----------------------------------------------------------------------------
// Filter Behavior Tests (Current Profile)
// -----------------------------------------------------------------------------

#[tokio::test]
async fn initialize_returns_session_and_id() {
    let filter = make_broker_filter();
    let body_str =
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{}}}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 200, "initialize should return 200");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            assert!(
                body_str.contains("protocolVersion"),
                "should contain protocolVersion: {body_str}"
            );
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["result"]["serverInfo"]["name"], "praxis");
            assert!(
                parsed["result"]["serverInfo"]["version"].is_string(),
                "serverInfo is an MCP Implementation, which requires version"
            );
            assert_session_id_format(rejection);
        },
        _ => panic!("expected Reject with 200"),
    }
}

#[tokio::test]
async fn initialize_extracts_protocol_version() {
    let filter = make_broker_filter();
    let body_str =
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{}}}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let _action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert_eq!(
        ctx.filter_metadata.get("mcp.protocol_version"),
        Some("2025-03-26"),
        "should extract protocol version from initialize params"
    );
}

#[tokio::test]
async fn initialize_with_string_id_escaping() {
    let filter = make_broker_filter();
    let body_str = r#"{"jsonrpc":"2.0","id":"req\"\\1","method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{}}}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 200, "initialize should return 200");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(
                parsed["id"].as_str().unwrap(),
                "req\"\\1",
                "id with quotes and backslashes should round-trip correctly"
            );
        },
        _ => panic!("expected Reject with 200"),
    }
}

#[tokio::test]
async fn ping_preserves_numeric_id() {
    let filter = make_broker_filter();
    let body_str = r#"{"jsonrpc":"2.0","id":42,"method":"ping"}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 200, "ping should return 200");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            assert!(
                body_str.contains(r#""id":42"#),
                "ping should preserve numeric id: {body_str}"
            );
            assert!(
                body_str.contains(r#""result":{}"#),
                "ping should return empty result: {body_str}"
            );
        },
        _ => panic!("expected Reject with 200"),
    }
}

#[tokio::test]
async fn ping_preserves_string_id() {
    let filter = make_broker_filter();
    let body_str = r#"{"jsonrpc":"2.0","id":"abc","method":"ping"}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 200, "ping should return 200");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            assert!(
                body_str.contains(r#""id":"abc""#),
                "ping should preserve string id: {body_str}"
            );
        },
        _ => panic!("expected Reject with 200"),
    }
}

#[tokio::test]
async fn notifications_initialized_returns_202() {
    let filter = make_broker_filter();
    let body_str = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 202, "notifications/initialized should return 202");
            assert!(
                rejection.body.is_none(),
                "accepted notifications should not include a JSON-RPC response body"
            );
        },
        _ => panic!("expected Reject with 202"),
    }
}

#[tokio::test]
async fn notifications_initialized_with_id_rejected() {
    let filter = make_broker_filter();
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"notifications/initialized"}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(
                rejection.status, 200,
                "notification methods with ids should return a JSON-RPC invalid request response"
            );
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            assert!(
                body_str.contains("-32600"),
                "invalid notification request should return -32600: {body_str}"
            );
        },
        _ => panic!("expected Reject with JSON-RPC error"),
    }
}

#[tokio::test]
async fn ping_with_null_id_rejected() {
    let filter = make_broker_filter();
    let body_str = r#"{"jsonrpc":"2.0","id":null,"method":"ping"}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(
                rejection.status, 200,
                "null request ids should return a JSON-RPC error response"
            );
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            assert!(
                body_str.contains("-32600"),
                "null request ids should return invalid request: {body_str}"
            );
            assert!(
                body_str.contains(r#""id":null"#),
                "invalid id response should use null id: {body_str}"
            );
        },
        _ => panic!("expected Reject with JSON-RPC error"),
    }
}

#[tokio::test]
async fn ping_with_missing_id_rejected() {
    let filter = make_broker_filter();
    let body_str = r#"{"jsonrpc":"2.0","method":"ping"}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(
                rejection.status, 200,
                "request methods without ids should return a JSON-RPC error response"
            );
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            assert!(
                body_str.contains("-32600"),
                "missing request ids should return invalid request: {body_str}"
            );
        },
        _ => panic!("expected Reject with JSON-RPC error"),
    }
}

#[tokio::test]
async fn ping_with_fractional_id_rejected_with_null_id() {
    let filter = make_broker_filter();
    let body_str = r#"{"jsonrpc":"2.0","id":1.5,"method":"ping"}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(
                rejection.status, 200,
                "fractional request ids should return a JSON-RPC error response"
            );
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            assert!(
                body_str.contains(r#""id":null"#),
                "invalid numeric ids should not be echoed back: {body_str}"
            );
        },
        _ => panic!("expected Reject with JSON-RPC error"),
    }
}

#[tokio::test]
async fn tools_list_returns_prefixed_catalog() {
    let filter = make_broker_filter();
    let body_str = r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 200, "tools/list should return 200");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            assert!(
                body_str.contains("weather_get_weather"),
                "should contain prefixed weather tool: {body_str}"
            );
            assert!(
                body_str.contains("cal_create_event"),
                "should contain prefixed calendar tool: {body_str}"
            );
            assert_tools_list_schema_defaults(body_str);
        },
        _ => panic!("expected Reject with 200"),
    }
}

#[tokio::test]
async fn current_profile_tools_call_returns_unsupported() {
    let filter = make_broker_filter();
    let body_str =
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"weather_get_weather","arguments":{}}}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 200, "current-profile tools/call must return -32601");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            assert!(
                body_str.contains("-32601"),
                "current-profile tools/call must return -32601: {body_str}"
            );
        },
        FilterAction::Release => panic!("current-profile tools/call must not return Release"),
        _ => panic!("expected Reject with JSON-RPC error"),
    }
}

#[tokio::test]
async fn unsupported_method_returns_method_not_found() {
    let filter = make_broker_filter();
    let body_str = r#"{"jsonrpc":"2.0","id":7,"method":"resources/list"}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(
                rejection.status, 200,
                "unsupported method should return a JSON-RPC error response"
            );
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            assert!(
                body_str.contains("-32601"),
                "unsupported method should return -32601: {body_str}"
            );
        },
        FilterAction::Release => panic!("unsupported method must not return Release"),
        _ => panic!("expected Reject with JSON-RPC error"),
    }
}

#[tokio::test]
async fn delete_with_session_returns_204() {
    let filter = make_broker_filter();
    let mut req = crate::test_utils::make_request(http::Method::DELETE, "/mcp");
    req.headers.insert("mcp-session-id", "mcp-test-123".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let action = filter.on_request(&mut ctx).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 204, "DELETE with session should return 204");
        },
        _ => panic!("expected Reject with 204"),
    }
}

#[tokio::test]
async fn delete_without_session_returns_400() {
    let filter = make_broker_filter();
    let req = crate::test_utils::make_request(http::Method::DELETE, "/mcp");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let action = filter.on_request(&mut ctx).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "DELETE without session should return 400");
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn non_post_on_request_body_continues() {
    let filter = make_broker_filter();
    let req = crate::test_utils::make_request(http::Method::GET, "/mcp");
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body: Option<Bytes> = None;

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(
        matches!(action, FilterAction::Continue),
        "non-POST on_request_body should Continue"
    );
}

#[tokio::test]
async fn malformed_json_rejected() {
    let filter = make_broker_filter();
    let body_str = "not json";
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "malformed JSON should return 400");
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn missing_method_rejected() {
    let filter = make_broker_filter();
    let body_str = r#"{"jsonrpc":"2.0","id":1}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "missing method should return 400");
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[test]
fn body_access_is_read_write() {
    let filter = make_broker_filter();
    assert_eq!(
        filter.request_body_access(),
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional),
        "Praxis should declare ReadWrite body access"
    );
}

#[test]
fn body_mode_is_stream_buffer() {
    let filter = make_broker_filter();
    assert_eq!(
        filter.request_body_mode(),
        BodyMode::StreamBuffer {
            max_bytes: Some(DEFAULT_MAX_BODY_BYTES)
        },
        "Praxis should use StreamBuffer body mode"
    );
}

#[test]
fn static_catalog_builds_correctly() {
    let filter = make_broker_filter();
    let catalog: Vec<&CatalogTool> = filter.static_catalog.tools().collect();
    assert_eq!(catalog.len(), 2, "catalog should have two tools");
    assert_eq!(
        catalog[0].exposed_name, "weather_get_weather",
        "first tool exposed name"
    );
    assert_eq!(catalog[0].original_name, "get_weather", "first tool original name");
    assert_eq!(catalog[0].server_name, "weather", "first tool server name");
    assert_eq!(catalog[1].exposed_name, "cal_create_event", "second tool exposed name");
    assert_eq!(catalog[1].original_name, "create_event", "second tool original name");
    assert_eq!(catalog[1].server_name, "calendar", "second tool server name");
}

#[tokio::test]
async fn get_request_rejected_in_on_request() {
    let filter = make_broker_filter();
    let req = crate::test_utils::make_request(http::Method::GET, "/mcp");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let action = filter.on_request(&mut ctx).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 405, "GET should return 405");
        },
        _ => panic!("expected Reject with 405"),
    }
}

#[tokio::test]
async fn none_body_continues() {
    let filter = make_broker_filter();
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body: Option<Bytes> = None;

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(matches!(action, FilterAction::Continue), "None body should Continue");
}

#[tokio::test]
async fn control_char_method_not_written_to_metadata() {
    let filter = make_broker_filter();
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\\u0000inject\"}",
    ));

    let _action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(
        ctx.filter_metadata.get("mcp.method").is_none(),
        "method with control chars should not be written to metadata"
    );
}

#[tokio::test]
async fn control_char_protocol_version_not_written() {
    let filter = make_broker_filter();
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025\\u000003-26\",\"capabilities\":{}}}";
    let mut body = Some(Bytes::from(body_str));

    let _action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(
        ctx.filter_metadata.get("mcp.protocol_version").is_none(),
        "protocol version with control chars should not be written to metadata"
    );
}

#[tokio::test]
async fn post_to_wrong_path_returns_404() {
    let filter = make_broker_filter();
    let mut req = crate::test_utils::make_request(http::Method::POST, "/not-mcp");
    req.headers.insert("content-type", "application/json".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 404, "POST to non-MCP path should return 404");
        },
        _ => panic!("expected Reject with 404"),
    }
}

#[tokio::test]
async fn delete_to_wrong_path_returns_404() {
    let filter = make_broker_filter();
    let mut req = crate::test_utils::make_request(http::Method::DELETE, "/not-mcp");
    req.headers.insert("mcp-session-id", "mcp-test".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let action = filter.on_request(&mut ctx).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 404, "DELETE to non-MCP path should return 404");
        },
        _ => panic!("expected Reject with 404"),
    }
}

#[tokio::test]
async fn partial_chunk_before_eos_continues() {
    let filter = make_broker_filter();
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(r#"{"jsonrpc":"2.0","#));

    let action = filter.on_request_body(&mut ctx, &mut body, false).await.unwrap();

    assert!(
        matches!(action, FilterAction::Continue),
        "partial chunk before EOS should Continue"
    );
}

#[tokio::test]
async fn full_body_at_eos_handles() {
    let filter = make_broker_filter();
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 200, "full body at EOS should handle ping");
        },
        _ => panic!("expected Reject with 200 for ping at EOS"),
    }
}

#[tokio::test]
async fn ping_with_query_param_matches_configured_mcp_path() {
    let filter = make_broker_filter();
    let mut req = crate::test_utils::make_request(http::Method::POST, "/mcp?x=1");
    req.headers.insert("content-type", "application/json".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 200, "POST /mcp?x=1 should match MCP path");
        },
        _ => panic!("expected Reject with 200 for ping on /mcp?x=1"),
    }
}

#[tokio::test]
async fn delete_with_query_param_matches_configured_mcp_path() {
    let filter = make_broker_filter();
    let mut req = crate::test_utils::make_request(http::Method::DELETE, "/mcp?x=1");
    req.headers.insert("mcp-session-id", "mcp-test".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let action = filter.on_request(&mut ctx).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 204, "DELETE /mcp?x=1 should match MCP path");
        },
        _ => panic!("expected Reject with 204 for DELETE on /mcp?x=1"),
    }
}

// -----------------------------------------------------------------------------
// Protocol Profile Config Tests
// -----------------------------------------------------------------------------

#[test]
fn default_profile_config_preserves_current_behavior() {
    let filter = make_broker_filter();
    assert_eq!(
        filter.protocol_profile,
        ProtocolProfile::Current,
        "default profile should be Current"
    );
    assert_eq!(
        filter.default_version, PROTOCOL_VERSION_CURRENT,
        "default version should match centralized constant"
    );
    assert!(
        !filter.supported_versions.is_empty(),
        "supported versions should not be empty"
    );
    assert!(
        filter.supported_versions.contains(&filter.default_version),
        "default version should appear in supported versions"
    );
}

#[test]
fn explicit_current_profile_parses() {
    let yaml = r#"
protocol_profile: current
servers:
  - name: s
    cluster: c
    tools: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let (validated, _catalog) = build_config(cfg).unwrap();
    assert_eq!(
        validated.protocol_profile,
        ProtocolProfile::Current,
        "explicit 'current' should parse"
    );
}

#[test]
fn unsupported_profile_rejects_at_config_load() {
    let yaml = r#"
protocol_profile: nonexistent
servers:
  - name: s
    cluster: c
    tools: []
"#;
    let result = serde_yaml::from_str::<McpBrokerConfig>(yaml);
    assert!(result.is_err(), "unknown protocol_profile should reject at parse time");
}

#[test]
fn explicit_supported_versions_parses() {
    let yaml = r#"
supported_versions: ["2025-03-26"]
default_version: "2025-03-26"
servers:
  - name: s
    cluster: c
    tools: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let (validated, _catalog) = build_config(cfg).unwrap();
    assert_eq!(
        validated.supported_versions,
        vec!["2025-03-26"],
        "explicit supported_versions should parse"
    );
    assert_eq!(
        validated.default_version, "2025-03-26",
        "explicit default_version should parse"
    );
}

#[test]
fn default_version_not_in_supported_versions_rejected() {
    let yaml = r#"
supported_versions: ["2025-03-26"]
default_version: "9999-12-31"
servers: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "default_version not in supported_versions should fail");
    assert!(
        result
            .err()
            .unwrap()
            .to_string()
            .contains("must appear in supported_versions"),
        "error should mention supported_versions"
    );
}

#[test]
fn empty_supported_versions_rejected() {
    let yaml = r#"
supported_versions: []
servers: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "empty supported_versions should fail");
    assert!(
        result.err().unwrap().to_string().contains("must not be empty"),
        "error should mention empty supported_versions"
    );
}

#[test]
fn unsupported_supported_version_rejected() {
    let yaml = r#"
supported_versions: ["9999-12-31"]
default_version: "9999-12-31"
servers: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "version not implemented by this build should fail");
    assert!(
        result
            .err()
            .unwrap()
            .to_string()
            .contains("not implemented by this build"),
        "error should mention build implementation"
    );
}

#[test]
fn unsupported_default_version_rejected_even_when_listed() {
    let yaml = r#"
supported_versions: ["2025-03-26", "9999-12-31"]
default_version: "9999-12-31"
servers: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(
        result.is_err(),
        "unimplemented version in supported_versions should fail even if default_version matches"
    );
}

#[tokio::test]
async fn explicit_current_version_preserves_initialize_response() {
    let filter = make_broker_filter_with_versions("2025-03-26");
    let body_str =
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{}}}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 200, "initialize should return 200");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(
                parsed["result"]["protocolVersion"], "2025-03-26",
                "explicit default_version should appear in initialize response"
            );
            assert!(
                rejection.headers.iter().any(|(k, _)| k == "mcp-session-id"),
                "initialize should still return mcp-session-id"
            );
        },
        _ => panic!("expected Reject with 200"),
    }
}

// -----------------------------------------------------------------------------
// Version Negotiation Tests
// -----------------------------------------------------------------------------

#[tokio::test]
async fn initialize_echoes_supported_requested_version() {
    let filter = make_broker_filter_with_versions("2025-03-26");
    let body_str =
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{}}}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(
                parsed["result"]["protocolVersion"], "2025-03-26",
                "should echo the client's requested version when it is supported"
            );
        },
        _ => panic!("expected Reject with 200"),
    }
}

#[tokio::test]
async fn initialize_unsupported_requested_version_falls_back_to_default() {
    let filter = make_broker_filter_with_versions("2025-03-26");
    let body_str =
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"9999-12-31","capabilities":{}}}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(
                parsed["result"]["protocolVersion"], "2025-03-26",
                "unsupported client version should fall back to default_version"
            );
        },
        _ => panic!("expected Reject with 200"),
    }
}

#[tokio::test]
async fn initialize_missing_version_falls_back_to_default() {
    let filter = make_broker_filter_with_versions("2025-03-26");
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":{}}}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(
                parsed["result"]["protocolVersion"], "2025-03-26",
                "missing client version should fall back to default_version"
            );
        },
        _ => panic!("expected Reject with 200"),
    }
}

#[test]
fn default_version_only_config_uses_default_supported_versions() {
    let yaml = r#"
default_version: "2025-03-26"
servers: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let (validated, _catalog) = build_config(cfg).unwrap();
    assert_eq!(
        validated.supported_versions,
        vec!["2025-03-26"],
        "omitting supported_versions should default to profile versions"
    );
}

// -----------------------------------------------------------------------------
// Stateless Profile Config Tests
// -----------------------------------------------------------------------------

#[test]
fn stateless_profile_parses_from_yaml() {
    let yaml = r#"
protocol_profile: stateless
servers:
  - name: s
    cluster: c
    tools: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let (validated, _catalog) = build_config(cfg).unwrap();
    assert_eq!(
        validated.protocol_profile,
        ProtocolProfile::Stateless,
        "stateless profile should parse"
    );
}

#[test]
fn stateless_profile_defaults_to_2026_07_28() {
    let yaml = r#"
protocol_profile: stateless
servers: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let (validated, _catalog) = build_config(cfg).unwrap();
    assert_eq!(
        validated.default_version, PROTOCOL_VERSION_STATELESS_2026_07_28,
        "stateless profile should default to 2026-07-28"
    );
    assert_eq!(
        validated.supported_versions,
        vec![PROTOCOL_VERSION_STATELESS_2026_07_28],
        "stateless profile should default supported_versions to 2026-07-28"
    );
}

#[test]
fn current_profile_rejects_2026_07_28_version() {
    let yaml = r#"
protocol_profile: current
supported_versions: ["2026-07-28"]
default_version: "2026-07-28"
servers: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "current profile should reject 2026-07-28");
    assert!(
        result.err().unwrap().to_string().contains("not compatible"),
        "error should mention profile incompatibility"
    );
}

#[test]
fn stateless_profile_rejects_2025_03_26_version() {
    let yaml = r#"
protocol_profile: stateless
supported_versions: ["2025-03-26"]
default_version: "2025-03-26"
servers: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "stateless profile should reject 2025-03-26");
    assert!(
        result.err().unwrap().to_string().contains("not compatible"),
        "error should mention profile incompatibility"
    );
}

#[test]
fn stateless_cache_ttl_zero_allowed() {
    let yaml = r#"
protocol_profile: stateless
cache_ttl_ms: 0
servers: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let (validated, _catalog) = build_config(cfg).unwrap();
    assert_eq!(validated.cache_ttl_ms, 0, "cache_ttl_ms 0 should be accepted");
}

#[test]
fn stateless_unknown_cache_scope_rejected() {
    let yaml = r#"
protocol_profile: stateless
cache_scope: shared
servers: []
"#;
    let result = serde_yaml::from_str::<McpBrokerConfig>(yaml);
    assert!(result.is_err(), "unknown cache_scope should fail at parse time");
}

#[test]
fn current_profile_rejects_explicit_cache_scope_private() {
    let yaml = r#"
protocol_profile: current
cache_scope: private
servers: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "current profile should reject cache_scope");
    assert!(
        result
            .err()
            .unwrap()
            .to_string()
            .contains("cache_scope requires protocol_profile 'stateless'"),
        "error should mention stateless requirement"
    );
}

#[test]
fn current_profile_rejects_explicit_cache_scope_public() {
    let yaml = r#"
protocol_profile: current
cache_scope: public
servers: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(
        result.is_err(),
        "current profile should reject cache_scope even when public"
    );
    assert!(
        result
            .err()
            .unwrap()
            .to_string()
            .contains("cache_scope requires protocol_profile 'stateless'"),
        "error should mention stateless requirement"
    );
}

#[test]
fn current_profile_rejects_explicit_cache_ttl_ms() {
    let yaml = r#"
protocol_profile: current
cache_ttl_ms: 60000
servers: []
"#;
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "current profile should reject cache_ttl_ms");
    assert!(
        result
            .err()
            .unwrap()
            .to_string()
            .contains("cache_ttl_ms requires protocol_profile 'stateless'"),
        "error should mention stateless requirement"
    );
}

// -----------------------------------------------------------------------------
// Current-Profile Regression Tests
// -----------------------------------------------------------------------------

#[tokio::test]
async fn current_initialize_still_returns_session_header() {
    let filter = make_broker_filter();
    let body_str =
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{}}}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert!(
                rejection.headers.iter().any(|(k, _)| k == "mcp-session-id"),
                "current profile initialize must return mcp-session-id header"
            );
        },
        _ => panic!("expected Reject with 200"),
    }
}

#[tokio::test]
async fn current_delete_session_cleanup_still_works() {
    let filter = make_broker_filter();
    let mut req = crate::test_utils::make_request(http::Method::DELETE, "/mcp");
    req.headers
        .insert("mcp-session-id", "mcp-test-cleanup".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let action = filter.on_request(&mut ctx).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(
                rejection.status, 204,
                "current profile DELETE with session should return 204"
            );
        },
        _ => panic!("expected Reject with 204"),
    }
}

#[tokio::test]
async fn current_tools_list_shape_unchanged() {
    let filter = make_broker_filter();
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert!(
                parsed["result"]["tools"].is_array(),
                "current tools/list should have tools array"
            );
            assert!(
                parsed["result"].get("resultType").is_none(),
                "current tools/list should not include resultType"
            );
            assert!(
                parsed["result"].get("ttlMs").is_none(),
                "current tools/list should not include ttlMs"
            );
            assert!(
                parsed["result"].get("cacheScope").is_none(),
                "current tools/list should not include cacheScope"
            );
        },
        _ => panic!("expected Reject with 200"),
    }
}

#[tokio::test]
async fn current_default_config_does_not_require_stateless_headers() {
    let filter = make_broker_filter();
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
    let req = make_mcp_request();
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(
                rejection.status, 200,
                "current profile should not require MCP-Protocol-Version or Mcp-Method headers"
            );
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            assert!(
                body_str.contains(r#""result":{}"#),
                "current profile ping should succeed without stateless headers: {body_str}"
            );
        },
        _ => panic!("expected Reject with 200"),
    }
}

// -----------------------------------------------------------------------------
// Stateless Broker Unit Tests
// -----------------------------------------------------------------------------

#[tokio::test]
#[expect(clippy::too_many_lines, reason = "comprehensive response shape assertions")]
async fn server_discover_returns_supported_versions_and_cache_metadata() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("server/discover", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(stateless_body("server/discover", 1, None)));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 200, "server/discover should return 200");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["result"]["resultType"], "complete");
            assert_eq!(
                parsed["result"]["supportedVersions"][0],
                PROTOCOL_VERSION_STATELESS_2026_07_28
            );
            assert!(parsed["result"]["ttlMs"].is_number(), "should include ttlMs");
            assert_eq!(parsed["result"]["cacheScope"], "public");
            assert!(
                parsed["result"]["capabilities"]["tools"].is_object(),
                "should advertise tools capability"
            );
            assert_eq!(parsed["result"]["serverInfo"]["name"], "praxis");
            assert!(
                parsed["result"]["serverInfo"]["version"].is_string(),
                "serverInfo must include version"
            );
            assert!(
                !rejection.headers.iter().any(|(k, _)| k == "mcp-session-id"),
                "stateless server/discover must not return mcp-session-id"
            );
        },
        _ => panic!("expected Reject with 200"),
    }
}

#[tokio::test]
async fn stateless_tools_list_returns_result_type_and_cache_metadata() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/list", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(stateless_body("tools/list", 1, None)));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 200, "stateless tools/list should return 200");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["result"]["resultType"], "complete");
            assert!(parsed["result"]["ttlMs"].is_number(), "should include ttlMs");
            assert_eq!(parsed["result"]["cacheScope"], "public");
            assert!(parsed["result"]["tools"].is_array(), "should include tools array");
            assert!(
                !rejection.headers.iter().any(|(k, _)| k == "mcp-session-id"),
                "stateless tools/list must not return mcp-session-id"
            );
        },
        _ => panic!("expected Reject with 200"),
    }
}

#[tokio::test]
async fn stateless_initialize_returns_method_not_found_without_session_header() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("initialize", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(stateless_body("initialize", 1, None)));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(
                rejection.status, 404,
                "stateless initialize should return 404 per draft Streamable HTTP"
            );
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], -32601, "should return method not found");
            assert_eq!(
                parsed["error"]["message"], "method not found: use server/discover for stateless profiles",
                "should guide clients to server/discover"
            );
            assert!(
                !rejection.headers.iter().any(|(k, _)| k == "mcp-session-id"),
                "stateless initialize must not return mcp-session-id"
            );
        },
        _ => panic!("expected Reject with JSON-RPC error"),
    }
}

#[tokio::test]
async fn stateless_delete_returns_405() {
    let filter = make_stateless_broker_filter();
    let req = crate::test_utils::make_request(http::Method::DELETE, "/mcp");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let action = filter.on_request(&mut ctx).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 405, "stateless DELETE should return 405");
        },
        _ => panic!("expected Reject with 405"),
    }
}

#[tokio::test]
async fn stateless_ignores_mcp_session_id_header() {
    let filter = make_stateless_broker_filter();
    let mut req = make_stateless_mcp_request("server/discover", None);
    req.headers
        .insert("mcp-session-id", "should-be-ignored".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(stateless_body("server/discover", 1, None)));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(
                rejection.status, 200,
                "stateless server/discover should succeed even with session header"
            );
            assert!(
                !rejection.headers.iter().any(|(k, _)| k == "mcp-session-id"),
                "stateless response must not echo mcp-session-id"
            );
        },
        _ => panic!("expected Reject with 200"),
    }
}

#[tokio::test]
async fn stateless_missing_protocol_header_rejected() {
    let filter = make_stateless_broker_filter();
    let mut req = crate::test_utils::make_request(http::Method::POST, "/mcp");
    req.headers.insert("content-type", "application/json".parse().unwrap());
    req.headers.insert("mcp-method", "ping".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(stateless_body("ping", 1, None)));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "missing protocol header should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_missing_body_meta_version_rejected() {
    let filter = make_stateless_broker_filter();
    let mut req = crate::test_utils::make_request(http::Method::POST, "/mcp");
    req.headers.insert("content-type", "application/json".parse().unwrap());
    req.headers
        .insert("mcp-protocol-version", "2026-07-28".parse().unwrap());
    req.headers.insert("mcp-method", "ping".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "missing body _meta version should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_protocol_header_body_mismatch_rejected() {
    let filter = make_stateless_broker_filter();
    let mut req = crate::test_utils::make_request(http::Method::POST, "/mcp");
    req.headers.insert("content-type", "application/json".parse().unwrap());
    req.headers
        .insert("mcp-protocol-version", "2026-07-28".parse().unwrap());
    req.headers.insert("mcp-method", "ping".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"ping","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2025-03-26","io.modelcontextprotocol/clientInfo":{"name":"test","version":"1.0"},"io.modelcontextprotocol/clientCapabilities":{}}}}"#;
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "header/body version mismatch should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_unsupported_protocol_version_returns_32022() {
    let filter = make_stateless_broker_filter();
    let mut req = crate::test_utils::make_request(http::Method::POST, "/mcp");
    req.headers.insert("content-type", "application/json".parse().unwrap());
    req.headers
        .insert("mcp-protocol-version", "9999-12-31".parse().unwrap());
    req.headers.insert("mcp-method", "ping".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"ping","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"9999-12-31","io.modelcontextprotocol/clientInfo":{"name":"test","version":"1.0"},"io.modelcontextprotocol/clientCapabilities":{}}}}"#;
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "unsupported version should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_UNSUPPORTED_VERSION);
            assert!(
                parsed["error"]["data"]["supported"].is_array(),
                "should include supported versions"
            );
            assert!(
                parsed["error"]["data"]["requested"].is_string(),
                "should include requested version"
            );
            assert_eq!(parsed["id"], 1, "should preserve request id");
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_missing_mcp_method_rejected() {
    let filter = make_stateless_broker_filter();
    let mut req = crate::test_utils::make_request(http::Method::POST, "/mcp");
    req.headers.insert("content-type", "application/json".parse().unwrap());
    req.headers
        .insert("mcp-protocol-version", "2026-07-28".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(stateless_body("ping", 1, None)));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "missing Mcp-Method should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_mcp_method_mismatch_rejected() {
    let filter = make_stateless_broker_filter();
    let mut req = make_stateless_mcp_request("tools/list", None);
    req.headers.insert("mcp-method", "tools/call".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(stateless_body("tools/list", 1, None)));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "method mismatch should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_tools_call_requires_mcp_name() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/call", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_body_with_params("tools/call", 1, r#""name":"weather_get_weather","arguments":{}"#);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "tools/call without Mcp-Name should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_tools_call_mcp_name_mismatch_rejected() {
    let filter = make_stateless_broker_filter();
    let mut req = make_stateless_mcp_request("tools/call", Some("wrong_tool"));
    req.headers.insert("mcp-method", "tools/call".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_body_with_params("tools/call", 1, r#""name":"weather_get_weather","arguments":{}"#);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "Mcp-Name mismatch should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_tools_call_base64_mcp_name_matches_body() {
    let filter = make_stateless_broker_filter();
    let tool_name = "weather_get_weather";
    let encoded = base64::engine::general_purpose::STANDARD.encode(tool_name);
    let sentinel = format!("=?base64?{encoded}?=");
    let mut req = make_stateless_mcp_request("tools/call", None);
    req.headers.insert("mcp-name", sentinel.parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_body_with_params("tools/call", 1, r#""name":"weather_get_weather","arguments":{}"#);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(
        matches!(action, FilterAction::Release),
        "base64-encoded Mcp-Name matching body should pass validation and route to backend"
    );
    assert_eq!(
        ctx.cluster.as_deref(),
        Some("weather-mcp"),
        "should select weather-mcp cluster"
    );
}

#[tokio::test]
async fn stateless_tools_call_malformed_base64_name_rejected() {
    let filter = make_stateless_broker_filter();
    let mut req = make_stateless_mcp_request("tools/call", None);
    req.headers
        .insert("mcp-name", "=?base64?!!!invalid!!!?=".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_body_with_params("tools/call", 1, r#""name":"weather_get_weather","arguments":{}"#);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "malformed base64 Mcp-Name should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_tools_list_spurious_mcp_name_rejected() {
    let filter = make_stateless_broker_filter();
    let mut req = make_stateless_mcp_request("tools/list", None);
    req.headers.insert("mcp-name", "spurious".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(stateless_body("tools/list", 1, None)));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(
                rejection.status, 400,
                "spurious Mcp-Name on tools/list should return 400"
            );
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_notifications_initialized_returns_method_not_found() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("notifications/initialized", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_notification_body("notifications/initialized");
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 404, "stateless notifications should be unsupported");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], -32601);
        },
        _ => panic!("expected Reject with 404"),
    }
}

#[tokio::test]
async fn stateless_ping_returns_method_not_found() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("ping", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(stateless_body("ping", 1, None)));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 404, "stateless ping should return 404");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], -32601, "should return method not found");
            assert_eq!(parsed["error"]["message"], "method not found");
        },
        _ => panic!("expected Reject with 404"),
    }
}

#[tokio::test]
async fn stateless_ping_invalid_id_wins_before_method_not_found() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("ping", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = r#"{"jsonrpc":"2.0","id":1.5,"method":"ping","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientInfo":{"name":"test","version":"1.0"},"io.modelcontextprotocol/clientCapabilities":{}}}}"#;
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(
                rejection.status, 200,
                "invalid id should return a JSON-RPC error response"
            );
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(
                parsed["error"]["code"], -32600,
                "invalid id must win before stateless ping method-not-found"
            );
        },
        _ => panic!("expected Reject with JSON-RPC error"),
    }
}

#[tokio::test]
async fn stateless_logging_set_level_returns_method_not_found() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("logging/setLevel", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut body = Some(Bytes::from(stateless_body("logging/setLevel", 1, None)));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 404, "stateless logging/setLevel should return 404");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], -32601, "should return method not found");
        },
        _ => panic!("expected Reject with 404"),
    }
}

#[tokio::test]
async fn stateless_notifications_roots_list_changed_returns_method_not_found() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("notifications/roots/list_changed", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_notification_body("notifications/roots/list_changed");
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(
                rejection.status, 404,
                "stateless notifications/roots/list_changed should return 404"
            );
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], -32601, "should return method not found");
        },
        _ => panic!("expected Reject with 404"),
    }
}

#[tokio::test]
async fn stateless_notification_missing_mcp_method_rejected() {
    let filter = make_stateless_broker_filter();
    let mut req = crate::test_utils::make_request(http::Method::POST, "/mcp");
    req.headers.insert("content-type", "application/json".parse().unwrap());
    req.headers
        .insert("mcp-protocol-version", "2026-07-28".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_notification_body("notifications/initialized");
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "missing Mcp-Method should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_notification_mcp_method_mismatch_rejected() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("ping", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_notification_body("notifications/initialized");
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "Mcp-Method mismatch should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn string_json_rpc_id_with_quotes_preserved_in_stateless_error() {
    let filter = make_stateless_broker_filter();
    let mut req = crate::test_utils::make_request(http::Method::POST, "/mcp");
    req.headers.insert("content-type", "application/json".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = r#"{"jsonrpc":"2.0","id":"req\"\\1","method":"ping","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientInfo":{"name":"test","version":"1.0"},"io.modelcontextprotocol/clientCapabilities":{}}}}"#;
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "missing header should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(
                parsed["id"].as_str().unwrap(),
                "req\"\\1",
                "string id with quotes and backslashes should round-trip correctly in error responses"
            );
        },
        _ => panic!("expected Reject with 400"),
    }
}

// -----------------------------------------------------------------------------
// Stateless Metadata Shape Tests
// -----------------------------------------------------------------------------

#[tokio::test]
async fn stateless_missing_client_info_rejected() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/list", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}"#;
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "missing clientInfo should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_null_client_info_rejected() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/list", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientInfo":null,"io.modelcontextprotocol/clientCapabilities":{}}}}"#;
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "null clientInfo should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_string_client_info_rejected() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/list", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientInfo":"not-an-object","io.modelcontextprotocol/clientCapabilities":{}}}}"#;
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "string clientInfo should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_client_info_missing_name_rejected() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/list", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientInfo":{"version":"1.0"},"io.modelcontextprotocol/clientCapabilities":{}}}}"#;
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "clientInfo missing name should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_client_info_missing_version_rejected() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/list", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientInfo":{"name":"test"},"io.modelcontextprotocol/clientCapabilities":{}}}}"#;
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "clientInfo missing version should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_array_client_capabilities_rejected() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/list", None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientInfo":{"name":"test","version":"1.0"},"io.modelcontextprotocol/clientCapabilities":["not","an","object"]}}}"#;
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "array clientCapabilities should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], ERR_HEADER_MISMATCH);
        },
        _ => panic!("expected Reject with 400"),
    }
}

// -----------------------------------------------------------------------------
// Stateless Tools/Call Routing Tests
// -----------------------------------------------------------------------------

#[tokio::test]
async fn resolve_publishes_tool_facts_and_target() {
    let filter = make_resolve_stateless_broker_filter();
    let request = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&request);
    ctx.current_filter_id = Some(17);
    ctx.extensions.insert(authenticated_identity("alice").await);
    let mut body = Some(Bytes::from(stateless_body_with_params(
        "tools/call",
        1,
        r#""name":"weather_get_weather","arguments":{"city":"Dublin"}"#,
    )));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(
        matches!(action, FilterAction::Continue),
        "a known valid call should resolve"
    );
    let facts = ctx.extensions.get::<PreparedMcpTool>().expect("prepared tool facts");
    assert_eq!(facts.name, "get_weather");
    assert_eq!(facts.server_id, "weather");
    assert_eq!(
        ctx.filter_metadata.get("mcp.method"),
        Some("tools/call"),
        "the parsed MCP method must be available before authorization"
    );
    let resolved = ctx
        .extensions
        .get::<ResolvedToolCall>()
        .expect("the exact resolved catalog target must be published");
    assert_eq!(resolved.exposed_name, "weather_get_weather");
    assert_eq!(resolved.request_id, serde_json::json!(1));
    assert_eq!(resolved.tool.cluster, "weather-mcp");
}

#[tokio::test]
async fn resolve_fails_closed_without_a_verified_identity() {
    let filter = make_resolve_stateless_broker_filter();
    let request = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&request);
    ctx.current_filter_id = Some(17);
    let mut body = Some(Bytes::from(stateless_body_with_params(
        "tools/call",
        1,
        r#""name":"weather_get_weather","arguments":{}"#,
    )));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(
        matches!(action, FilterAction::Reject(rejection) if rejection.status == 401),
        "an anonymous request must not resolve a tool target"
    );
    assert!(ctx.extensions.get::<ResolvedToolCall>().is_none());
}

/// Resolution's target survives a catalog change between resolution and
/// dispatch, and the `tools/call` dispatch forwards preserves a policy
/// stage's post-resolution argument rewrite: exercised as a broker-private
/// call into [`finalize_resolved_call`], standing in for the real
/// authorization gate that only a trusted Core policy stage can satisfy
/// (`consume_resolved_call`'s gate is covered separately, and the full
/// authorized path is exercised in integration).
#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "exercise one call across resolution, catalog change, and dispatch"
)]
async fn finalize_resolved_call_uses_the_retained_target_despite_a_later_catalog_change() {
    let mut filter = make_resolve_stateless_broker_filter();
    let request = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&request);
    ctx.current_filter_id = Some(17);
    ctx.extensions.insert(authenticated_identity("alice").await);
    let mut prepared_body = Some(Bytes::from(stateless_body_with_params(
        "tools/call",
        1,
        r#""name":"weather_get_weather","arguments":{"city":"before-policy"}"#,
    )));

    let action = filter
        .on_request_body(&mut ctx, &mut prepared_body, true)
        .await
        .unwrap();
    assert!(matches!(action, FilterAction::Continue));
    let resolved = ctx
        .extensions
        .remove::<ResolvedToolCall>()
        .expect("resolve must publish the exact target");

    let replacement_tool = CatalogTool {
        annotations: None,
        backend_path: "/changed".to_owned(),
        cluster: "changed-mcp".to_owned(),
        description: None,
        exposed_name: "weather_get_weather".to_owned(),
        extra: serde_json::Map::new(),
        input_schema: serde_json::json!({"type": "object"}),
        original_name: "changed_backend_name".to_owned(),
        server_index: 0,
        server_name: "changed".to_owned(),
    };
    let replacement_tools: ServerTools = vec![replacement_tool].into();
    filter.static_catalog = CallerCatalog::assemble(&[replacement_tools]);

    let mut post_policy_value: serde_json::Value = serde_json::from_str(&stateless_body_with_params(
        "tools/call",
        1,
        r#""name":"weather_get_weather","arguments":{"city":"after-policy","limit":3}"#,
    ))
    .unwrap();
    let mut body = Some(Bytes::from(post_policy_value.to_string()));
    let action = finalize_resolved_call(&mut ctx, &mut post_policy_value, &mut body, &resolved);

    assert!(matches!(action, FilterAction::Release));
    assert_eq!(
        ctx.cluster.as_deref(),
        Some("weather-mcp"),
        "routes using the retained target, not the changed catalog"
    );
    assert_eq!(ctx.rewritten_path.as_deref(), Some("/mcp"));
    let forwarded: serde_json::Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
    assert_eq!(forwarded["params"]["name"], "get_weather");
    assert_eq!(
        forwarded["params"]["arguments"],
        serde_json::json!({"city": "after-policy", "limit": 3}),
        "forwarding preserves arguments a policy stage changed after resolution"
    );
}

#[tokio::test]
async fn dispatch_fails_closed_without_resolution() {
    let filter = make_dispatch_broker_filter();
    let request = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&request);
    ctx.current_filter_id = Some(23);
    let mut body = Some(Bytes::from(stateless_body_with_params(
        "tools/call",
        1,
        r#""name":"weather_get_weather","arguments":{}"#,
    )));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(
        matches!(action, FilterAction::Reject(rejection) if rejection.status == 500),
        "dispatch without a published resolution must fail closed"
    );
    assert!(ctx.cluster.is_none(), "no backend target may be selected");
}

#[tokio::test]
async fn dispatch_fails_closed_without_authorization() {
    let resolve_filter = make_resolve_stateless_broker_filter();
    let dispatch_filter = make_dispatch_broker_filter();
    let request = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&request);
    ctx.current_filter_id = Some(17);
    ctx.extensions.insert(authenticated_identity("alice").await);
    let mut body = Some(Bytes::from(stateless_body_with_params(
        "tools/call",
        1,
        r#""name":"weather_get_weather","arguments":{}"#,
    )));
    let action = resolve_filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    // No authZ stage ran on this chain, so no `AuthorizedMcpTool` extension
    // exists: a skipped authZ stage must fail closed, never dispatch anyway.
    ctx.current_filter_id = Some(23);
    let action = dispatch_filter
        .on_request_body(&mut ctx, &mut body, true)
        .await
        .unwrap();

    assert!(
        matches!(action, FilterAction::Reject(rejection) if rejection.status == 500),
        "a skipped authorization stage must fail closed"
    );
    assert!(ctx.cluster.is_none(), "a never-authorized target must never dispatch");
}

#[tokio::test]
async fn dispatch_fails_closed_on_changed_request_id() {
    let resolve_filter = make_resolve_stateless_broker_filter();
    let dispatch_filter = make_dispatch_broker_filter();
    let request = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&request);
    ctx.current_filter_id = Some(17);
    ctx.extensions.insert(authenticated_identity("alice").await);
    let mut body = Some(Bytes::from(stateless_body_with_params(
        "tools/call",
        1,
        r#""name":"weather_get_weather","arguments":{}"#,
    )));
    let action = resolve_filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let mut body = Some(Bytes::from(stateless_body_with_params(
        "tools/call",
        2,
        r#""name":"weather_get_weather","arguments":{}"#,
    )));
    ctx.current_filter_id = Some(23);
    let action = dispatch_filter
        .on_request_body(&mut ctx, &mut body, true)
        .await
        .unwrap();

    assert!(
        matches!(action, FilterAction::Reject(rejection) if rejection.status == 500),
        "dispatch must stay bound to the original JSON-RPC request id"
    );
    assert!(ctx.cluster.is_none(), "a changed route key must never dispatch");
}

#[tokio::test]
async fn stateless_tools_call_known_tool_releases_with_cluster() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_body_with_params("tools/call", 1, r#""name":"weather_get_weather","arguments":{}"#);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(
        matches!(action, FilterAction::Release),
        "known stateless tool should return Release for forwarding"
    );
    assert_eq!(
        ctx.cluster.as_deref(),
        Some("weather-mcp"),
        "should select weather-mcp cluster"
    );
}

#[tokio::test]
async fn stateless_tools_call_sets_rewritten_path() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_body_with_params("tools/call", 1, r#""name":"weather_get_weather","arguments":{}"#);
    let mut body = Some(Bytes::from(body_str));

    let _action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert_eq!(
        ctx.rewritten_path.as_deref(),
        Some("/mcp"),
        "should rewrite path to backend MCP path"
    );
}

#[tokio::test]
async fn stateless_tools_call_strips_prefix_in_body() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_body_with_params("tools/call", 1, r#""name":"weather_get_weather","arguments":{}"#);
    let mut body = Some(Bytes::from(body_str));

    let _action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    let mutated: serde_json::Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
    assert_eq!(
        mutated["params"]["name"], "get_weather",
        "body params.name should be stripped to original tool name"
    );
}

#[tokio::test]
async fn stateless_tools_call_rewrites_forwarded_mcp_name() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_body_with_params("tools/call", 1, r#""name":"weather_get_weather","arguments":{}"#);
    let mut body = Some(Bytes::from(body_str));

    let _action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    let mcp_name_header = ctx
        .request_headers_to_set
        .iter()
        .find(|(k, _)| k.as_str() == "mcp-name")
        .map(|(_, v)| v.to_str().unwrap().to_owned());
    assert_eq!(
        mcp_name_header.as_deref(),
        Some("get_weather"),
        "forwarded Mcp-Name should match stripped backend tool name"
    );
}

#[tokio::test]
async fn stateless_tools_call_preserves_arguments() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_body_with_params(
        "tools/call",
        1,
        r#""name":"weather_get_weather","arguments":{"city":"NYC"}"#,
    );
    let mut body = Some(Bytes::from(body_str));

    let _action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    let mutated: serde_json::Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
    assert_eq!(
        mutated["params"]["arguments"]["city"], "NYC",
        "arguments should be preserved after body mutation"
    );
    assert_eq!(mutated["id"], 1, "JSON-RPC id should be preserved after body mutation");
    assert_eq!(
        mutated["method"], "tools/call",
        "method should be preserved after body mutation"
    );
}

#[test]
fn encode_mcp_name_ascii_returns_plain_value() {
    let hv = encode_mcp_name("get_weather");
    assert_eq!(hv.to_str().unwrap(), "get_weather", "ASCII name should pass through");
}

#[test]
fn encode_mcp_name_non_ascii_uses_base64_sentinel() {
    let hv = encode_mcp_name("wëäthér_tøøl");
    let sentinel = std::str::from_utf8(hv.as_bytes()).expect("sentinel should be valid UTF-8");
    assert!(
        sentinel.starts_with("=?base64?"),
        "non-ASCII name should use base64 sentinel prefix: {sentinel}"
    );
    assert!(
        sentinel.ends_with("?="),
        "non-ASCII name should use base64 sentinel suffix: {sentinel}"
    );

    let inner = sentinel
        .strip_prefix("=?base64?")
        .and_then(|s| s.strip_suffix("?="))
        .unwrap();
    let decoded = base64::engine::general_purpose::STANDARD.decode(inner).unwrap();
    let decoded_str = String::from_utf8(decoded).unwrap();
    assert_eq!(
        decoded_str, "wëäthér_tøøl",
        "decoded sentinel should match original name"
    );
}

#[tokio::test]
async fn stateless_tools_call_routes_second_server() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/call", Some("cal_create_event"));
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_body_with_params("tools/call", 1, r#""name":"cal_create_event","arguments":{}"#);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(
        matches!(action, FilterAction::Release),
        "cal_create_event should return Release"
    );
    assert_eq!(
        ctx.cluster.as_deref(),
        Some("calendar-mcp"),
        "should select calendar-mcp cluster"
    );

    let mutated: serde_json::Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
    assert_eq!(
        mutated["params"]["name"], "create_event",
        "body params.name should be stripped to original tool name"
    );
}

#[tokio::test]
async fn stateless_tools_call_unknown_tool_rejects_invalid_params() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/call", Some("nonexistent_tool"));
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_body_with_params("tools/call", 1, r#""name":"nonexistent_tool","arguments":{}"#);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "unknown tool should return HTTP 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], -32602, "should return -32602 InvalidParams");
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_tools_call_missing_params_rejects() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call"}"#;
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "missing params should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], -32602, "should return -32602");
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_tools_call_null_params_rejects() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":null}"#;
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "null params should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], -32602, "should return -32602");
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_tools_call_array_params_rejects() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":[1,2]}"#;
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "array params should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], -32602, "should return -32602");
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_tools_call_missing_name_rejects() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_body_with_params("tools/call", 1, r#""arguments":{}"#);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "missing name should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], -32602, "should return -32602");
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_tools_call_non_string_name_rejects() {
    let filter = make_stateless_broker_filter();
    let req = make_stateless_mcp_request("tools/call", Some("weather_get_weather"));
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_body_with_params("tools/call", 1, r#""name":42,"arguments":{}"#);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "non-string name should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(parsed["error"]["code"], -32602, "should return -32602");
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_header_body_mismatch_still_returns_32020() {
    let filter = make_stateless_broker_filter();
    let mut req = make_stateless_mcp_request("tools/call", Some("wrong_name"));
    req.headers.insert("mcp-method", "tools/call".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_body_with_params("tools/call", 1, r#""name":"weather_get_weather","arguments":{}"#);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "header/body mismatch should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(
                parsed["error"]["code"], ERR_HEADER_MISMATCH,
                "header/body mismatch must return -32020, not -32602"
            );
        },
        _ => panic!("expected Reject with 400"),
    }
}

#[tokio::test]
async fn stateless_tools_call_malformed_params_win_before_header_mismatch() {
    let filter = make_stateless_broker_filter();
    let mut req = make_stateless_mcp_request("tools/call", Some("wrong_name"));
    req.headers.insert("mcp-method", "tools/call".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let body_str = stateless_body_with_params("tools/call", 1, r#""arguments":{}"#);
    let mut body = Some(Bytes::from(body_str));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    match &action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, 400, "malformed params should return 400");
            let body_str = std::str::from_utf8(rejection.body.as_ref().unwrap()).unwrap();
            let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
            assert_eq!(
                parsed["error"]["code"], ERR_INVALID_PARAMS,
                "malformed params must win before tools/call header mismatch"
            );
        },
        _ => panic!("expected Reject with 400"),
    }
}

// -----------------------------------------------------------------------------
// Test Utilities
// -----------------------------------------------------------------------------

fn assert_session_id_format(rejection: &Rejection) {
    let session_id = rejection
        .headers
        .iter()
        .find(|(k, _)| k == "mcp-session-id")
        .map(|(_, v)| v.as_str())
        .expect("mcp-session-id header should be present");
    assert!(
        session_id.starts_with("mcp-"),
        "session ID should have mcp- prefix: {session_id}"
    );
    assert_eq!(
        session_id.len(),
        36,
        "session ID should be mcp- + 32 hex chars: {session_id}"
    );
}

const BROKER_SERVERS_YAML: &str = r#"
servers:
  - name: weather
    cluster: weather-mcp
    path: /mcp
    tool_prefix: "weather_"
    tools:
      - name: get_weather
        description: Get current weather
        inputSchema: {"type": "object", "properties": {"city": {"type": "string"}}}
  - name: calendar
    cluster: calendar-mcp
    path: /mcp
    tool_prefix: "cal_"
    tools:
      - name: create_event
        description: Create a calendar event
"#;

fn make_broker_filter() -> McpBrokerFilter {
    build_broker_filter_from_yaml(BROKER_SERVERS_YAML)
}

fn make_broker_filter_with_versions(version: &str) -> McpBrokerFilter {
    let yaml = format!("default_version: \"{version}\"\nsupported_versions: [\"{version}\"]\n{BROKER_SERVERS_YAML}");
    build_broker_filter_from_yaml(&yaml)
}

fn make_stateless_broker_filter() -> McpBrokerFilter {
    let yaml = format!("protocol_profile: stateless\n{BROKER_SERVERS_YAML}");
    build_broker_filter_from_yaml(&yaml)
}

fn make_resolve_stateless_broker_filter() -> McpBrokerFilter {
    let yaml = format!("protocol_profile: stateless\nphase: resolve\n{BROKER_SERVERS_YAML}");
    build_broker_filter_from_yaml(&yaml)
}

/// `phase: dispatch` configures no `servers:`, `backend_sessions:`, or
/// `discovery:` of its own; it consumes the target a `phase: resolve`
/// instance published elsewhere in the chain.
fn make_dispatch_broker_filter() -> McpBrokerFilter {
    build_broker_filter_from_yaml("phase: dispatch")
}

/// A real, Core-constructed `AuthenticatedIdentity` mapped from `subject_id`.
///
/// `AuthenticatedIdentity` has no publicly constructible form outside
/// `praxis-filter`, so this runs a throwaway `basic_auth` authentication
/// (mapping the subject's username to its verified identity) and keeps only
/// the resulting value, decoupled from any header on the real test request.
async fn authenticated_identity(subject_id: &str) -> AuthenticatedIdentity {
    let yaml = serde_yaml::from_str(&format!(
        "filter: basic_auth\ncredentials:\n  - username: {subject_id}\n    password: test-password\n"
    ))
    .unwrap();
    let auth = praxis_filter::BasicAuthFilter::from_config(&yaml).unwrap();
    let mut req = crate::test_utils::make_request(http::Method::GET, "/");
    let credential = base64::engine::general_purpose::STANDARD.encode(format!("{subject_id}:test-password"));
    req.headers
        .insert("authorization", format!("Basic {credential}").parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    ctx.current_filter_id = Some(999);
    assert!(matches!(
        auth.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    ctx.extensions.remove::<AuthenticatedIdentity>().unwrap()
}

fn build_broker_filter_from_yaml(yaml: &str) -> McpBrokerFilter {
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let servers = cfg.servers.clone();
    let (validated, catalog) = build_config(cfg).unwrap();
    *McpBrokerFilter::build(&validated, catalog, &servers, None, None)
}

fn make_mcp_request() -> praxis_filter::Request {
    let mut req = crate::test_utils::make_request(http::Method::POST, "/mcp");
    req.headers.insert("content-type", "application/json".parse().unwrap());
    req
}

fn make_stateless_mcp_request(method: &str, mcp_name: Option<&str>) -> praxis_filter::Request {
    let mut req = crate::test_utils::make_request(http::Method::POST, "/mcp");
    req.headers.insert("content-type", "application/json".parse().unwrap());
    req.headers
        .insert("mcp-protocol-version", "2026-07-28".parse().unwrap());
    req.headers.insert("mcp-method", method.parse().unwrap());
    if let Some(name) = mcp_name {
        req.headers.insert("mcp-name", name.parse().unwrap());
    }
    req
}

/// Stateless request metadata fragment for `params._meta`.
const STATELESS_META: &str = concat!(
    r#""_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","#,
    r#""io.modelcontextprotocol/clientInfo":{"name":"test","version":"1.0"},"#,
    r#""io.modelcontextprotocol/clientCapabilities":{}}"#,
);

fn stateless_body(method: &str, id: u64, extra_params: Option<&str>) -> String {
    let extra = extra_params.map_or(String::new(), |p| format!(",{p}"));
    format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"{method}","params":{{{STATELESS_META}{extra}}}}}"#,)
}

fn stateless_body_with_params(method: &str, id: u64, params_inner: &str) -> String {
    format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"{method}","params":{{{STATELESS_META},{params_inner}}}}}"#,)
}

fn stateless_notification_body(method: &str) -> String {
    format!(r#"{{"jsonrpc":"2.0","method":"{method}","params":{{{STATELESS_META}}}}}"#,)
}

fn assert_tools_list_schema_defaults(body_str: &str) {
    let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
    let tools = parsed["result"]["tools"].as_array().unwrap();
    assert!(
        tools.iter().all(|tool| tool.get("inputSchema").is_some()),
        "every tool should include MCP-required inputSchema: {body_str}"
    );
    assert_eq!(
        tools[1]["inputSchema"],
        serde_json::json!({"type": "object", "additionalProperties": false}),
        "tools without configured schema should get a closed object inputSchema"
    );
}
