// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Unit tests for the `openai_mcp_connector` filter.

use std::{
    collections::HashMap,
    sync::{Arc, OnceLock},
};

use bytes::Bytes;
use praxis_filter::{ClientResponseHeadersCommitted, FilterAction};
use secrecy::SecretString;
use serde_json::json;

use super::{
    McpCallResult, McpConnectorFilter, admitted_result_limits, build_error_result, build_success_result,
    execute_mcp_calls, extract_arguments, extract_call_id, extract_mcp_tool_calls, find_by_encoded_name,
    is_mcp_tool_call, mcp_call_ids_are_unique_and_new, partition_calls_by_approval, prepare_response_round,
    reserve_mcp_execution, reserve_pending_approval_rows, responses_tool_call,
};
use crate::{
    RecordAiMetadata as _,
    callout_identity::McpCalloutIdentity,
    mcp_core::{
        admission::{
            ConnectorToolPolicy, McpAdmissionDecisions, McpAdmissionMode, McpAdmissionPolicy, McpDenyReason,
            McpToolVerdict,
        },
        classify::{ApprovalFloor, ApprovalPolicy, ApprovalSelector, parse_approval_policy, requires_approval},
        execute::{
            self, MIN_RETAINED_RESULT_BYTES, McpCallIdentity, McpCallOutcome as _, McpExecutionOptions,
            McpResultLimitExceeded, content_blocks_to_output, normalize_arguments,
        },
        fingerprint::{
            bind_credential_context, bind_forwarded_header_context, bind_owner_context, is_connector_tool_entry,
            owner_fingerprint, target_fingerprint,
        },
        naming::{McpToolIndex, encode_function_name},
    },
    openai::responses::{
        DEFAULT_TENANT_ID,
        agentic_loop::{AgenticLoopFilter, budget::SimpleBudget},
        mcp_connector::{
            approval::{
                ApprovalError, ResolvedApproval, build_approved_tool_call, build_denial_message,
                extract_approval_responses, is_approval_response, parse_approval_response, resolve_approval,
            },
            config::{McpConnectorConfig, MinimumApproval, build_config},
        },
        state::{DeferredMcpConnector, McpApprovalState, McpConnectorContextPolicy, ResponsesState},
    },
    store::{
        PendingApprovalRecord, PersistedStateBackend, ResponseRecord, ResponseStore, ResponseStoreRegistry,
        SqliteResponseStore,
    },
    test_utils::{make_filter_context, make_owned_filter_context, make_request},
};

// -----------------------------------------------------------------------------
// Responses adapters over the shared executor
// -----------------------------------------------------------------------------

/// Execute one Responses `function_call` item through the shared executor.
async fn execute_single_call(
    tool_call: &serde_json::Value,
    tool_index: &McpToolIndex<'_>,
    options: &McpExecutionOptions<'_>,
    callout: &crate::mcp_client::McpCallout,
) -> Option<McpCallResult> {
    execute::execute_single_call(&responses_tool_call(tool_call), tool_index, options, callout).await
}

/// Parse a Responses `function_call` item's arguments.
fn parse_call_arguments(
    tool_call: &serde_json::Value,
    call_id: &str,
    server_label: &str,
    tool_name: &str,
    approval_request_id: Option<&str>,
) -> Result<(serde_json::Value, String), Box<McpCallResult>> {
    execute::parse_call_arguments(
        tool_call.get("arguments"),
        call_id,
        server_label,
        tool_name,
        approval_request_id,
    )
}

/// Resolve an encoded name with Responses results.
#[expect(clippy::type_complexity, reason = "mirrors the shared resolver")]
fn resolve_tool_entry<'a>(
    tool_index: &McpToolIndex<'a>,
    encoded_name: &str,
    call_id: &str,
    approval_request_id: Option<&str>,
) -> Result<(&'a (String, String), &'a serde_json::Value), Option<Box<McpCallResult>>> {
    execute::resolve_tool_entry(tool_index, encoded_name, call_id, approval_request_id)
}

/// Build a Responses result from a completed MCP call.
#[expect(clippy::too_many_arguments, reason = "mirrors the result identity fields")]
fn process_call_result(
    result: Result<rmcp::model::CallToolResult, crate::mcp_client::McpClientError>,
    call_id: &str,
    server_label: &str,
    tool_name: &str,
    arguments: &str,
    approval_request_id: Option<&str>,
    max_result_bytes: usize,
) -> McpCallResult {
    execute::process_call_result(
        result,
        &McpCallIdentity {
            call_id,
            server_label,
            tool_name,
            arguments,
            approval_request_id,
        },
        max_result_bytes,
    )
}

/// Fit a Responses result to its retained reservation.
fn fit_result_or_limit_error(
    tool_call: &serde_json::Value,
    result: McpCallResult,
    retained_limit: usize,
) -> Result<McpCallResult, McpResultLimitExceeded> {
    execute::fit_result_or_limit_error(&responses_tool_call(tool_call), result, retained_limit)
}

/// Payload ceiling for one Responses retained-result reservation.
fn result_payload_limit(retained_result_limit: usize) -> usize {
    execute::result_payload_limit::<McpCallResult>(retained_result_limit)
}

/// Borrow owned test tool calls the way the filter passes them:
/// the dispatch and approval paths take calls by reference.
fn call_refs(calls: &[serde_json::Value]) -> Vec<&serde_json::Value> {
    calls.iter().collect()
}

const TEST_MAX_RESULT_BYTES: usize = 1_048_576;
const TEST_MAX_TOTAL_RESULT_BYTES: usize = 8_388_608;

#[test]
fn only_nonempty_string_connector_ids_enable_ambient_headers() {
    assert!(is_connector_tool_entry(&json!({"connector_id": "configured"})));
    for direct_or_invalid in [
        json!({}),
        json!({"connector_id": null}),
        json!({"connector_id": ""}),
        json!({"connector_id": true}),
    ] {
        assert!(!is_connector_tool_entry(&direct_or_invalid));
    }
}

#[test]
fn rejected_calls_do_not_dilute_admitted_result_allowance() {
    let (per_result, execution_batch) = admitted_result_limits(1, 31, 1_048_576, 8_388_608).unwrap();

    assert_eq!(per_result, 1_048_576);
    assert_eq!(execution_batch, 8_388_608 - 31 * 1_024);
}

#[test]
fn budgeted_mcp_batch_reserves_independent_call_slots_atomically() {
    let mut state = ResponsesState {
        simple_budget: SimpleBudget::new(8_388_608, 1_000),
        ..ResponsesState::default()
    };
    let before = state.simple_budget.unwrap().remaining_bytes().unwrap();
    let execution = reserve_mcp_execution(&mut state, 2, TEST_MAX_RESULT_BYTES, TEST_MAX_TOTAL_RESULT_BYTES)
        .expect("two small MCP calls should fit");
    assert_eq!(execution.call_count, 2);
    assert!(execution.wire_limit >= 512);
    assert_eq!(
        state.simple_budget.unwrap().remaining_bytes(),
        Some(before - execution.reserved),
    );

    let mut tight = ResponsesState {
        simple_budget: SimpleBudget::new(65_536, 1_000),
        ..ResponsesState::default()
    };
    let remaining = tight.simple_budget.unwrap().remaining_bytes();
    assert!(reserve_mcp_execution(&mut tight, 8, TEST_MAX_RESULT_BYTES, TEST_MAX_TOTAL_RESULT_BYTES).is_none());
    assert_eq!(tight.simple_budget.unwrap().remaining_bytes(), remaining);
}

#[test]
fn budgeted_mcp_call_with_small_result_cap_still_admits_initialize() {
    let mut state = ResponsesState {
        simple_budget: SimpleBudget::new(2_097_152, 1_000),
        ..ResponsesState::default()
    };
    let execution = reserve_mcp_execution(&mut state, 1, 8_192, 8_192)
        .expect("control response capacity must not depend on the tool result cap");
    let initialize = br#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-03-26","capabilities":{},"serverInfo":{"name":"x","version":"1"}}}"#;
    let parse_charge = crate::mcp_client::mcp_result_charge(initialize).unwrap();
    assert!(parse_charge <= execution.parse_charge_limit);
    assert_eq!(execution.result_limit, 8_192);

    let mut too_tight = ResponsesState {
        simple_budget: SimpleBudget::new(307_680, 0),
        ..ResponsesState::default()
    };
    let before = too_tight.simple_budget.unwrap().remaining_bytes();
    assert!(reserve_mcp_execution(&mut too_tight, 1, 8_192, 8_192).is_none());
    assert_eq!(too_tight.simple_budget.unwrap().remaining_bytes(), before);
}

#[test]
fn reserve_pending_approval_rows_fails_closed_on_unknowable_size() {
    // The `ResponseStore` trait default returns `usize::MAX` for a backend that
    // cannot size stored approvals. Admission must reject that sentinel rather
    // than load an unbounded payload, so an unknown backend fails closed before
    // the rows are fetched.
    let mut unknowable = ResponsesState {
        simple_budget: SimpleBudget::new(8_388_608, 1_000),
        ..ResponsesState::default()
    };
    let before = unknowable.simple_budget.unwrap().remaining_bytes();
    assert!(
        !reserve_pending_approval_rows(&mut unknowable, 1, usize::MAX),
        "a usize::MAX payload size must be rejected, not charged"
    );
    assert_eq!(
        unknowable.simple_budget.unwrap().remaining_bytes(),
        before,
        "a rejected reservation must not spend any headroom"
    );

    // A small, knowable payload fits within a generous budget; the charge is
    // 8x the payload bytes plus an 8 KiB per-row fixed cost.
    let mut ample = ResponsesState {
        simple_budget: SimpleBudget::new(8_388_608, 1_000),
        ..ResponsesState::default()
    };
    let ample_before = ample.simple_budget.unwrap().remaining_bytes().unwrap();
    assert!(reserve_pending_approval_rows(&mut ample, 2, 256));
    assert_eq!(
        ample.simple_budget.unwrap().remaining_bytes(),
        Some(ample_before - (256 * 8 + 2 * 8_192)),
        "the charge is 8x payload plus 8 KiB per reserved row"
    );

    // The same small payload cannot fit a tight budget: an ordinary
    // over-budget rejection also leaves the headroom untouched.
    let mut tight = ResponsesState {
        simple_budget: SimpleBudget::new(4_096, 0),
        ..ResponsesState::default()
    };
    let tight_before = tight.simple_budget.unwrap().remaining_bytes();
    assert!(!reserve_pending_approval_rows(&mut tight, 1, 256));
    assert_eq!(tight.simple_budget.unwrap().remaining_bytes(), tight_before);

    // Without a configured budget the reservation is a no-op pass.
    let mut unbudgeted = ResponsesState::default();
    assert!(reserve_pending_approval_rows(&mut unbudgeted, 4, usize::MAX));
}

#[test]
fn mcp_call_ids_must_be_present_nonempty_unique_and_bounded() {
    let distinct = vec![json!({"call_id": "call_1"}), json!({"call_id": "call_2"})];
    assert!(mcp_call_ids_are_unique_and_new(&call_refs(&distinct), &[]));

    let duplicate = vec![json!({"call_id": "call_1"}), json!({"call_id": "call_1"})];
    assert!(!mcp_call_ids_are_unique_and_new(&call_refs(&duplicate), &[]));

    let missing = vec![json!({"id": "item_only"})];
    assert!(!mcp_call_ids_are_unique_and_new(&call_refs(&missing), &[]));

    let empty = vec![json!({"call_id": ""})];
    assert!(!mcp_call_ids_are_unique_and_new(&call_refs(&empty), &[]));

    let oversized = vec![json!({"call_id": "x".repeat(super::MAX_MCP_CALL_ID_BYTES + 1)})];
    assert!(
        !mcp_call_ids_are_unique_and_new(&call_refs(&oversized), &[]),
        "a call_id above the documented bound must be rejected before persistence"
    );

    let at_raw_bound = vec![json!({
        "call_id": "x".repeat(super::MAX_MCP_CALL_ID_BYTES),
        "name": "tool",
    })];
    assert!(mcp_call_ids_are_unique_and_new(&call_refs(&at_raw_bound), &[]));

    let escaping_expands = vec![json!({
        "call_id": "\0".repeat(super::MAX_MCP_CALL_ID_BYTES),
        "name": "\0".repeat(64),
    })];
    assert!(
        !mcp_call_ids_are_unique_and_new(&call_refs(&escaping_expands), &[]),
        "a call_id whose serialized fallback exceeds the reservation must be rejected before persistence"
    );

    let reused = vec![json!({"call_id": "call_1"})];
    assert!(!mcp_call_ids_are_unique_and_new(
        &call_refs(&reused),
        &[json!({"type": "mcp_call", "id": "call_1", "output": "prior result"})]
    ));
}

fn execution_options(parallel: bool, timeout: std::time::Duration) -> McpExecutionOptions<'static> {
    // These tests dial unreachable/loopback targets so no call ever succeeds and
    // nothing is ever pooled; a shared empty pool is inert here.
    static POOL: OnceLock<crate::mcp_client::McpSessionPool> = OnceLock::new();
    static NAMESPACE: OnceLock<crate::mcp_client::McpPoolNamespace> = OnceLock::new();
    static ADMISSION: OnceLock<McpAdmissionDecisions> = OnceLock::new();
    McpExecutionOptions {
        parallel,
        max_parallel_calls: 8,
        max_result_bytes: TEST_MAX_RESULT_BYTES,
        max_total_result_bytes: TEST_MAX_TOTAL_RESULT_BYTES,
        timeout,
        forwarded_header_names: &[],
        forwarded_headers: None,
        connector_identity: None,
        session_pool: POOL.get_or_init(crate::mcp_client::McpSessionPool::new),
        pool_namespace: *NAMESPACE.get_or_init(crate::mcp_client::McpPoolNamespace::new),
        admission: ADMISSION.get_or_init(McpAdmissionDecisions::default),
        transport_budget: None,
    }
}

// =========================================================================
// Approval Policy Parsing
// =========================================================================

#[test]
fn parse_approval_always() {
    let def = json!({"require_approval": "always"});
    assert_eq!(parse_approval_policy(&def), ApprovalPolicy::Always);
}

#[test]
fn parse_approval_never() {
    let def = json!({"require_approval": "never"});
    assert_eq!(parse_approval_policy(&def), ApprovalPolicy::Never);
}

#[test]
fn parse_approval_absent_defaults_to_always() {
    let def = json!({});
    assert_eq!(parse_approval_policy(&def), ApprovalPolicy::Always);
}

/// An `ApprovalSelector` selecting only by the given tool names.
fn names_filter(list: &[&str]) -> ApprovalSelector {
    ApprovalSelector {
        names: Some(list.iter().map(|s| (*s).to_owned()).collect()),
        read_only: None,
    }
}

#[test]
fn parse_approval_filter() {
    let def = json!({
        "require_approval": {
            "always": {"tool_names": ["dangerous_tool"]},
            "never": {"tool_names": ["safe_tool"]}
        }
    });
    assert_eq!(
        parse_approval_policy(&def),
        ApprovalPolicy::Filter {
            always: names_filter(&["dangerous_tool"]),
            never: names_filter(&["safe_tool"]),
        }
    );
}

#[test]
fn parse_approval_filter_flat_array_is_not_schema_fails_closed() {
    // The bare-array member form is outside the MCPToolFilter schema, so the
    // whole policy now fails closed to Always instead of being leniently parsed.
    let def = json!({
        "require_approval": {
            "always": ["dangerous_tool"],
            "never": ["safe_tool"]
        }
    });
    assert_eq!(parse_approval_policy(&def), ApprovalPolicy::Always);
}

#[test]
fn parse_approval_unrecognized_string_defaults_to_always() {
    let def = json!({"require_approval": "maybe"});
    assert_eq!(parse_approval_policy(&def), ApprovalPolicy::Always);
}

// =========================================================================
// Approval Evaluation
// =========================================================================

#[test]
fn requires_approval_always() {
    assert!(requires_approval(&ApprovalPolicy::Always, "any_tool", false));
}

#[test]
fn requires_approval_never() {
    assert!(!requires_approval(&ApprovalPolicy::Never, "any_tool", false));
}

#[test]
fn requires_approval_filter_always_list() {
    let policy = ApprovalPolicy::Filter {
        always: names_filter(&["dangerous"]),
        never: ApprovalSelector::default(),
    };
    assert!(requires_approval(&policy, "dangerous", false));
}

#[test]
fn requires_approval_filter_never_list() {
    let policy = ApprovalPolicy::Filter {
        always: ApprovalSelector::default(),
        never: names_filter(&["safe"]),
    };
    assert!(!requires_approval(&policy, "safe", false));
}

#[test]
fn requires_approval_filter_always_takes_precedence() {
    let policy = ApprovalPolicy::Filter {
        always: names_filter(&["tool_x"]),
        never: names_filter(&["tool_x"]),
    };
    assert!(
        requires_approval(&policy, "tool_x", false),
        "always should take precedence over never"
    );
}

#[test]
fn requires_approval_filter_unlisted_defaults_to_true() {
    let policy = ApprovalPolicy::Filter {
        always: ApprovalSelector::default(),
        never: names_filter(&["other"]),
    };
    assert!(
        requires_approval(&policy, "unknown_tool", false),
        "unlisted tools should default to requiring approval"
    );
}

// =========================================================================
// Filter-member parsing edge cases (via parse_approval_policy)
// =========================================================================

#[test]
fn parse_approval_filter_absent_sub_keys() {
    let def = json!({"require_approval": {}});
    assert_eq!(
        parse_approval_policy(&def),
        ApprovalPolicy::Filter {
            always: ApprovalSelector::default(),
            never: ApprovalSelector::default(),
        }
    );
}

#[test]
fn parse_approval_filter_invalid_member_type_fails_closed() {
    let def = json!({"require_approval": {"always": 42, "never": true}});
    assert_eq!(
        parse_approval_policy(&def),
        ApprovalPolicy::Always,
        "non-object filter members are outside the schema and must fail closed"
    );
}

// =========================================================================
// HttpFilter trait method coverage
// =========================================================================

#[test]
fn filter_response_body_access() {
    let config = serde_yaml::from_str::<serde_yaml::Value>("{}").unwrap();
    let filter = McpConnectorFilter::from_config(&config).unwrap();
    assert_eq!(
        filter.response_body_access(),
        praxis_filter::BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
    );
}

#[test]
fn filter_request_body_access() {
    let config = serde_yaml::from_str::<serde_yaml::Value>("{}").unwrap();
    let filter = McpConnectorFilter::from_config(&config).unwrap();
    assert_eq!(
        filter.request_body_access(),
        praxis_filter::BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    );
}

#[test]
fn filter_response_body_mode() {
    let config = serde_yaml::from_str::<serde_yaml::Value>("{}").unwrap();
    let filter = McpConnectorFilter::from_config(&config).unwrap();
    assert!(
        matches!(filter.response_body_mode(), praxis_filter::BodyMode::Stream),
        "agentic responses must remain stream-compatible"
    );
}

#[test]
fn filter_request_body_mode() {
    let config = serde_yaml::from_str::<serde_yaml::Value>("{}").unwrap();
    let filter = McpConnectorFilter::from_config(&config).unwrap();
    assert!(
        matches!(
            filter.request_body_mode(),
            praxis_filter::BodyMode::StreamBuffer {
                max_bytes: Some(crate::json_body::MAX_JSON_BODY_BYTES)
            }
        ),
        "should buffer up to the absolute ceiling; body_limits governs the raw cap"
    );
}

// =========================================================================
// MCP Tool Call Identification
// =========================================================================

fn sample_tool_map() -> HashMap<(String, String), serde_json::Value> {
    let mut map = HashMap::new();
    map.insert(
        ("weather".to_owned(), "get_weather".to_owned()),
        json!({
            "server_label": "weather",
            "server_url": "http://weather.example.com/mcp",
            "headers": null,
            "authorization": null,
            "tool_definition": {"name": "get_weather"},
            "require_approval": null,
        }),
    );
    map.insert(
        ("docs".to_owned(), "search_docs".to_owned()),
        json!({
            "server_label": "docs",
            "server_url": "http://docs.example.com/mcp",
            "headers": null,
            "authorization": null,
            "tool_definition": {"name": "search_docs"},
            "require_approval": null,
        }),
    );
    map
}

fn lossy_collision_tool_map() -> HashMap<(String, String), serde_json::Value> {
    let mut map = HashMap::new();
    map.insert(
        ("my.server".to_owned(), "get".to_owned()),
        json!({
            "server_label": "my.server",
            "server_url": "http://a.example.com/mcp",
            "headers": null, "authorization": null,
            "tool_definition": {"name": "get"},
            "require_approval": "never",
        }),
    );
    map.insert(
        ("my_server".to_owned(), "get".to_owned()),
        json!({
            "server_label": "my_server",
            "server_url": "http://b.example.com/mcp",
            "headers": null, "authorization": null,
            "tool_definition": {"name": "get"},
            "require_approval": "never",
        }),
    );
    map
}

#[test]
fn is_mcp_tool_call_matches_known_tool() {
    let tool_map = sample_tool_map();
    let tc = json!({"name": "weather__get_weather", "call_id": "call_1"});
    assert!(is_mcp_tool_call(&tc, &McpToolIndex::new(&tool_map)));
}

#[test]
fn is_mcp_tool_call_rejects_raw_tool_name() {
    let tool_map = sample_tool_map();
    let tc = json!({"name": "get_weather", "call_id": "call_1"});
    assert!(
        !is_mcp_tool_call(&tc, &McpToolIndex::new(&tool_map)),
        "raw tool name should not match; inference returns encoded names"
    );
}

#[test]
fn is_mcp_tool_call_rejects_unknown_tool() {
    let tool_map = sample_tool_map();
    let tc = json!({"name": "my_function", "call_id": "call_2"});
    assert!(!is_mcp_tool_call(&tc, &McpToolIndex::new(&tool_map)));
}

#[test]
fn is_mcp_tool_call_rejects_missing_name() {
    let tool_map = sample_tool_map();
    let tc = json!({"call_id": "call_3"});
    assert!(!is_mcp_tool_call(&tc, &McpToolIndex::new(&tool_map)));
}

#[test]
fn extract_mcp_tool_calls_filters_correctly() {
    let tool_map = sample_tool_map();
    let tool_calls = vec![
        json!({"name": "weather__get_weather", "call_id": "call_1"}),
        json!({"name": "my_function", "call_id": "call_2"}),
        json!({"name": "docs__search_docs", "call_id": "call_3"}),
    ];
    let mcp_calls = extract_mcp_tool_calls(
        &tool_calls,
        &McpToolIndex::new(&tool_map),
        &McpAdmissionDecisions::default(),
    );
    assert_eq!(mcp_calls.len(), 2, "should extract only MCP tool calls");
    assert_eq!(mcp_calls[0]["name"], "weather__get_weather");
    assert_eq!(mcp_calls[1]["name"], "docs__search_docs");
}

// =========================================================================
// find_by_encoded_name
// =========================================================================

#[test]
fn find_by_encoded_name_matches_via_encoding() {
    let map = sample_tool_map();
    let result = find_by_encoded_name(&McpToolIndex::new(&map), "weather__get_weather");
    assert!(result.is_some(), "should find entry by encoded name");
    let (key, entry) = result.unwrap();
    assert_eq!(key.0, "weather", "key should have original label");
    assert_eq!(key.1, "get_weather", "key should have original tool name");
    assert_eq!(entry["server_label"], "weather");
}

#[test]
fn find_by_encoded_name_rejects_raw_name() {
    let map = sample_tool_map();
    assert!(
        find_by_encoded_name(&McpToolIndex::new(&map), "get_weather").is_none(),
        "raw tool name should not match; lookup is by encoded name"
    );
}

#[test]
fn extract_mcp_tool_calls_empty_when_no_match() {
    let tool_map = sample_tool_map();
    let tool_calls = vec![json!({"name": "my_function", "call_id": "call_1"})];
    let mcp_calls = extract_mcp_tool_calls(
        &tool_calls,
        &McpToolIndex::new(&tool_map),
        &McpAdmissionDecisions::default(),
    );
    assert!(mcp_calls.is_empty());
}

// =========================================================================
// Approval Pre-check
// =========================================================================

#[test]
fn find_approval_required_returns_none_when_all_never() {
    let mut tool_map = sample_tool_map();
    for entry in tool_map.values_mut() {
        entry["require_approval"] = json!("never");
    }
    let calls = vec![
        json!({"name": "weather__get_weather", "call_id": "call_1"}),
        json!({"name": "docs__search_docs", "call_id": "call_2"}),
    ];
    let (pending, ungated) = partition_calls_by_approval(call_refs(&calls), &tool_map, ApprovalFloor::None);
    assert!(pending.is_empty());
    assert_eq!(ungated.len(), 2);
}

#[test]
fn find_approval_required_returns_first_when_absent() {
    let tool_map = sample_tool_map();
    let calls = vec![
        json!({"name": "weather__get_weather", "call_id": "call_1"}),
        json!({"name": "docs__search_docs", "call_id": "call_2"}),
    ];
    let (pending, ungated) = partition_calls_by_approval(call_refs(&calls), &tool_map, ApprovalFloor::None);
    assert_eq!(pending.len(), 2);
    assert!(ungated.is_empty());
    assert_eq!(pending[0].tool_name, "get_weather");
}

#[test]
fn find_approval_required_returns_first_requiring() {
    let mut tool_map = sample_tool_map();
    tool_map
        .get_mut(&("weather".to_owned(), "get_weather".to_owned()))
        .unwrap()["require_approval"] = json!("never");
    tool_map
        .get_mut(&("docs".to_owned(), "search_docs".to_owned()))
        .unwrap()["require_approval"] = json!("always");

    let calls = vec![
        json!({"name": "weather__get_weather", "call_id": "call_1"}),
        json!({"name": "docs__search_docs", "call_id": "call_2", "arguments": {"query": "rust"}}),
    ];
    let (pending, ungated) = partition_calls_by_approval(call_refs(&calls), &tool_map, ApprovalFloor::None);
    assert_eq!(pending.len(), 1);
    assert_eq!(ungated.len(), 1);
    assert_eq!(pending[0].tool_name, "search_docs");
    assert_eq!(pending[0].call_id, "call_2");
    assert_eq!(pending[0].server_label, "docs");
}

#[test]
fn find_approval_required_defaults_to_approval_when_absent() {
    let tool_map = sample_tool_map();
    let calls = vec![json!({"name": "weather__get_weather", "call_id": "call_1"})];
    assert!(
        !partition_calls_by_approval(call_refs(&calls), &tool_map, ApprovalFloor::None)
            .0
            .is_empty(),
        "absent require_approval should default to requiring approval"
    );
}

#[test]
fn find_approval_required_ambiguous_tool_requires_approval() {
    let tool_map = lossy_collision_tool_map();
    let calls = vec![json!({"name": "my_server__get", "call_id": "call_1"})];
    let (pending, ungated) = partition_calls_by_approval(call_refs(&calls), &tool_map, ApprovalFloor::None);
    assert!(
        !pending.is_empty(),
        "ambiguous encoded name should require approval even when all servers say never"
    );
    assert!(ungated.is_empty());
    assert_eq!(pending[0].tool_name, "my_server__get");
    assert_eq!(pending[0].server_label, "unknown");
}

#[test]
fn find_approval_required_read_only_selector_gates_writable_tool() {
    // Issue #1398: the approval policy selects by annotation. Under
    // `always.read_only=false` / `never.read_only=true`, the writable tool must
    // route to approval while the read-only tool executes automatically — the
    // `read_only` selector was previously ignored, so both decisions depended
    // only on names.
    let policy = json!({"always": {"read_only": false}, "never": {"read_only": true}});
    let mut tool_map = HashMap::new();
    tool_map.insert(
        ("srv".to_owned(), "delete".to_owned()),
        json!({
            "server_label": "srv",
            "server_url": "http://srv.example.com/mcp",
            "headers": null,
            "authorization": null,
            "tool_definition": {"name": "delete", "annotations": {"readOnlyHint": false}},
            "require_approval": policy.clone(),
        }),
    );
    tool_map.insert(
        ("srv".to_owned(), "list".to_owned()),
        json!({
            "server_label": "srv",
            "server_url": "http://srv.example.com/mcp",
            "headers": null,
            "authorization": null,
            "tool_definition": {"name": "list", "annotations": {"readOnlyHint": true}},
            "require_approval": policy,
        }),
    );

    let calls = vec![
        json!({"name": "srv__delete", "call_id": "call_1"}),
        json!({"name": "srv__list", "call_id": "call_2"}),
    ];
    let (pending, ungated) = partition_calls_by_approval(call_refs(&calls), &tool_map, ApprovalFloor::None);
    assert_eq!(pending.len(), 1, "the writable tool must require approval");
    assert_eq!(pending[0].tool_name, "delete");
    assert_eq!(
        ungated.len(),
        1,
        "the read-only tool is exempted by never.read_only=true"
    );
    assert_eq!(ungated[0]["call_id"], "call_2");
}

// =========================================================================
// Result Construction
// =========================================================================

#[cfg(feature = "openai-conversations")]
#[test]
fn mcp_results_satisfy_conversation_append_back_contract() {
    let document: serde_json::Value =
        serde_json::from_str(&crate::openai::conversations::implementation_openapi_json().unwrap()).unwrap();
    let validator = jsonschema::options()
        .with_draft(jsonschema::Draft::Draft202012)
        .build(&json!({
            "$ref": "#/components/schemas/ConversationItem",
            "components": document["components"],
        }))
        .unwrap();
    let success = build_success_result("call_1", "weather", "lookup", "{}", "sunny", false, None);
    let tool_error = build_success_result("call_2", "weather", "lookup", "{}", "not found", true, None);
    let transport_error = build_error_result("call_3", "weather", "lookup", "{}", "connection refused", None);
    for result in [&success, &tool_error, &transport_error] {
        validator.validate(&result.output_item).unwrap();
    }
    assert!(success.output_item.get("error").is_none());
    for result in [&tool_error, &transport_error] {
        assert_eq!(result.output_item["error"]["type"], "mcp_tool_execution_error");
        assert!(result.output_item["error"]["content"].is_string());
    }
    // Prove the schema gate rejects the string-valued errors emitted before #1362.
    let mut invalid = transport_error.output_item;
    invalid["error"] = json!("connection refused");
    assert!(validator.validate(&invalid).is_err());
}

#[test]
fn build_success_result_message_format() {
    let result = build_success_result("call_1", "weather", "get_weather", "{}", "Sunny, 22°C", false, None);

    assert_eq!(result.message["type"], "function_call_output");
    assert_eq!(result.message["call_id"], "call_1");
    assert_eq!(result.message["output"], "Sunny, 22°C");
    assert!(
        result.message.get("is_error").is_none(),
        "should not have is_error field"
    );
}

#[test]
fn build_success_result_with_tool_error() {
    let result = build_success_result("call_1", "weather", "get_weather", "{}", "Not found", true, None);

    assert_eq!(result.message["type"], "function_call_output");
    assert_eq!(result.message["output"], "Error: Not found");
    assert!(result.output_item["approval_request_id"].is_null());
    assert_eq!(
        result.output_item["error"]["content"], "Not found",
        "error field should contain the error text"
    );
}

#[test]
fn build_success_result_output_item_format() {
    let result = build_success_result(
        "call_1",
        "weather",
        "get_weather",
        "{\"city\":\"Paris\"}",
        "result",
        false,
        None,
    );

    assert_eq!(result.output_item["type"], "mcp_call");
    assert_eq!(result.output_item["id"], "call_1");
    assert!(result.output_item["approval_request_id"].is_null());
    assert_eq!(result.output_item["server_label"], "weather");
    assert_eq!(result.output_item["name"], "get_weather");
    assert_eq!(result.output_item["output"], "result");
    assert!(
        result.output_item.get("error").is_none(),
        "should not have error field on success"
    );
}

#[test]
fn build_error_result_includes_error_message() {
    let result = build_error_result("call_1", "weather", "get_weather", "{}", "connection refused", None);

    assert_eq!(result.message["type"], "function_call_output");
    assert_eq!(result.message["output"], "Error: connection refused");
    assert!(
        result.message.get("is_error").is_none(),
        "should not have is_error field"
    );
    assert!(result.output_item["approval_request_id"].is_null());
    assert_eq!(result.output_item["output"], "");
    assert_eq!(result.output_item["error"]["content"], "connection refused");
}

// =========================================================================
// Arguments Parsing
// =========================================================================

#[test]
fn arguments_string_is_parsed_to_object() {
    // Verify that JSON string arguments can be parsed
    let args_str = r#"{"city": "Paris"}"#;
    let parsed: serde_json::Value = serde_json::from_str(args_str).unwrap();
    assert!(parsed.is_object());
    assert_eq!(parsed["city"], "Paris");
}

// =========================================================================
// Config
// =========================================================================

#[test]
fn config_defaults() {
    let yaml = serde_yaml::from_str::<McpConnectorConfig>("{}").unwrap();
    assert_eq!(yaml.call_timeout_ms, 30_000);
    assert_eq!(yaml.max_calls_per_round, 32);
    assert_eq!(yaml.max_parallel_calls, 8);
    assert_eq!(yaml.max_result_bytes, TEST_MAX_RESULT_BYTES);
    assert_eq!(yaml.max_total_result_bytes, TEST_MAX_TOTAL_RESULT_BYTES);
}

#[test]
fn config_rejects_legacy_max_body_bytes() {
    // Raw body size is governed by body_limits, not per-filter. This
    // read-only dispatcher never produced a body, so the knob was removed
    // entirely and is now rejected as an unknown field.
    let result = serde_yaml::from_str::<McpConnectorConfig>("max_body_bytes: 1024");
    assert!(result.is_err(), "legacy max_body_bytes should be rejected");
}

#[test]
fn config_custom_timeout() {
    let yaml = serde_yaml::from_str::<McpConnectorConfig>("call_timeout_ms: 60000").unwrap();
    assert_eq!(yaml.call_timeout_ms, 60_000);
}

#[test]
fn config_validates_forward_headers() {
    let cfg = serde_yaml::from_str::<McpConnectorConfig>("forward_headers: [X-Tenant-ID, x-user-id]").unwrap();
    let validated = build_config(cfg).unwrap();
    assert_eq!(validated.forward_headers, ["x-tenant-id", "x-user-id"]);

    for yaml in [
        "forward_headers: [host]",
        "forward_headers: [authorization]",
        "forward_headers: [x-user-id, X-User-ID]",
    ] {
        let cfg = serde_yaml::from_str::<McpConnectorConfig>(yaml).unwrap();
        assert!(build_config(cfg).is_err(), "should reject {yaml}");
    }
}

#[test]
fn config_rejects_unknown_fields() {
    let result = serde_yaml::from_str::<McpConnectorConfig>("unknown_field: true");
    assert!(result.is_err(), "should reject unknown fields");
}

#[test]
fn config_minimum_approval_defaults_to_none() {
    let cfg = serde_yaml::from_str::<McpConnectorConfig>("{}").unwrap();
    assert!(cfg.minimum_approval.is_none(), "the operator floor is unset by default");
}

#[test]
fn config_minimum_approval_always_maps_to_floor() {
    let cfg = serde_yaml::from_str::<McpConnectorConfig>("minimum_approval: always").unwrap();
    assert_eq!(cfg.minimum_approval, Some(MinimumApproval::Always));
    assert_eq!(cfg.minimum_approval.unwrap().as_floor(), ApprovalFloor::Always);
    assert!(build_config(cfg).is_ok());
}

#[test]
fn config_rejects_non_always_minimum_approval() {
    // Only `always` is meaningful: a `never` floor would be a no-op and anything
    // else is invalid, so both must fail closed rather than silently weaken policy.
    for yaml in [
        "minimum_approval: never",
        "minimum_approval: sometimes",
        "minimum_approval: true",
    ] {
        assert!(
            serde_yaml::from_str::<McpConnectorConfig>(yaml).is_err(),
            "should reject {yaml}"
        );
    }
}

#[tokio::test]
async fn exhausted_budget_routes_forwarded_header_charge_through_the_loop_owner() {
    // The round-zero capture re-charges the forwarded selection on every
    // re-entry round, so a nearly spent budget can now fail at the header
    // reservation mid-loop. The failure must reach the agentic owner as a
    // recorded dispatch failure with the round's calls cleared — a bare
    // Reject would bypass the DispatchFailure -> terminal SSE conversion on
    // a committed stream.
    let yaml: serde_yaml::Value = serde_yaml::from_str("forward_headers:\n  - x-tenant-id").unwrap();
    let filter = McpConnectorFilter::from_config(&yaml).unwrap();
    let mut req = make_request(http::Method::POST, "/v1/responses");
    req.headers.insert(
        http::header::HeaderName::from_static("x-tenant-id"),
        http::HeaderValue::from_static("integration-tenant"),
    );
    let mut ctx = make_owned_filter_context(&req);
    let mut tool_map = HashMap::new();
    tool_map.insert(
        ("weather".to_owned(), "get_weather".to_owned()),
        json!({
            "server_label": "weather",
            "connector_id": "trusted-mcp",
            "tool_definition": {"name": "get_weather"},
            "require_approval": "never",
        }),
    );
    // A budget drained to single-digit headroom: the forwarded-header
    // reservation (name + value, times four, plus a fixed per-header cost)
    // cannot fit.
    let mut state = ResponsesState {
        mcp_tool_map: tool_map,
        simple_budget: SimpleBudget::new(65_536, 0),
        ..ResponsesState::default()
    };
    let remaining = state.simple_budget.as_ref().unwrap().remaining_bytes().unwrap();
    assert!(
        state
            .simple_budget
            .as_mut()
            .unwrap()
            .reserve_additional_input(remaining - 8),
        "draining the budget must succeed"
    );
    ctx.extensions.insert(state);

    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(
        matches!(action, FilterAction::Continue),
        "budget exhaustion must route through the loop owner, not Reject: {action:?}"
    );
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    let failure = state
        .dispatch_failure
        .as_ref()
        .expect("the dispatch failure is recorded for the agentic owner");
    assert_eq!(failure.status, 502);
    assert_eq!(failure.code, "server_error");
    assert!(
        state.tool_calls.is_empty() && state.approved_tool_calls.is_empty(),
        "the owner sees a clean round with the terminal failure"
    );
}

#[tokio::test]
async fn on_request_body_publishes_configured_minimum_approval() {
    // The dispatcher publishes the operator floor onto typed request state during
    // the request phase so the agentic-loop owner reads it back when it partitions
    // approvals in the response phase. A struct field (not step metadata) means a
    // saturated metadata map can never silently drop the security floor.
    let yaml: serde_yaml::Value = serde_yaml::from_str("minimum_approval: always").unwrap();
    let filter = McpConnectorFilter::from_config(&yaml).unwrap();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    ctx.extensions.insert(ResponsesState::default());

    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(matches!(action, FilterAction::Continue));
    assert_eq!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .mcp_operator_approval_floor,
        ApprovalFloor::Always,
        "a configured floor must be visible to the owner via typed request state"
    );
}

#[tokio::test]
async fn on_request_body_publishes_no_floor_when_unset() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    ctx.extensions.insert(ResponsesState::default());

    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(matches!(action, FilterAction::Continue));
    assert_eq!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .mcp_operator_approval_floor,
        ApprovalFloor::None,
        "an unset floor leaves the client-driven policy in place"
    );
}

#[test]
fn config_rejects_zero_timeout() {
    let cfg = serde_yaml::from_str::<McpConnectorConfig>("call_timeout_ms: 0").unwrap();
    let result = build_config(cfg);
    assert!(result.is_err(), "call_timeout_ms: 0 should be rejected");
}

#[test]
fn config_rejects_zero_call_limits() {
    let per_round = serde_yaml::from_str::<McpConnectorConfig>("max_calls_per_round: 0").unwrap();
    assert!(build_config(per_round).is_err());
    let parallel = serde_yaml::from_str::<McpConnectorConfig>("max_parallel_calls: 0").unwrap();
    assert!(build_config(parallel).is_err());
}

#[test]
fn config_accepts_absolute_call_limit_ceilings() {
    let cfg = serde_yaml::from_str::<McpConnectorConfig>("max_calls_per_round: 1024\nmax_parallel_calls: 64").unwrap();
    assert!(build_config(cfg).is_ok());
}

#[test]
fn config_rejects_call_limits_above_absolute_ceilings() {
    let per_round = serde_yaml::from_str::<McpConnectorConfig>("max_calls_per_round: 1025").unwrap();
    assert!(build_config(per_round).is_err());
    let parallel = serde_yaml::from_str::<McpConnectorConfig>("max_parallel_calls: 65").unwrap();
    assert!(build_config(parallel).is_err());
}

#[test]
fn config_validates_result_byte_limits_and_absolute_ceilings() {
    let valid =
        serde_yaml::from_str::<McpConnectorConfig>("max_result_bytes: 16777216\nmax_total_result_bytes: 67108864")
            .unwrap();
    assert!(build_config(valid).is_ok());

    for yaml in [
        "max_result_bytes: 0",
        "max_result_bytes: 1023",
        "max_result_bytes: 16777217\nmax_total_result_bytes: 16777217",
        "max_result_bytes: 1024\nmax_total_result_bytes: 512",
        "max_calls_per_round: 16\nmax_result_bytes: 1024\nmax_total_result_bytes: 15360",
        "max_total_result_bytes: 67108865",
    ] {
        assert!(
            build_config(serde_yaml::from_str(yaml).unwrap()).is_err(),
            "accepted: {yaml}"
        );
    }
}

// =========================================================================
// Content Block Conversion
// =========================================================================

#[test]
fn content_blocks_to_output_extracts_text() {
    let blocks = vec![rmcp::model::ContentBlock::text("hello world")];
    let text = content_blocks_to_output(&blocks, TEST_MAX_RESULT_BYTES).unwrap();
    assert_eq!(text, "hello world");
}

#[test]
fn content_blocks_to_output_joins_multiple_text() {
    let blocks = vec![
        rmcp::model::ContentBlock::text("line 1"),
        rmcp::model::ContentBlock::text("line 2"),
    ];
    let text = content_blocks_to_output(&blocks, TEST_MAX_RESULT_BYTES).unwrap();
    assert_eq!(text, "line 1\nline 2");
}

#[test]
fn content_blocks_to_output_empty_is_empty_string() {
    let text = content_blocks_to_output(&[], TEST_MAX_RESULT_BYTES).unwrap();
    assert_eq!(text, "", "empty content is genuinely empty, not data loss");
}

#[test]
fn content_blocks_to_output_rejects_oversized_text_before_joining() {
    let blocks = vec![
        rmcp::model::ContentBlock::text("1234"),
        rmcp::model::ContentBlock::text("5"),
    ];
    let error = content_blocks_to_output(&blocks, 5).unwrap_err();
    assert!(error.contains("per-result byte limit"));
}

#[test]
fn content_blocks_to_output_preserves_non_text_losslessly() {
    let blocks = vec![
        rmcp::model::ContentBlock::text("text content"),
        rmcp::model::ContentBlock::image("base64data", "image/png"),
        rmcp::model::ContentBlock::resource(rmcp::model::ResourceContents::TextResourceContents {
            uri: "file://test".to_owned(),
            mime_type: None,
            text: "resource".to_owned(),
            meta: None,
        }),
    ];
    let output = content_blocks_to_output(&blocks, TEST_MAX_RESULT_BYTES).unwrap();

    let recovered: Vec<rmcp::model::ContentBlock> =
        serde_json::from_str(&output).expect("output must be valid JSON content array");
    assert_eq!(
        recovered, blocks,
        "#807: mixed text/non-text output must round-trip losslessly so no MCP content block is dropped"
    );
}

#[test]
fn content_blocks_to_output_rejects_oversized_non_text_before_serializing() {
    let blocks = vec![rmcp::model::ContentBlock::image("base64data", "image/png")];
    let error = content_blocks_to_output(&blocks, 16).expect_err("serialized content must exceed the cap");
    assert!(error.contains("per-result byte limit"));
}

#[test]
fn content_blocks_to_output_preserves_audio_losslessly() {
    let blocks = vec![rmcp::model::ContentBlock::audio("base64audiodata", "audio/wav")];
    let output = content_blocks_to_output(&blocks, TEST_MAX_RESULT_BYTES).unwrap();

    assert!(
        output.contains("\"type\":\"audio\""),
        "audio block serialized as JSON: {output}"
    );
    assert!(output.contains("base64audiodata"), "audio data preserved: {output}");
    assert!(output.contains("audio/wav"), "audio mime type preserved: {output}");

    let recovered: Vec<rmcp::model::ContentBlock> =
        serde_json::from_str(&output).expect("output must be valid JSON content array");
    assert_eq!(
        recovered, blocks,
        "audio content must round-trip losslessly, not be dropped"
    );
}

#[test]
fn content_blocks_to_output_preserves_resource_link_losslessly() {
    let blocks = vec![rmcp::model::ContentBlock::resource_link(
        rmcp::model::Resource::new("file:///test.txt", "test.txt")
            .with_mime_type("text/plain")
            .with_size(100),
    )];
    let output = content_blocks_to_output(&blocks, TEST_MAX_RESULT_BYTES).unwrap();

    assert!(
        output.contains("\"type\":\"resource_link\""),
        "resource_link block serialized as JSON: {output}"
    );
    assert!(output.contains("file:///test.txt"), "resource uri preserved: {output}");
    assert!(output.contains("test.txt"), "resource name preserved: {output}");

    let recovered: Vec<rmcp::model::ContentBlock> =
        serde_json::from_str(&output).expect("output must be valid JSON content array");
    assert_eq!(
        recovered, blocks,
        "resource_link content must round-trip losslessly, not be dropped"
    );
}

#[test]
fn content_blocks_to_output_preserves_mixed_content_ordered() {
    // A single result carrying text, audio, an embedded resource, and a
    // resource link must serialize as the compact JSON content array and
    // deserialize back to the exact same ordered blocks, so no variant is
    // dropped or reordered when several non-text kinds appear together.
    let blocks = vec![
        rmcp::model::ContentBlock::text("summary line"),
        rmcp::model::ContentBlock::audio("base64audiodata", "audio/wav"),
        rmcp::model::ContentBlock::resource(rmcp::model::ResourceContents::TextResourceContents {
            uri: "file:///embedded.txt".to_owned(),
            mime_type: Some("text/plain".to_owned()),
            text: "embedded resource body".to_owned(),
            meta: None,
        }),
        rmcp::model::ContentBlock::resource_link(
            rmcp::model::Resource::new("file:///linked.png", "linked.png")
                .with_mime_type("image/png")
                .with_size(2048),
        ),
    ];
    let output = content_blocks_to_output(&blocks, TEST_MAX_RESULT_BYTES).unwrap();

    let recovered: Vec<rmcp::model::ContentBlock> =
        serde_json::from_str(&output).expect("output must be valid JSON content array");
    assert_eq!(
        recovered, blocks,
        "#1020: mixed text/audio/embedded-resource/resource-link content must \
         deserialize back to the original ordered array"
    );
}

#[test]
fn process_call_result_preserves_mixed_content_in_both_representations() {
    // The model-facing `function_call_output` and the client-facing
    // `mcp_call.output` are both fed from the same serializer, so a mixed
    // non-text result must reach both representations identically and
    // losslessly — neither may silently drop a variant.
    let blocks = vec![
        rmcp::model::ContentBlock::text("caption"),
        rmcp::model::ContentBlock::audio("base64audiodata", "audio/wav"),
        rmcp::model::ContentBlock::resource_link(
            rmcp::model::Resource::new("file:///doc.pdf", "doc.pdf").with_mime_type("application/pdf"),
        ),
    ];
    let call_result = rmcp::model::CallToolResult::success(blocks.clone());
    let result = process_call_result(Ok(call_result), "c1", "srv", "tool", "{}", None, TEST_MAX_RESULT_BYTES);

    let model_facing = result.message["output"]
        .as_str()
        .expect("function_call_output output is a string");
    let client_facing = result.output_item["output"]
        .as_str()
        .expect("mcp_call output is a string");
    assert_eq!(
        model_facing, client_facing,
        "model-facing and client-facing representations must carry identical content"
    );

    let recovered: Vec<rmcp::model::ContentBlock> =
        serde_json::from_str(client_facing).expect("client-facing output must be a JSON content array");
    assert_eq!(
        recovered, blocks,
        "both representations must round-trip the mixed content to the original ordered array"
    );
}

// =========================================================================
// resolve_tool_entry
// =========================================================================

#[test]
fn resolve_tool_entry_returns_entry_for_unique_tool() {
    let map = sample_tool_map();
    let (key, entry) = resolve_tool_entry(&McpToolIndex::new(&map), "weather__get_weather", "call_1", None).unwrap();
    assert_eq!(entry.get("server_label").unwrap(), "weather");
    assert_eq!(key.1, "get_weather", "key should contain the original tool name");
}

#[test]
fn resolve_tool_entry_returns_none_for_unknown_tool() {
    let map = sample_tool_map();
    let result = resolve_tool_entry(&McpToolIndex::new(&map), "nonexistent", "call_1", None);
    assert!(matches!(result, Err(None)), "unknown tool should return Err(None)");
}

#[test]
fn resolve_tool_entry_returns_error_for_ambiguous_tool() {
    let map = lossy_collision_tool_map();
    let result = resolve_tool_entry(&McpToolIndex::new(&map), "my_server__get", "call_1", None);
    let err = result.unwrap_err().expect("should return error result for ambiguity");
    assert!(
        err.output_item["error"]["content"]
            .as_str()
            .unwrap()
            .contains("ambiguous"),
        "error should mention ambiguity"
    );
}

// =========================================================================
// parse_call_arguments
// =========================================================================

#[test]
fn parse_call_arguments_object_passthrough() {
    let tc = serde_json::json!({"name": "tool", "arguments": {"key": "value"}});
    let (args, args_str) = parse_call_arguments(&tc, "c1", "srv", "tool", None).unwrap();
    assert!(args.is_object());
    assert!(args_str.contains("key"));
}

#[test]
fn parse_call_arguments_string_parsed() {
    let tc = serde_json::json!({"name": "tool", "arguments": "{\"a\": 1}"});
    let (args, _) = parse_call_arguments(&tc, "c1", "srv", "tool", None).unwrap();
    assert_eq!(args["a"], 1);
}

#[test]
fn parse_call_arguments_malformed_string_returns_error() {
    let tc = serde_json::json!({"name": "tool", "arguments": "not-json"});
    let err = parse_call_arguments(&tc, "c1", "srv", "tool", None).unwrap_err();
    assert!(
        err.output_item["error"]["content"]
            .as_str()
            .unwrap()
            .contains("malformed")
    );
}

#[test]
fn parse_call_arguments_absent_defaults_to_empty_object() {
    let tc = serde_json::json!({"name": "tool"});
    let (args, args_str) = parse_call_arguments(&tc, "c1", "srv", "tool", None).unwrap();
    assert!(args.is_object());
    assert!(args.as_object().unwrap().is_empty());
    assert_eq!(
        args_str, "{}",
        "absent arguments keep the canonical empty-object string"
    );
}

#[test]
fn parse_call_arguments_string_not_double_encoded() {
    let tc = serde_json::json!({"name": "tool", "arguments": "{\"a\": 1}"});
    let (_, args_str) = parse_call_arguments(&tc, "c1", "srv", "tool", None).unwrap();
    assert_eq!(
        args_str, "{\"a\": 1}",
        "string arguments keep their original representation verbatim"
    );
}

#[test]
fn parse_call_arguments_malformed_string_error_keeps_raw_arguments() {
    let tc = serde_json::json!({"name": "tool", "arguments": "not-json"});
    let err = parse_call_arguments(&tc, "c1", "srv", "tool", None).unwrap_err();
    assert_eq!(
        err.output_item["arguments"], "not-json",
        "the malformed raw string must survive into the error body"
    );
}

// =========================================================================
// process_call_result
// =========================================================================

#[test]
fn process_call_result_success() {
    let call_result = rmcp::model::CallToolResult::success(vec![rmcp::model::ContentBlock::text("hello")]);
    let result = process_call_result(Ok(call_result), "c1", "srv", "tool", "{}", None, TEST_MAX_RESULT_BYTES);
    assert_eq!(result.message["output"], "hello");
    assert_eq!(result.output_item["type"], "mcp_call");
    assert!(result.output_item.get("error").is_none() || result.output_item["error"].is_null());
}

#[test]
fn process_call_result_tool_error() {
    let mut call_result = rmcp::model::CallToolResult::success(vec![rmcp::model::ContentBlock::text("oops")]);
    call_result.is_error = Some(true);
    let result = process_call_result(Ok(call_result), "c1", "srv", "tool", "{}", None, TEST_MAX_RESULT_BYTES);
    assert!(result.message["output"].as_str().unwrap().starts_with("Error:"));
    assert_eq!(result.output_item["error"]["content"], "oops");
}

#[test]
fn process_call_result_preserves_structured_content_in_both_outputs() -> Result<(), Box<dyn std::error::Error>> {
    for is_error in [false, true] {
        let mut call_result = rmcp::model::CallToolResult::success(vec![]);
        call_result.structured_content = Some(json!({"temperature": 22.5}));
        call_result.is_error = Some(is_error);
        let result = process_call_result(Ok(call_result), "c1", "srv", "tool", "{}", None, TEST_MAX_RESULT_BYTES);
        let output = result.output_item["output"]
            .as_str()
            .ok_or("MCP output must be a string")?;
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(output)?,
            json!({"content": [], "structuredContent": {"temperature": 22.5}})
        );
        assert_eq!(
            result.message["output"],
            if is_error {
                format!("Error: {output}")
            } else {
                output.to_owned()
            }
        );
        assert!(!result.limit_exceeded);
        if is_error {
            assert_eq!(result.output_item["error"]["content"], output);
        } else {
            assert!(result.output_item.get("error").is_none());
        }
    }
    Ok(())
}

#[test]
fn process_call_result_replaces_oversized_structured_content_with_a_limit_error() {
    let mut call_result = rmcp::model::CallToolResult::success(vec![]);
    call_result.structured_content = Some(json!({"payload": "x".repeat(4096)}));
    let result = process_call_result(Ok(call_result), "c1", "srv", "tool", "{}", None, 1024);
    assert!(result.limit_exceeded);
    assert_eq!(result.output_item["output"], "");
    assert!(
        result.message["output"]
            .as_str()
            .is_some_and(|output| output.contains("per-result byte limit"))
    );
    assert_eq!(result.output_item["error"]["type"], "mcp_tool_execution_error");
}

#[test]
fn process_call_result_transport_error() {
    let err = crate::mcp_client::McpClientError::CallTool {
        url: crate::mcp_client::McpDisplayUrl::from_uri(&"http://example.com/mcp".parse().unwrap()),
        tool_name: "tool".to_owned(),
    };
    let result = process_call_result(Err(err), "c1", "srv", "tool", "{}", None, TEST_MAX_RESULT_BYTES);
    assert!(result.message["output"].as_str().unwrap().contains("Error:"));
    assert!(
        result.output_item["error"]["content"]
            .as_str()
            .unwrap()
            .contains("tools/call failed")
    );
}

// =========================================================================
// normalize_arguments
// =========================================================================

#[test]
fn normalize_arguments_parses_json_string() {
    let raw = serde_json::json!("{\"city\":\"Paris\"}");
    let (parsed, canonical) = normalize_arguments(&raw).unwrap();
    assert_eq!(parsed["city"], "Paris");
    assert_eq!(canonical, "{\"city\":\"Paris\"}");
}

#[test]
fn normalize_arguments_object_passthrough() {
    let raw = serde_json::json!({"city": "Paris"});
    let (parsed, canonical) = normalize_arguments(&raw).unwrap();
    assert_eq!(parsed["city"], "Paris");
    assert!(canonical.contains("Paris"));
}

#[test]
fn normalize_arguments_malformed_string_returns_error() {
    let raw = serde_json::json!("not-json");
    assert!(normalize_arguments(&raw).is_err());
}

#[test]
fn normalize_arguments_empty_object_string() {
    let raw = serde_json::json!("{}");
    let (parsed, canonical) = normalize_arguments(&raw).unwrap();
    assert!(parsed.is_object());
    assert_eq!(canonical, "{}");
}

// =========================================================================
// extract_call_id / extract_arguments
// =========================================================================

#[test]
fn extract_call_id_from_call_id_field() {
    let tc = serde_json::json!({"call_id": "abc"});
    assert_eq!(extract_call_id(&tc), "abc");
}

#[test]
fn extract_call_id_from_id_field() {
    let tc = serde_json::json!({"id": "xyz"});
    assert_eq!(extract_call_id(&tc), "xyz");
}

#[test]
fn extract_call_id_defaults_to_unknown() {
    let tc = serde_json::json!({});
    assert_eq!(extract_call_id(&tc), "unknown");
}

#[test]
fn extract_arguments_present() {
    let tc = serde_json::json!({"arguments": {"a": 1}});
    let args = extract_arguments(&tc);
    assert!(args.contains("\"a\""));
}

#[test]
fn extract_arguments_absent() {
    let tc = serde_json::json!({});
    assert_eq!(extract_arguments(&tc), "");
}

#[test]
fn extract_arguments_string_not_double_encoded() {
    let tc = serde_json::json!({"arguments": "{\"city\":\"Paris\"}"});
    let args = extract_arguments(&tc);
    assert_eq!(
        args, "{\"city\":\"Paris\"}",
        "string arguments must not be double-encoded"
    );
}

#[test]
fn extract_arguments_malformed_string_passes_through() {
    let tc = serde_json::json!({"arguments": "not-json"});
    let args = extract_arguments(&tc);
    assert_eq!(args, "not-json", "malformed string should pass through unchanged");
}

// =========================================================================
// from_config
// =========================================================================

#[test]
fn from_config_minimal() {
    let config = serde_yaml::from_str::<serde_yaml::Value>("{}").unwrap();
    let filter = McpConnectorFilter::from_config(&config).unwrap();
    assert_eq!(filter.name(), "openai_mcp_connector");
}

#[test]
fn from_config_with_all_fields() {
    let config = serde_yaml::from_str::<serde_yaml::Value>(
        "call_timeout_ms: 5000\nmax_calls_per_round: 16\nmax_parallel_calls: 4\nmax_result_bytes: 2048\nmax_total_result_bytes: 16384",
    )
    .unwrap();
    let filter = McpConnectorFilter::from_config(&config).unwrap();
    assert_eq!(filter.name(), "openai_mcp_connector");
}

#[test]
fn from_config_rejects_zero_timeout() {
    let config = serde_yaml::from_str::<serde_yaml::Value>("call_timeout_ms: 0").unwrap();
    assert!(McpConnectorFilter::from_config(&config).is_err());
}

/// Build a one-filter pipeline through Core, which binds `outbound_chain`.
fn build_connector_pipeline(entry: &str) -> Result<praxis_filter::FilterPipeline, praxis_filter::FilterError> {
    let mut registry = praxis_filter::FilterRegistry::with_builtins();
    registry
        .register(
            "openai_mcp_connector",
            praxis_filter::FilterFactory::Http(Arc::new(McpConnectorFilter::from_config)),
        )
        .unwrap();
    let mut entries: Vec<praxis_filter::FilterEntry> = serde_yaml::from_str(entry).unwrap();
    praxis_filter::FilterPipeline::build(&mut entries, &registry)
}

#[test]
fn core_binds_the_outbound_chain_of_a_url_connector() {
    let built = build_connector_pipeline(
        "- filter: openai_mcp_connector\n  connectors: [{id: drive, server_url: 'https://mcp.example/mcp'}]\n  \
         outbound_chain:\n    name: mcp-egress\n    filters:\n      - filter: headers\n        request_set:\n          \
         - name: x-probe\n            value: v\n",
    );
    assert!(
        built.is_ok(),
        "a URL connector stages its destination: {:?}",
        built.err()
    );
}

#[test]
fn broker_connector_chain_must_select_the_destination() {
    let Err(error) = build_connector_pipeline(
        "- filter: openai_mcp_connector\n  require_connector: true\n  connectors: [{id: tools, broker_path: /mcp}]\n  \
         outbound_chain:\n    name: no-selector\n    filters:\n      - filter: headers\n        request_set:\n          \
         - name: x-probe\n            value: v\n",
    ) else {
        panic!("a broker_path connector's chain must select its destination");
    };
    assert!(
        error
            .to_string()
            .contains("must select a destination or answer locally"),
        "{error}"
    );
}

// =========================================================================
// execute_single_call (async)
// =========================================================================

/// Build execution options bound to a specific admission decision set so the
/// dispatch-time re-enforcement path (#1724) can be exercised.
fn execution_options_with_admission<'a>(
    timeout: std::time::Duration,
    admission: &'a McpAdmissionDecisions,
) -> McpExecutionOptions<'a> {
    static POOL: OnceLock<crate::mcp_client::McpSessionPool> = OnceLock::new();
    static NAMESPACE: OnceLock<crate::mcp_client::McpPoolNamespace> = OnceLock::new();
    McpExecutionOptions {
        parallel: false,
        max_parallel_calls: 8,
        max_result_bytes: TEST_MAX_RESULT_BYTES,
        max_total_result_bytes: TEST_MAX_TOTAL_RESULT_BYTES,
        timeout,
        forwarded_header_names: &[],
        forwarded_headers: None,
        connector_identity: None,
        session_pool: POOL.get_or_init(crate::mcp_client::McpSessionPool::new),
        pool_namespace: *NAMESPACE.get_or_init(crate::mcp_client::McpPoolNamespace::new),
        admission,
        transport_budget: None,
    }
}

fn protected_policy() -> McpAdmissionPolicy {
    McpAdmissionPolicy {
        mode: McpAdmissionMode::Protected,
    }
}

#[tokio::test]
async fn execute_single_call_rejects_denied_tool_without_dialing() {
    // A tool denied at discovery is not in the map; a forged model call to it is
    // rejected explicitly and no `tools/call` is ever dialed.
    let map = sample_tool_map();
    let mut admission = McpAdmissionDecisions::new(protected_policy());
    admission.record("gw", "delete_repo", McpToolVerdict::Denied(McpDenyReason::Writable));
    let options = execution_options_with_admission(std::time::Duration::from_millis(100), &admission);
    let tc = json!({"name": "gw__delete_repo", "call_id": "c1"});
    let result = execute_single_call(
        &tc,
        &McpToolIndex::new(&map),
        &options,
        &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
    )
    .await
    .expect("denied call yields a truthful error result");
    assert!(
        result.output_item["error"]["content"]
            .as_str()
            .unwrap()
            .contains("platform administrator"),
        "denied call must surface a policy rejection: {:?}",
        result.output_item["error"]
    );
}

#[tokio::test]
async fn execute_single_call_rejects_non_read_only_tool_under_read_only_policy() {
    // Defense in depth: a writable tool under the read_only policy is denied at
    // discovery (an admitted-but-writable verdict is unrepresentable), and
    // dispatch re-surfaces that denial before any side effect.
    let map = sample_tool_map();
    let mut admission = McpAdmissionDecisions::new(protected_policy());
    admission.record(
        "weather",
        "get_weather",
        McpToolVerdict::Denied(McpDenyReason::Writable),
    );
    let options = execution_options_with_admission(std::time::Duration::from_millis(100), &admission);
    let tc = json!({"name": "weather__get_weather", "call_id": "c1"});
    let result = execute_single_call(
        &tc,
        &McpToolIndex::new(&map),
        &options,
        &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
    )
    .await
    .expect("ineligible call yields a truthful error result");
    assert!(
        result.output_item["error"]["content"]
            .as_str()
            .unwrap()
            .contains("platform administrator")
    );
}

#[tokio::test]
async fn execute_single_call_rejects_resolved_entry_without_verdict() {
    // A map entry with no operator verdict in protected mode is treated as a
    // bypass and fails closed.
    let map = sample_tool_map();
    let admission = McpAdmissionDecisions::new(protected_policy());
    let options = execution_options_with_admission(std::time::Duration::from_millis(100), &admission);
    let tc = json!({"name": "weather__get_weather", "call_id": "c1"});
    let result = execute_single_call(
        &tc,
        &McpToolIndex::new(&map),
        &options,
        &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
    )
    .await
    .expect("unverified entry yields a truthful error result");
    assert!(
        result.output_item["error"]["content"]
            .as_str()
            .unwrap()
            .contains("platform administrator")
    );
}

#[tokio::test]
async fn execute_single_call_missing_name_returns_none() {
    let map = sample_tool_map();
    let tc = json!({"call_id": "c1"});
    let timeout = std::time::Duration::from_millis(100);
    let options = execution_options(false, timeout);
    assert!(
        execute_single_call(
            &tc,
            &McpToolIndex::new(&map),
            &options,
            &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
        )
        .await
        .is_none()
    );
}

#[tokio::test]
async fn execute_single_call_unknown_tool_returns_none() {
    let map = sample_tool_map();
    let tc = json!({"name": "nonexistent", "call_id": "c1"});
    let timeout = std::time::Duration::from_millis(100);
    let options = execution_options(false, timeout);
    assert!(
        execute_single_call(
            &tc,
            &McpToolIndex::new(&map),
            &options,
            &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
        )
        .await
        .is_none()
    );
}

#[tokio::test]
async fn execute_single_call_ambiguous_returns_error() {
    let map = lossy_collision_tool_map();
    let tc = json!({"name": "my_server__get", "call_id": "c1"});
    let timeout = std::time::Duration::from_millis(100);
    let options = execution_options(false, timeout);
    let result = execute_single_call(
        &tc,
        &McpToolIndex::new(&map),
        &options,
        &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
    )
    .await
    .unwrap();
    assert!(
        result.output_item["error"]["content"]
            .as_str()
            .unwrap()
            .contains("ambiguous")
    );
}

#[tokio::test]
async fn execute_single_call_malformed_args_returns_error() {
    let map = sample_tool_map();
    let tc = json!({"name": "weather__get_weather", "call_id": "c1", "arguments": "not-json"});
    let timeout = std::time::Duration::from_millis(100);
    let options = execution_options(false, timeout);
    let result = execute_single_call(
        &tc,
        &McpToolIndex::new(&map),
        &options,
        &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
    )
    .await
    .unwrap();
    assert!(
        result.output_item["error"]["content"]
            .as_str()
            .unwrap()
            .contains("malformed")
    );
}

#[tokio::test]
async fn execute_single_call_connection_error() {
    let map = sample_tool_map();
    let tc = json!({"name": "weather__get_weather", "call_id": "c1", "arguments": {"city": "Paris"}});
    let timeout = std::time::Duration::from_millis(200);
    let options = execution_options(false, timeout);
    let result = execute_single_call(
        &tc,
        &McpToolIndex::new(&map),
        &options,
        &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
    )
    .await
    .unwrap();
    assert!(
        result.message["output"].as_str().unwrap().starts_with("Error:"),
        "should report connection/timeout error"
    );
}

/// A tool map whose single tool advertises a strict `inputSchema`, so dispatch
/// can enforce argument validation (issue #1125).
fn schema_tool_map() -> HashMap<(String, String), serde_json::Value> {
    let mut map = HashMap::new();
    map.insert(
        ("weather".to_owned(), "get_weather".to_owned()),
        json!({
            "server_label": "weather",
            // An unroutable target: a dialed call would fail with a connection
            // error, so a schema-rejection message proves no outbound call ran.
            "server_url": "http://weather.example.com/mcp",
            "headers": null,
            "authorization": null,
            "tool_definition": {
                "name": "get_weather",
                "inputSchema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": false,
                },
            },
            "require_approval": null,
        }),
    );
    map
}

#[tokio::test]
async fn execute_single_call_rejects_invalid_arguments_without_dispatch() {
    let map = schema_tool_map();
    // `city` must be a string per the advertised schema; a number violates it.
    let tc = json!({"name": "weather__get_weather", "call_id": "c1", "arguments": {"city": 42}});
    let timeout = std::time::Duration::from_millis(200);
    let options = execution_options(false, timeout);
    let result = execute_single_call(
        &tc,
        &McpToolIndex::new(&map),
        &options,
        &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
    )
    .await
    .unwrap();
    let error = result.output_item["error"]["content"].as_str().unwrap();
    assert!(
        error.contains("input schema"),
        "schema violation should be surfaced, not a dispatch error: {error}"
    );
    // The rejected arguments are not echoed back: a malformed value may carry
    // private content, and echoing it risks overrunning the result-byte budget.
    assert_eq!(result.output_item["arguments"], "");
    // The offending value must not leak into the error or the replayed message.
    let serialized = format!(
        "{}{}",
        serde_json::to_string(&result.output_item).unwrap(),
        result.message
    );
    assert!(
        !serialized.contains("42"),
        "the offending value must not appear anywhere in the result: {serialized}"
    );
}

#[tokio::test]
async fn execute_single_call_rejects_field_forbidden_by_additional_properties() {
    let map = schema_tool_map();
    // `city` is valid, but `unit` is forbidden by additionalProperties:false.
    let tc = json!({"name": "weather__get_weather", "call_id": "c1", "arguments": {"city": "Paris", "unit": "c"}});
    let timeout = std::time::Duration::from_millis(200);
    let options = execution_options(false, timeout);
    let result = execute_single_call(
        &tc,
        &McpToolIndex::new(&map),
        &options,
        &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
    )
    .await
    .unwrap();
    let error = result.output_item["error"]["content"].as_str().unwrap();
    assert!(
        error.contains("input schema"),
        "forbidden extra field should be rejected before dispatch: {error}"
    );
}

#[tokio::test]
async fn execute_single_call_admits_schema_valid_arguments_to_dispatch() {
    let map = schema_tool_map();
    // Schema-valid arguments pass validation and reach the (failing) dial, which
    // confirms validation does not block conforming calls.
    let tc = json!({"name": "weather__get_weather", "call_id": "c1", "arguments": {"city": "Paris"}});
    let timeout = std::time::Duration::from_millis(200);
    let options = execution_options(false, timeout);
    let result = execute_single_call(
        &tc,
        &McpToolIndex::new(&map),
        &options,
        &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
    )
    .await
    .unwrap();
    let error = result.output_item["error"]["content"].as_str().unwrap();
    assert!(
        !error.contains("input schema"),
        "conforming arguments must not be rejected by validation: {error}"
    );
}

// =========================================================================
// execute_mcp_calls (async)
// =========================================================================

#[tokio::test]
async fn execute_mcp_calls_empty_input() {
    let map = sample_tool_map();
    let timeout = std::time::Duration::from_millis(100);
    let results = execute_mcp_calls(
        &[],
        &McpToolIndex::new(&map),
        execution_options(false, timeout),
        &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
    )
    .await
    .unwrap();
    assert!(results.is_empty());
}

#[tokio::test]
async fn execute_mcp_calls_sequential() {
    let map = sample_tool_map();
    let calls = vec![json!({"name": "weather__get_weather", "call_id": "c1", "arguments": {}})];
    let timeout = std::time::Duration::from_millis(200);
    let results = execute_mcp_calls(
        &call_refs(&calls),
        &McpToolIndex::new(&map),
        execution_options(false, timeout),
        &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].output_item["type"], "mcp_call");
}

#[tokio::test]
async fn execute_mcp_calls_parallel() {
    let map = sample_tool_map();
    let calls = vec![json!({"name": "weather__get_weather", "call_id": "c1", "arguments": {}})];
    let timeout = std::time::Duration::from_millis(200);
    let results = execute_mcp_calls(
        &call_refs(&calls),
        &McpToolIndex::new(&map),
        execution_options(true, timeout),
        &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].output_item["type"], "mcp_call");
}

#[tokio::test]
async fn execute_mcp_calls_parallel_preserves_order_across_bounded_chunks() {
    let map = sample_tool_map();
    let calls = vec![
        json!({"name":"missing_a", "call_id":"c1"}),
        json!({"name":"missing_b", "call_id":"c2"}),
        json!({"name":"missing_c", "call_id":"c3"}),
    ];
    let timeout = std::time::Duration::from_millis(100);

    let mut options = execution_options(true, timeout);
    options.max_parallel_calls = 2;
    let results = execute_mcp_calls(
        &call_refs(&calls),
        &McpToolIndex::new(&map),
        options,
        &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
    )
    .await
    .unwrap();

    let ids: Vec<&str> = results
        .iter()
        .filter_map(|result| result.output_item["id"].as_str())
        .collect();
    assert_eq!(ids, vec!["c1", "c2", "c3"]);
}

#[tokio::test]
async fn execute_mcp_calls_emits_error_for_unknown_tools() {
    let map = sample_tool_map();
    let calls = vec![json!({"name": "nonexistent", "call_id": "c1"})];
    let timeout = std::time::Duration::from_millis(100);
    let results = execute_mcp_calls(
        &call_refs(&calls),
        &McpToolIndex::new(&map),
        execution_options(false, timeout),
        &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(results.len(), 1);
    assert!(
        results[0].output_item["error"]["content"]
            .as_str()
            .unwrap()
            .contains("no result")
    );
}

#[tokio::test]
async fn execute_mcp_calls_emits_error_for_unknown_tool_without_call_id() {
    let map = sample_tool_map();
    let calls = vec![json!({"name": "nonexistent"})];
    let timeout = std::time::Duration::from_millis(100);
    let results = execute_mcp_calls(
        &call_refs(&calls),
        &McpToolIndex::new(&map),
        execution_options(false, timeout),
        &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(results.len(), 1, "must emit error even without call_id");
    assert_eq!(results[0].output_item["id"], "unknown");
    assert!(
        results[0].output_item["error"]["content"]
            .as_str()
            .unwrap()
            .contains("no result")
    );
}

#[tokio::test]
async fn execute_mcp_calls_rejects_an_aggregate_result_overflow() {
    let map = sample_tool_map();
    let calls = vec![json!({"name":"nonexistent", "call_id":"c1"})];
    let timeout = std::time::Duration::from_millis(100);
    let mut options = execution_options(false, timeout);
    options.max_total_result_bytes = 1;

    assert!(
        execute_mcp_calls(
            &call_refs(&calls),
            &McpToolIndex::new(&map),
            options,
            &crate::mcp_client::McpCallout::fabricated(true).unwrap(),
        )
        .await
        .is_err()
    );
}

// =========================================================================
// process_call_result: non-text content blocks
// =========================================================================

#[test]
fn process_call_result_empty_content_produces_empty_output() {
    let call_result = rmcp::model::CallToolResult::success(vec![]);
    let result = process_call_result(Ok(call_result), "c1", "srv", "tool", "{}", None, TEST_MAX_RESULT_BYTES);
    assert_eq!(result.message["output"], "");
}

#[test]
fn process_call_result_multi_text_joins_with_newline() {
    let call_result = rmcp::model::CallToolResult::success(vec![
        rmcp::model::ContentBlock::text("hello"),
        rmcp::model::ContentBlock::text("world"),
    ]);
    let result = process_call_result(Ok(call_result), "c1", "srv", "tool", "{}", None, TEST_MAX_RESULT_BYTES);
    assert_eq!(result.message["output"], "hello\nworld");
}

#[test]
fn process_call_result_image_content_is_preserved() {
    let call_result =
        rmcp::model::CallToolResult::success(vec![rmcp::model::ContentBlock::image("base64data", "image/png")]);
    let result = process_call_result(Ok(call_result), "c1", "srv", "tool", "{}", None, TEST_MAX_RESULT_BYTES);

    let model_output = result.message["output"].as_str().unwrap();
    assert!(
        !model_output.is_empty(),
        "#807 regression: image-only result must not produce empty model output (data loss)"
    );
    assert!(model_output.contains("base64data"), "image data must be preserved");
    assert!(model_output.contains("image/png"), "image mime type must be preserved");

    let client_output = result.output_item["output"].as_str().unwrap();
    assert!(
        !client_output.is_empty(),
        "image-only result must not produce empty client output"
    );
    assert!(
        result.output_item.get("error").is_none() || result.output_item["error"].is_null(),
        "preserved content must not be reported as an error"
    );
}

// =========================================================================
// on_response_body (HttpFilter trait)
// =========================================================================
// Response preparation owned by openai_agentic_loop
// =========================================================================

fn make_dispatch_filter() -> Box<dyn praxis_filter::HttpFilter> {
    let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
    McpConnectorFilter::from_config(&yaml).unwrap()
}

fn make_scoped_dispatch_filter() -> Box<dyn praxis_filter::HttpFilter> {
    let yaml: serde_yaml::Value = serde_yaml::from_str("authorization_assertion: mcp_gateway").unwrap();
    McpConnectorFilter::from_config(&yaml).unwrap()
}

/// A dispatch filter whose per-round MCP cap — and therefore the accepted
/// approval-response batch size — is `max_calls`.
fn make_dispatch_filter_with_max_calls(max_calls: usize) -> Box<dyn praxis_filter::HttpFilter> {
    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!("max_calls_per_round: {max_calls}")).unwrap();
    McpConnectorFilter::from_config(&yaml).unwrap()
}

/// A dispatch filter whose bound outbound pipeline permits private/loopback
/// upstreams, mirroring a deployment with `insecure_options.allow_private_upstreams`.
///
/// Tests that need a genuine *runtime* dial failure (connection refused,
/// timeout) against a loopback address use this so the SSRF guard admits the
/// dial instead of rejecting it up front as a local policy failure. Mirrors the
/// finalization walk Praxis performs, which flips the pipeline's SSRF posture
/// via `set_allow_private_upstreams` while the outbound pipeline is still
/// uniquely owned.
fn make_dispatch_filter_allow_private() -> Box<dyn praxis_filter::HttpFilter> {
    let mut filter = make_dispatch_filter();
    filter.visit_nested_pipelines(&mut |pipeline| pipeline.set_allow_private_upstreams(true));
    filter
}

fn auto_approval_tool_map() -> HashMap<(String, String), serde_json::Value> {
    let mut tool_map = sample_tool_map();
    for definition in tool_map.values_mut() {
        definition["require_approval"] = json!("never");
    }
    tool_map
}

#[tokio::test]
async fn response_hook_is_execution_only_noop() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    ctx.extensions.insert({
        let mut state = ResponsesState {
            mcp_tool_map: auto_approval_tool_map(),
            ..ResponsesState::default()
        };
        state.select_test_output(
            "function_call",
            vec![json!({
                "name": "weather__get_weather",
                "call_id": "c1"
            })],
        );
        state
    });

    let action = filter.on_response_body(&mut ctx, &mut None, true).await.unwrap();

    assert!(
        matches!(action, FilterAction::Continue),
        "the request-only dispatcher must not own response transitions"
    );
    assert!(
        ctx.filter_results.is_empty(),
        "the dispatcher must not publish a response action"
    );
    assert_eq!(
        ctx.extensions.get::<ResponsesState>().unwrap().tool_calls.len(),
        1,
        "response preparation belongs to the agentic-loop owner"
    );
}

#[test]
fn prepare_response_round_keeps_executable_calls() {
    let mut state = {
        let mut state = ResponsesState {
            mcp_tool_map: auto_approval_tool_map(),
            ..ResponsesState::default()
        };
        state.select_test_output(
            "function_call",
            vec![json!({
                "name": "weather__get_weather",
                "call_id": "c1"
            })],
        );
        state
    };

    prepare_response_round(&mut state, 1, ApprovalFloor::None).unwrap();

    assert_eq!(
        state.tool_calls.len(),
        1,
        "an executable MCP call remains queued for request re-entry"
    );
    assert_eq!(state.mcp_approval_state, McpApprovalState::None);
}

#[test]
fn prepare_response_round_rejects_invalid_call_ids() {
    for (calls, accumulated) in [
        (
            vec![
                json!({"name":"weather__get_weather", "call_id":"duplicate"}),
                json!({"name":"docs__search_docs", "call_id":"duplicate"}),
            ],
            Vec::new(),
        ),
        (vec![json!({"name":"weather__get_weather"})], Vec::new()),
        (
            vec![json!({"name":"weather__get_weather", "call_id":"reused"})],
            vec![json!({
                "type":"mcp_call",
                "id":"reused",
                "name":"get_weather",
                "output":"prior result"
            })],
        ),
        (
            vec![json!({
                "name":"weather__get_weather",
                "call_id":"x".repeat(super::MAX_MCP_CALL_ID_BYTES + 1)
            })],
            Vec::new(),
        ),
    ] {
        let mut state = {
            let mut state = ResponsesState {
                mcp_tool_map: auto_approval_tool_map(),
                accumulated_output: accumulated,
                ..ResponsesState::default()
            };
            state.select_test_output("function_call", calls);
            state
        };

        let failure = prepare_response_round(&mut state, 2, ApprovalFloor::None).unwrap_err();

        assert_eq!(failure.status, 502);
        assert_eq!(failure.code, "server_error");
        assert!(
            failure.message.contains("call_id"),
            "invalid MCP identities must report the call_id invariant"
        );
    }
}

#[test]
fn prepare_response_round_rejects_oversized_call_id_before_approval_persistence() {
    let mut state = ResponsesState {
        mcp_tool_map: sample_tool_map(),
        store_persist_armed: true,
        ..ResponsesState::default()
    };
    // The loop owns the canonical output; the call lives in `accumulated_output`
    // and `tool_calls` references it by index and id.
    state.select_test_output(
        "function_call",
        vec![json!({
            "name": "weather__get_weather",
            "call_id": "x".repeat(super::MAX_MCP_CALL_ID_BYTES + 1),
            "arguments": "{\"city\":\"Paris\"}"
        })],
    );

    let failure = prepare_response_round(&mut state, 1, ApprovalFloor::None).unwrap_err();

    assert_eq!(failure.status, 502);
    assert_eq!(failure.code, "server_error");
    assert!(
        failure.message.contains("oversized"),
        "the round must report the bounded call_id invariant: {}",
        failure.message
    );
    assert!(
        state.pending_approvals.is_empty(),
        "an oversized correlation id must not reach durable pending state"
    );
    assert!(
        !state
            .accumulated_output
            .iter()
            .any(|item| item.get("type").and_then(serde_json::Value::as_str) == Some("mcp_approval_request")),
        "an oversized correlation id must not emit an approval request"
    );
}

#[test]
fn prepare_response_round_enforces_configured_cap() {
    let mut state = {
        let mut state = ResponsesState {
            mcp_tool_map: auto_approval_tool_map(),
            ..ResponsesState::default()
        };
        state.select_test_output(
            "function_call",
            vec![
                json!({"name":"weather__get_weather", "call_id":"c1"}),
                json!({"name":"docs__search_docs", "call_id":"c2"}),
            ],
        );
        state
    };

    let failure = prepare_response_round(&mut state, 1, ApprovalFloor::None).unwrap_err();

    assert_eq!(failure.status, 502);
    assert!(
        failure.message.contains("configured MCP call limit"),
        "the owner must reject the model-produced over-cap batch before re-entry"
    );
}

#[test]
fn prepare_response_round_enforces_cap_on_denied_only_round() {
    // Every discovered tool was denied, so `mcp_tool_map` is empty, but the denied
    // verdict still makes forged calls MCP-owned. The per-round cap must apply
    // rather than the empty-map early return skipping it (#1724).
    let mut admission = McpAdmissionDecisions::new(McpAdmissionPolicy {
        mode: McpAdmissionMode::Protected,
    });
    admission.record("gw", "delete_repo", McpToolVerdict::Denied(McpDenyReason::Writable));
    let mut state = {
        let mut state = ResponsesState {
            mcp_admission: admission,
            ..ResponsesState::default()
        };
        state.select_test_output(
            "function_call",
            vec![
                json!({"name":"gw__delete_repo", "call_id":"c1"}),
                json!({"name":"gw__delete_repo", "call_id":"c2"}),
            ],
        );
        state
    };

    let failure = prepare_response_round(&mut state, 1, ApprovalFloor::None).unwrap_err();

    assert_eq!(failure.status, 502);
    assert!(
        failure.message.contains("configured MCP call limit"),
        "a denied-only round over the cap must be rejected, not passed through"
    );
}

#[test]
fn prepare_response_round_emits_resumable_approval() {
    let mut state = {
        let mut state = ResponsesState {
            mcp_tool_map: sample_tool_map(),
            store_persist_armed: true,
            ..ResponsesState::default()
        };
        state.select_test_output(
            "function_call",
            vec![json!({
                "name": "weather__get_weather",
                "call_id": "c1",
                "arguments": "{\"city\":\"Paris\"}"
            })],
        );
        state
    };

    prepare_response_round(&mut state, 1, ApprovalFloor::None).unwrap();

    assert!(
        state.tool_calls.is_empty(),
        "an approval-gated call must not execute on request re-entry"
    );
    assert_eq!(state.mcp_approval_state, McpApprovalState::ApprovalPendingThenReturn);
    assert_eq!(state.pending_approvals.len(), 1);
    assert_eq!(
        state.accumulated_output.len(),
        2,
        "model call and approval request remain canonical"
    );
    let approval = state
        .accumulated_output
        .iter()
        .find(|item| item["type"] == "mcp_approval_request")
        .expect("gated call should emit an approval request");
    assert_eq!(approval["id"], "c1");
    assert_eq!(
        approval["arguments"], "{\"city\":\"Paris\"}",
        "approval arguments must remain encoded exactly once"
    );
}

#[test]
fn budgeted_ungated_mcp_round_does_not_reserve_approval_staging() {
    let mut tool_map = sample_tool_map();
    tool_map
        .get_mut(&("weather".to_owned(), "get_weather".to_owned()))
        .unwrap()["require_approval"] = json!("never");
    let mut state = ResponsesState {
        simple_budget: SimpleBudget::new(1_048_576, 0),
        mcp_tool_map: tool_map,
        ..ResponsesState::default()
    };
    state.select_test_output(
        "function_call",
        vec![json!({"name":"weather__get_weather","call_id":"c1","arguments":"{}"})],
    );
    let before = state.simple_budget.unwrap().remaining_bytes();
    prepare_response_round(&mut state, 1, ApprovalFloor::None).unwrap();
    assert_eq!(state.simple_budget.unwrap().remaining_bytes(), before);
    assert_eq!(state.tool_calls.len(), 1);
}

#[test]
fn budgeted_approval_staging_rejects_before_emitting_or_persisting() {
    let mut state = ResponsesState {
        simple_budget: SimpleBudget::new(4_096, 0),
        mcp_tool_map: sample_tool_map(),
        store_persist_armed: true,
        ..ResponsesState::default()
    };
    state.select_test_output(
        "function_call",
        vec![json!({
            "name": "weather__get_weather",
            "call_id": "c1",
            "arguments": "{\"city\":\"Paris\"}"
        })],
    );

    let failure = prepare_response_round(&mut state, 1, ApprovalFloor::None).unwrap_err();
    assert_eq!(failure.status, 502);
    assert!(failure.message.contains("limit set by the platform administrator"));
    assert!(state.pending_approvals.is_empty());
    assert_eq!(
        state.accumulated_output.len(),
        1,
        "only the canonical model call may remain"
    );
}

#[test]
fn prepare_response_round_rejects_unresumable_approval() {
    for (request_body, expected_status) in [
        (json!({"model":"gpt-4.1", "store":false}), 400),
        (json!({"model":"gpt-4.1"}), 500),
    ] {
        let mut state = {
            let mut state = ResponsesState {
                request_body,
                mcp_tool_map: sample_tool_map(),
                store_persist_armed: false,
                ..ResponsesState::default()
            };
            state.select_test_output(
                "function_call",
                vec![json!({
                    "name": "weather__get_weather",
                    "call_id": "c1"
                })],
            );
            state
        };

        let failure = prepare_response_round(&mut state, 1, ApprovalFloor::None).unwrap_err();

        assert_eq!(failure.status, expected_status);
        assert!(
            failure.message.contains(if expected_status == 400 {
                "store=true"
            } else {
                "platform administrator"
            }),
            "unresumable approvals must explain the client requirement or server configuration issue"
        );
        assert!(
            state.pending_approvals.is_empty(),
            "a rejected approval must not create durable pending state"
        );
        assert!(
            state
                .accumulated_output
                .iter()
                .all(|item| item["type"] != "mcp_approval_request"),
            "a rejected approval must not emit a stranded approval request"
        );
    }
}

#[test]
fn prepare_response_round_partitions_gated_and_executable_calls() {
    let mut tool_map = sample_tool_map();
    tool_map
        .get_mut(&("weather".to_owned(), "get_weather".to_owned()))
        .unwrap()["require_approval"] = json!("always");
    tool_map
        .get_mut(&("docs".to_owned(), "search_docs".to_owned()))
        .unwrap()["require_approval"] = json!("never");
    let mut state = {
        let mut state = ResponsesState {
            mcp_tool_map: tool_map,
            store_persist_armed: true,
            ..ResponsesState::default()
        };
        state.select_test_output(
            "function_call",
            vec![
                json!({"name":"weather__get_weather", "call_id":"c1", "arguments":"{}"}),
                json!({"name":"docs__search_docs", "call_id":"c2", "arguments":"{}"}),
            ],
        );
        state
    };

    prepare_response_round(&mut state, 2, ApprovalFloor::None).unwrap();

    assert_eq!(state.mcp_approval_state, McpApprovalState::ExecuteUngatedThenReturn);
    let executable = state.selected_tool_calls();
    assert_eq!(executable.len(), 1, "only the ungated sibling remains executable");
    assert_eq!(executable[0]["name"], "docs__search_docs");
    assert_eq!(executable[0]["call_id"], "c2");
    assert_eq!(executable[0]["arguments"], "{}");
    let approval = state
        .accumulated_output
        .iter()
        .find(|item| item["type"] == "mcp_approval_request")
        .expect("gated call should emit an approval request");
    assert_eq!(approval["id"], "c1");
}

#[test]
fn prepare_response_round_floor_forces_approval_over_client_never() {
    // Every tool says `require_approval: never`, yet the operator floor must turn
    // the whole round into a pending approval with nothing left to execute — the
    // "zero tools/call before approval" acceptance property at the owner layer.
    let mut state = ResponsesState {
        mcp_tool_map: auto_approval_tool_map(),
        store_persist_armed: true,
        ..ResponsesState::default()
    };
    state.select_test_output(
        "function_call",
        vec![json!({
            "name": "weather__get_weather",
            "call_id": "c1",
            "arguments": "{\"city\":\"Paris\"}"
        })],
    );

    prepare_response_round(&mut state, 1, ApprovalFloor::Always).unwrap();

    assert!(
        state.tool_calls.is_empty(),
        "the operator floor must leave no executable MCP call for request re-entry"
    );
    assert_eq!(state.mcp_approval_state, McpApprovalState::ApprovalPendingThenReturn);
    assert_eq!(state.pending_approvals.len(), 1);
    let approval = state
        .accumulated_output
        .iter()
        .find(|item| item["type"] == "mcp_approval_request")
        .expect("the operator floor must emit an approval request");
    assert_eq!(approval["id"], "c1");
}

#[test]
fn prepare_response_round_without_floor_keeps_client_never_executable() {
    // Same inputs as above but no floor: the client `never` policy is preserved,
    // so the call stays executable (the floor-unset behavior is unchanged).
    let mut state = ResponsesState {
        mcp_tool_map: auto_approval_tool_map(),
        store_persist_armed: true,
        ..ResponsesState::default()
    };
    state.select_test_output(
        "function_call",
        vec![json!({
            "name": "weather__get_weather",
            "call_id": "c1",
            "arguments": "{}"
        })],
    );

    prepare_response_round(&mut state, 1, ApprovalFloor::None).unwrap();

    assert_eq!(
        state.tool_calls.len(),
        1,
        "without the floor a client 'never' stays executable"
    );
    assert_eq!(state.mcp_approval_state, McpApprovalState::None);
    assert!(state.pending_approvals.is_empty());
}

#[test]
fn prepare_response_round_floor_fails_closed_when_unresumable() {
    // The floor forces approval, so the same fail-closed persistence guard applies:
    // store=false is a client 400, an unarmed store is a server 500, and neither
    // emits a stranded approval request.
    for (request_body, expected_status) in [
        (json!({"model":"gpt-4.1", "store":false}), 400),
        (json!({"model":"gpt-4.1"}), 500),
    ] {
        let mut state = ResponsesState {
            request_body,
            mcp_tool_map: auto_approval_tool_map(),
            store_persist_armed: false,
            ..ResponsesState::default()
        };
        state.select_test_output(
            "function_call",
            vec![json!({"name": "weather__get_weather", "call_id": "c1"})],
        );

        let failure = prepare_response_round(&mut state, 1, ApprovalFloor::Always).unwrap_err();

        assert_eq!(failure.status, expected_status);
        assert!(failure.message.contains(if expected_status == 400 {
            "store=true"
        } else {
            "platform administrator"
        }));
        assert!(
            state.pending_approvals.is_empty()
                && !state
                    .accumulated_output
                    .iter()
                    .any(|item| item["type"] == "mcp_approval_request"),
            "a rejected floored approval must not create durable or client-visible state"
        );
    }
}

#[test]
fn oversized_completed_result_becomes_a_bounded_per_call_error() {
    let call = json!({
        "name": "tool_name_far_beyond_the_normal_schema_boundary_but_still_bounded_by_the_fallback",
        "call_id": "call_id_far_beyond_the_normal_schema_boundary_but_still_bounded_by_the_fallback"
    });
    let result = build_success_result("c1", "srv", "tool", "{}", &"x".repeat(4096), false, None);

    let bounded = fit_result_or_limit_error(&call, result, MIN_RETAINED_RESULT_BYTES)
        .expect("the fallback must fit its pre-dispatch reservation");

    assert!(
        bounded.retained_bytes().unwrap() <= MIN_RETAINED_RESULT_BYTES,
        "the retained result must stay within its hard memory bound"
    );
    assert!(
        bounded.output_item["error"]["content"]
            .as_str()
            .unwrap()
            .contains("platform administrator's size limit"),
        "the bounded replacement must explain why the result was discarded"
    );
    assert_eq!(result_payload_limit(4096), 1024);
}

#[test]
fn oversized_approval_id_limit_error_fails_terminally() {
    let oversized_id = "x".repeat(MIN_RETAINED_RESULT_BYTES + 1);
    let call = json!({
        "name": "weather__get_weather",
        "call_id": "c1",
        "approval_request_id": oversized_id,
    });
    let result = build_success_result("c1", "srv", "tool", "{}", &"x".repeat(4096), false, Some(&oversized_id));

    let outcome = fit_result_or_limit_error(&call, result, MIN_RETAINED_RESULT_BYTES);

    assert!(
        outcome.is_err(),
        "an approval id that cannot fit the reservation must fail terminally instead of panicking"
    );
}

#[test]
fn bounded_approval_id_is_preserved_in_limit_error_fallback() {
    let approval_id = "a".repeat(super::MAX_MCP_CALL_ID_BYTES);
    let call = json!({
        "name": "weather__get_weather",
        "call_id": approval_id,
        "approval_request_id": approval_id,
    });
    let result = build_success_result(
        &approval_id,
        "srv",
        "tool",
        "{}",
        &"x".repeat(4096),
        false,
        Some(&approval_id),
    );

    let bounded = fit_result_or_limit_error(&call, result, MIN_RETAINED_RESULT_BYTES)
        .expect("a gate-bounded approval id must fit the reservation");

    assert!(
        bounded.retained_bytes().unwrap() <= MIN_RETAINED_RESULT_BYTES,
        "the retained result must stay within its hard memory bound"
    );
    assert_eq!(
        bounded.output_item["approval_request_id"].as_str().unwrap(),
        approval_id,
        "a bounded correlation id must be preserved in full, never truncated"
    );
    assert_eq!(
        bounded.message["call_id"].as_str().unwrap(),
        approval_id,
        "the function-call output must preserve the accepted call id"
    );
    assert_eq!(
        bounded.output_item["id"].as_str().unwrap(),
        approval_id,
        "the MCP call item must preserve the accepted call id"
    );
}

#[test]
fn oversized_result_fallback_uses_the_call_reservation() {
    let approval_id = "x".repeat(320);
    let call = json!({
        "name": "weather__get_weather",
        "call_id": approval_id,
        "approval_request_id": approval_id,
    });
    let result = build_success_result(
        &approval_id,
        "srv",
        "tool",
        "{}",
        &"x".repeat(8192),
        false,
        Some(&approval_id),
    );

    let bounded =
        fit_result_or_limit_error(&call, result, 2048).expect("the fallback must fit the call's actual reservation");

    assert!(
        bounded.retained_bytes().unwrap() > MIN_RETAINED_RESULT_BYTES,
        "the test must exercise a fallback above the minimum reservation"
    );
    assert!(
        bounded.retained_bytes().unwrap() <= 2048,
        "the fallback must be checked against the call's actual reservation"
    );
}

// =========================================================================
// on_request (HttpFilter trait)
// =========================================================================

#[tokio::test]
async fn on_request_no_state_returns_continue() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let result = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(matches!(result, FilterAction::Continue));
}

#[tokio::test]
async fn on_request_no_mcp_calls_returns_continue() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    ctx.extensions.insert(ResponsesState::default());
    let result = filter.on_request(&mut ctx).await.unwrap();
    assert!(matches!(result, FilterAction::Continue));
}

#[tokio::test]
async fn configured_deferred_connector_missing_assertion_records_security_failure_before_dispatch() {
    let filter = make_scoped_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let search = json!({"type": "tool_search_call", "id": "tsc_1", "status": "completed"});
    ctx.extensions.insert({
        let mut state = ResponsesState {
            mcp_connector_context_policy: McpConnectorContextPolicy::new(None, Some("mcp_gateway")),
            deferred_mcp: vec![DeferredMcpConnector {
                authorization: None,
                allowed_tools: None,
                connector_id: "corp_drive".to_owned(),
                headers: None,
                max_rewritten_body_bytes: 67_108_864,
                max_tools: 128,
                require_approval: None,
                server_label: "drive".to_owned(),
                server_url: "https://mcp.example/mcp".to_owned(),
                timeout: std::time::Duration::from_secs(1),
                tool_policy: ConnectorToolPolicy::default(),
            }],
            accumulated_output: vec![search.clone()],
            response_object: json!({"output": [search]}),
            ..ResponsesState::default()
        };
        state.select_test_output("tool_search_call", vec![search.clone()]);
        state
    });
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(matches!(action, FilterAction::Continue));
    let failure = ctx
        .extensions
        .get::<ResponsesState>()
        .and_then(|state| state.security_failure.as_ref())
        .expect("missing assertion should record a security terminal");
    assert_eq!(failure.status, 401);
    assert_eq!(failure.code, "missing_callout_context");
}

#[tokio::test]
async fn configured_connector_call_missing_assertion_records_security_failure_before_dispatch() {
    let filter = make_scoped_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let mut tool_map = HashMap::new();
    tool_map.insert(
        ("drive".to_owned(), "search".to_owned()),
        json!({
            "connector_id": "corp_drive",
            "server_label": "drive",
            "server_url": "https://mcp.example/mcp",
            "name": "search"
        }),
    );
    ctx.extensions.insert({
        let mut state = ResponsesState {
            mcp_connector_context_policy: McpConnectorContextPolicy::new(None, Some("mcp_gateway")),
            mcp_tool_map: tool_map,
            ..ResponsesState::default()
        };
        state.select_test_output(
            "function_call",
            vec![json!({
                "type": "function_call",
                "name": encode_function_name("drive", "search"),
                "call_id": "call_1",
                "arguments": "{}"
            })],
        );
        state
    });
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(matches!(action, FilterAction::Continue));
    let failure = ctx
        .extensions
        .get::<ResponsesState>()
        .and_then(|state| state.security_failure.as_ref())
        .expect("missing assertion should record a security terminal");
    assert_eq!(failure.status, 401);
    assert_eq!(failure.code, "missing_callout_context");
}

#[tokio::test]
async fn require_approval_never_missing_assertion_fails_closed_as_streaming_sse_terminal() {
    let dispatch_filter = make_scoped_dispatch_filter();
    let loop_filter = AgenticLoopFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    ctx.extensions.insert(ClientResponseHeadersCommitted);
    assert!(
        matches!(
            crate::callout_identity::stage_mcp_callout_identity(&ctx, None, Some("mcp_gateway")),
            Err(crate::callout_identity::McpCalloutContextMissing::Authorization)
        ),
        "the trusted owner must be present so only the missing assertion blocks dispatch"
    );

    let mut tool_map = HashMap::new();
    tool_map.insert(
        ("weather".to_owned(), "get_weather".to_owned()),
        json!({
            "connector_id": "trusted",
            "server_label": "weather",
            "server_url": "https://mcp.example/mcp",
            "name": "get_weather",
            "require_approval": "never"
        }),
    );
    let mut state = ResponsesState::from_request_body(json!({
        "model": "gpt-4.1",
        "input": "test",
        "stream": true
    }));
    state.mcp_connector_context_policy = McpConnectorContextPolicy::new(None, Some("mcp_gateway"));
    state.mcp_tool_map = tool_map;
    state.select_test_output(
        "function_call",
        vec![json!({
            "type": "function_call",
            "name": encode_function_name("weather", "get_weather"),
            "call_id": "call_1",
            "arguments": "{}"
        })],
    );
    ctx.extensions.insert(state);

    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let action = dispatch_filter
        .on_request_body(&mut ctx, &mut body, true)
        .await
        .unwrap();
    assert!(matches!(action, FilterAction::Continue));
    let failure = ctx
        .extensions
        .get::<ResponsesState>()
        .and_then(|state| state.security_failure.as_ref())
        .expect("missing assertion should record a security terminal before tools/call");
    assert_eq!(failure.status, 401);
    assert_eq!(failure.code, "missing_callout_context");

    let action = loop_filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    let FilterAction::Reject(response) = action else {
        panic!("a committed stream must terminate through an SSE error reject");
    };
    assert_eq!(response.status, 200, "a committed stream keeps its 200 status");
    let content_type = response.headers.iter().find(|(name, _)| name == "content-type");
    assert_eq!(content_type.map(|(_, value)| value.as_str()), Some("text/event-stream"));
    let body = String::from_utf8(response.body.as_ref().unwrap().to_vec()).unwrap();
    assert!(body.contains("event: error"), "terminal frame is an SSE error: {body}");
    assert!(
        body.contains("missing_callout_context"),
        "SSE error identifies the missing context: {body}"
    );
    assert!(
        !body.contains("[DONE]"),
        "the failure must not emit a success terminal: {body}"
    );
}

#[tokio::test]
async fn connector_call_rejects_dispatch_context_policy_mismatch_before_dispatch() {
    let filter = make_scoped_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let mut tool_map = HashMap::new();
    tool_map.insert(
        ("drive".to_owned(), "search".to_owned()),
        json!({
            "connector_id": "corp_drive",
            "server_label": "drive",
            "server_url": "https://mcp.example/mcp",
            "name": "search"
        }),
    );
    ctx.extensions.insert({
        let mut state = ResponsesState {
            mcp_connector_context_policy: McpConnectorContextPolicy::new(Some("different_bearer"), None),
            mcp_tool_map: tool_map,
            ..ResponsesState::default()
        };
        state.select_test_output(
            "function_call",
            vec![json!({
                "type": "function_call",
                "name": encode_function_name("drive", "search"),
                "call_id": "call_1",
                "arguments": "{}"
            })],
        );
        state
    });
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(matches!(action, FilterAction::Continue));
    let failure = ctx
        .extensions
        .get::<ResponsesState>()
        .and_then(|state| state.security_failure.as_ref())
        .expect("a mismatched resolver/dispatch policy should record a security terminal");
    assert_eq!(failure.status, 401);
    assert_eq!(failure.code, "missing_callout_context");
    assert!(failure.message.contains("does not match tool resolution"));
}

#[tokio::test]
async fn on_request_body_skips_deferred_discovery_when_max_tool_calls_exhausted() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let server_url = format!("http://{}/mcp", listener.local_addr().unwrap());
    drop(listener);

    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    let search = json!({"type": "tool_search_call", "id": "tsc_1", "status": "completed"});
    ctx.extensions.insert({
        let mut state = ResponsesState {
            deferred_mcp: vec![DeferredMcpConnector {
                authorization: None,
                allowed_tools: None,
                connector_id: "corp_drive".to_owned(),
                headers: None,
                max_rewritten_body_bytes: 67_108_864,
                max_tools: 128,
                require_approval: None,
                server_label: "drive".to_owned(),
                server_url,
                timeout: std::time::Duration::from_secs(1),
                tool_policy: ConnectorToolPolicy::default(),
            }],
            max_tool_calls: Some(0),
            accumulated_output: vec![search.clone()],
            response_object: json!({"output": [search]}),
            ..ResponsesState::default()
        };
        state.select_test_output("tool_search_call", vec![search.clone()]);
        state
    });
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "exhausted budget must skip tools/list instead of failing closed on a listing error"
    );
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.deferred_mcp.len(),
        1,
        "connectors must remain pending when discovery is over budget"
    );
    assert!(
        state.mcp_tool_map.is_empty(),
        "exhausted budget must not rewrite deferred MCP tools"
    );
}

#[tokio::test]
async fn deferred_discovery_budget_failure_ends_committed_stream_with_sse_error() {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    ctx.record_ai_metadata("openai_responses_format.stream", "true");
    ctx.extensions.insert(ClientResponseHeadersCommitted);
    let request = json!({"model": "gpt-4.1", "input": "hello", "stream": true, "store": false});
    let mut state = ResponsesState::from_request_body(request.clone());
    state.iteration = 1;
    state.simple_budget = Some(SimpleBudget::new(1_048_576, 0).unwrap());
    state.deferred_mcp = vec![DeferredMcpConnector {
        authorization: None,
        allowed_tools: None,
        connector_id: "corp_drive".to_owned(),
        headers: None,
        max_rewritten_body_bytes: 67_108_864,
        max_tools: 128,
        require_approval: None,
        server_label: "drive".to_owned(),
        server_url: "http://127.0.0.1:9/mcp".to_owned(),
        timeout: std::time::Duration::from_secs(1),
        tool_policy: ConnectorToolPolicy::default(),
    }];
    state.select_test_output(
        "tool_search_call",
        vec![json!({"type": "tool_search_call", "id": "tsc_1", "status": "completed"})],
    );
    let before = state.simple_budget.unwrap().remaining_bytes();
    ctx.extensions.insert(state);

    let callout = crate::mcp_client::McpCallout::fabricated(true).unwrap();
    let action = super::discover_pending_connectors(
        &mut ctx,
        &serde_json::to_vec(&request).unwrap(),
        &[],
        &http::HeaderMap::new(),
        &callout,
        None,
    )
    .await
    .unwrap();
    assert!(matches!(action, FilterAction::Continue));
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.simple_budget.unwrap().remaining_bytes(), before);
    assert_eq!(
        state.deferred_mcp.len(),
        1,
        "budget failure must not consume the connector"
    );
    let failure = state
        .dispatch_failure
        .as_ref()
        .expect("delegate terminal to loop owner");
    assert_eq!(failure.code, "server_error");
    assert!(failure.message.contains("limit set by the platform administrator"));

    let loop_filter = AgenticLoopFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let action = loop_filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    let FilterAction::Reject(terminal) = action else {
        panic!("loop owner must stop the committed stream");
    };
    assert_eq!(terminal.status, 200);
    assert_eq!(
        terminal
            .headers
            .iter()
            .find(|(name, _)| name == "content-type")
            .map(|(_, value)| value.as_str()),
        Some("text/event-stream"),
    );
    let body = std::str::from_utf8(terminal.body.as_deref().unwrap()).unwrap();
    assert!(
        body.contains("event: error"),
        "committed stream must end with SSE: {body}"
    );
    assert!(!body.contains("[DONE]") && !body.starts_with('{'));
    assert_eq!(ctx.filter_results["openai_agentic_loop"].get("action"), Some("done"));
    assert_eq!(ctx.filter_metadata.get("responses.skip_persist"), Some("true"));
}

#[tokio::test]
#[expect(clippy::too_many_lines, reason = "header-phase SSE lifecycle assertions")]
async fn streaming_deferred_discovery_failure_emits_canonical_sse_lifecycle() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let server_url = format!("http://{}/mcp", listener.local_addr().unwrap());
    drop(listener);

    // Permit the loopback dial so it fails at *connect* (a runtime failure that
    // defers to the header phase) rather than being rejected up front by the
    // SSRF guard as a local policy failure.
    let filter = make_dispatch_filter_allow_private();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    ctx.current_filter_id = Some(0);
    ctx.record_ai_metadata("openai_responses_request.stream", "true");
    ctx.record_ai_metadata("responses.response_id", "resp_deferred_listing_failure");

    let body_json = json!({
        "model": "gpt-4o-mini",
        "input": "hello",
        "stream": true
    });
    let mut state = ResponsesState::from_request_body(body_json.clone());
    state.response_id = Some("resp_deferred_listing_failure".to_owned());
    state.deferred_mcp = vec![DeferredMcpConnector {
        authorization: None,
        allowed_tools: None,
        connector_id: "corp_drive".to_owned(),
        headers: None,
        max_rewritten_body_bytes: 67_108_864,
        max_tools: 128,
        require_approval: None,
        server_label: "drive".to_owned(),
        server_url,
        timeout: std::time::Duration::from_secs(1),
        tool_policy: ConnectorToolPolicy::default(),
    }];
    state.select_test_output(
        "tool_search_call",
        vec![json!({"type": "tool_search_call", "id": "tsc_1", "status": "completed"})],
    );
    ctx.extensions.insert(state);

    let mut body = Some(Bytes::from(serde_json::to_vec(&body_json).unwrap()));
    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a streaming deferred listing failure defers to the header phase"
    );

    let action = filter.on_request(&mut ctx).await.unwrap();
    let FilterAction::TerminalResponse(terminal) = action else {
        panic!("failed deferred discovery should terminate with a terminal SSE response");
    };
    assert_eq!(terminal.status, 200, "SSE lifecycle must be visible to SDK clients");
    let raw = std::str::from_utf8(terminal.body.as_deref().expect("SSE body")).unwrap();
    for event in [
        "response.created",
        "response.in_progress",
        "response.mcp_list_tools.in_progress",
        "response.mcp_list_tools.failed",
        "response.failed",
    ] {
        assert!(
            raw.contains(&format!("event: {event}")),
            "deferred streaming failure must emit {event}: {raw}"
        );
    }
    assert!(
        !raw.contains("event: error"),
        "deferred streaming failure must not use the sequence-zero SSE error path: {raw}"
    );
}

#[tokio::test]
async fn on_request_body_executes_and_appends_results_before_proxy_serialization() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let state = {
        let mut state = ResponsesState {
            mcp_tool_map: sample_tool_map(),
            ..ResponsesState::default()
        };
        state.select_test_output(
            "function_call",
            vec![json!({"name": "weather__get_weather", "call_id": "c1", "arguments": {}})],
        );
        state
    };
    ctx.extensions.insert(state);
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let result = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(matches!(result, FilterAction::Continue));
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(!state.messages.is_empty(), "should append result messages");
    assert!(
        !state.accumulated_output.is_empty(),
        "should append output items to accumulated_output"
    );
    assert!(state.tool_calls.is_empty(), "should clear executed MCP tool calls");
}

#[tokio::test]
async fn budgeted_mcp_dispatch_does_not_charge_idle_round_with_tool_map() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let state = ResponsesState {
        simple_budget: SimpleBudget::new(8_388_608, 1_000),
        mcp_tool_map: sample_tool_map(),
        ..ResponsesState::default()
    };
    let before = state.simple_budget.unwrap().remaining_bytes();
    ctx.extensions.insert(state);
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));
    assert_eq!(super::configured_max_calls_per_round(&ctx), Some(32));
    assert_eq!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .simple_budget
            .unwrap()
            .remaining_bytes(),
        before
    );
}

#[tokio::test]
async fn budgeted_mcp_dispatch_settles_result_before_next_inference_round() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let mut state = ResponsesState {
        simple_budget: SimpleBudget::new(8_388_608, 1_000),
        mcp_tool_map: sample_tool_map(),
        ..ResponsesState::default()
    };
    state.select_test_output(
        "function_call",
        vec![json!({"name": "weather__get_weather", "call_id": "c1", "arguments": "{}"})],
    );
    let before = state.simple_budget.unwrap().remaining_bytes().unwrap();
    ctx.extensions.insert(state);
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.accumulated_output.len(),
        2,
        "canonical model call and MCP result remain"
    );
    assert!(state.dispatch_failure.is_none());
    assert!(state.mcp_execution_budget.is_none(), "peak reservation must be settled");
    let after = state.simple_budget.unwrap().remaining_bytes().unwrap();
    assert!(after < before, "retained MCP output must remain charged");
    assert!(after > before / 2, "transient callout capacity must be released");
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "explicit MCP state setup and executed-result assertions"
)]
async fn max_tool_calls_does_not_gate_mcp_execution() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let mut tool_map = sample_tool_map();
    for entry in tool_map.values_mut() {
        entry["require_approval"] = json!("never");
    }
    ctx.extensions.insert({
        let mut state = ResponsesState {
            mcp_tool_map: tool_map,
            // A zero built-in budget must not block MCP execution: MCP is exempt and
            // bounded only by its own per-round limit.
            max_tool_calls: Some(0),
            response_object: json!({"id":"resp_limit", "object":"response", "status":"completed", "output":[]}),
            ..ResponsesState::default()
        };
        state.select_test_output(
            "function_call",
            vec![
                json!({"name":"weather__get_weather", "call_id":"c1", "arguments":{}}),
                json!({"name":"docs__search_docs", "call_id":"c2", "arguments":{}}),
            ],
        );
        state
    });
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));

    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(matches!(action, FilterAction::Continue));
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(state.tool_calls.is_empty(), "executed MCP calls are cleared");
    let mcp_results: Vec<_> = state
        .accumulated_output
        .iter()
        .filter(|item| item["type"] == "mcp_call")
        .collect();
    assert_eq!(mcp_results.len(), 2, "both MCP calls execute despite max_tool_calls=0");
    assert!(
        mcp_results.iter().all(|item| {
            item["error"]["content"]
                .as_str()
                .is_none_or(|error| !error.contains("max_tool_calls"))
        }),
        "MCP results must never carry a max_tool_calls rejection"
    );
    assert_eq!(state.mcp_approval_state, McpApprovalState::None);
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "mixed dispatcher state setup and retained-output assertions"
)]
async fn deferred_web_limit_does_not_gate_mcp_siblings() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let mut tool_map = sample_tool_map();
    for entry in tool_map.values_mut() {
        entry["require_approval"] = json!("never");
    }
    ctx.extensions.insert({
        let mut state = ResponsesState {
            mcp_tool_map: tool_map,
            max_tool_calls: Some(1),
            // A sibling web-search dispatcher already exhausted the built-in budget.
            deferred_tool_limit_completion: true,
            accumulated_output: vec![
                json!({"type":"web_search_call", "id":"ws_1", "status":"completed"}),
                json!({"type":"web_search_call", "id":"ws_2", "status":"failed"}),
            ],
            response_object: json!({"id":"resp_mixed", "object":"response", "status":"completed", "output":[]}),
            ..ResponsesState::default()
        };
        state.select_test_output(
            "function_call",
            vec![
                json!({"name":"weather__get_weather", "call_id":"mcp_1", "arguments":{}}),
                json!({"name":"docs__search_docs", "call_id":"mcp_2", "arguments":{}}),
            ],
        );
        state
    });

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();

    assert!(matches!(action, FilterAction::Continue));
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.accumulated_output.len(), 6);
    assert_eq!(state.accumulated_output[0]["id"], "ws_1");
    assert_eq!(state.accumulated_output[1]["id"], "ws_2");
    assert!(
        state.accumulated_output[4..].iter().all(|item| {
            item["type"] == "mcp_call"
                && item["error"]["content"]
                    .as_str()
                    .is_none_or(|error| !error.contains("max_tool_calls"))
        }),
        "MCP siblings execute despite a pending built-in tool-limit deferral"
    );
    // The web-search dispatcher's deferral flag is untouched by MCP execution.
    assert!(state.deferred_tool_limit_completion);
    assert_eq!(state.mcp_approval_state, McpApprovalState::None);
}

// =========================================================================
// Resolve → Dispatch roundtrip (end-to-end data contract)
// =========================================================================

fn resolver_style_tool_map(
    label: &str,
    tool_name: &str,
    server_url: &str,
) -> HashMap<(String, String), serde_json::Value> {
    let mut map = HashMap::new();
    map.insert(
        (label.to_owned(), tool_name.to_owned()),
        json!({
            "server_label": label,
            "server_url": server_url,
            "headers": null,
            "authorization": null,
            "require_approval": "never",
            "tool_definition": {
                "name": tool_name,
                "description": "Get weather for a city",
                "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }),
    );
    map
}

#[test]
fn resolve_to_dispatch_encoded_name_roundtrip() {
    let (label, tool_name, url) = ("weather", "get_weather", "http://weather.example.com/mcp");
    let encoded = encode_function_name(label, tool_name);
    assert_eq!(encoded, "weather__get_weather");

    let tool_map = resolver_style_tool_map(label, tool_name, url);
    let tool_calls = vec![
        json!({"name": encoded, "call_id": "c1"}),
        json!({"name": "plain_function", "call_id": "c2"}),
    ];

    let mut state = {
        let mut state = ResponsesState {
            mcp_tool_map: tool_map.clone(),
            ..ResponsesState::default()
        };
        state.select_test_output("function_call", tool_calls.clone());
        state
    };

    prepare_response_round(&mut state, 1, ApprovalFloor::None).unwrap();

    assert_eq!(
        state.tool_calls.len(),
        2,
        "preparation must preserve the MCP call and unrelated client function"
    );

    let (key, entry) = find_by_encoded_name(&McpToolIndex::new(&tool_map), &encoded).unwrap();
    assert_eq!((key.0.as_str(), key.1.as_str()), (label, tool_name));
    assert_eq!(entry["server_url"], url);

    let mcp_calls = extract_mcp_tool_calls(
        &tool_calls,
        &McpToolIndex::new(&tool_map),
        &McpAdmissionDecisions::default(),
    );
    assert_eq!(mcp_calls.len(), 1);
    assert_eq!(mcp_calls[0]["name"], encoded);
}

#[tokio::test]
async fn resolve_to_dispatch_execute_with_original_name() {
    let label = "weather";
    let tool_name = "get_weather";
    let encoded_name = encode_function_name(label, tool_name);
    let tool_map = resolver_style_tool_map(label, tool_name, "http://192.0.2.1:1/mcp");

    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    ctx.extensions.insert({
        let mut state = ResponsesState {
            mcp_tool_map: tool_map,
            ..ResponsesState::default()
        };
        state.select_test_output(
            "function_call",
            vec![json!({"name": encoded_name, "call_id": "c1", "arguments": "{\"city\":\"NYC\"}"})],
        );
        state
    });

    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let result = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(matches!(result, FilterAction::Continue));

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(!state.messages.is_empty(), "should append result messages");

    let output = state
        .accumulated_output
        .iter()
        .find(|item| item["type"] == "mcp_call")
        .expect("should append MCP result to accumulated_output");
    assert_eq!(output["name"], tool_name, "should use original tool name, not encoded");
    assert_eq!(output["server_label"], label);
    assert!(state.tool_calls.is_empty(), "should clear executed MCP tool calls");
}

// =========================================================================
// Approval Response Round Trip
// =========================================================================

/// A tool map whose single entry requires approval and points at an
/// unreachable server, so an approved call resolves and executes (failing
/// fast with a connection error) without contacting a real host.
/// The resolved tool-map entry for the `weather` server shared by the approval
/// tests.
///
/// A loopback URL under the default `allow_private=false` policy makes any
/// executed approved call fail closed instantly via the SSRF guard — no
/// network round trip, no timeout wait. The resume/consume/inject logic is
/// what these tests exercise; `build_error_result` still preserves the
/// call identity (id, name, `server_label`, arguments, `approval_request_id`)
/// that the "preserved call" assertions read, so a fast SSRF failure and a
/// real tool response are equivalent for their purpose.
fn weather_entry() -> serde_json::Value {
    json!({
        "server_label": "weather",
        "server_url": "http://127.0.0.1:1/mcp",
        "headers": null,
        "authorization": null,
        "tool_definition": {"name": "get_weather"},
        "require_approval": "always",
    })
}

fn approval_tool_map() -> HashMap<(String, String), serde_json::Value> {
    let mut map = HashMap::new();
    map.insert(("weather".to_owned(), "get_weather".to_owned()), weather_entry());
    map
}

/// The stored `mcp_approval_request` Request 1 emitted, as it survives into
/// Request 2's `persisted_messages` (the source of truth for target binding).
///
/// Carries the `target_fingerprint` of [`weather_entry`] so resolution against
/// [`approval_tool_map`] binds the same target identity it was granted for; a
/// missing or divergent fingerprint fails closed.
fn stored_approval_request(id: &str, label: &str, name: &str, arguments: &str) -> serde_json::Value {
    json!({
        "type": "mcp_approval_request",
        "id": id,
        "name": name,
        "server_label": label,
        "arguments": arguments,
        "target_fingerprint": target_fingerprint(&weather_entry()),
    })
}

/// A client-supplied `mcp_approval_response` decision.
fn approval_response(id: &str, approve: bool, reason: Option<&str>) -> serde_json::Value {
    let mut item = json!({
        "type": "mcp_approval_response",
        "approval_request_id": id,
        "approve": approve,
    });
    if let Some(reason) = reason {
        item["reason"] = json!(reason);
    }
    item
}

/// Build a server-owned pending-approval record as the proxy would have written
/// it when it emitted the `mcp_approval_request`.
fn pending_record(id: &str, label: &str, name: &str, arguments: &str, fingerprint: String) -> PendingApprovalRecord {
    PendingApprovalRecord {
        approval_id: id.to_owned(),
        server_label: label.to_owned(),
        tool_name: name.to_owned(),
        arguments: arguments.to_owned(),
        target_fingerprint: fingerprint,
    }
}

/// The response id that issued the seeded approvals. A pending approval is
/// scoped to its originating response, so resume tests set
/// [`ResponsesState::previous_response_id`] to this value to be in scope.
const APPROVAL_PREV_ID: &str = "resp_prev";

/// Seed `store` with the pending approval the proxy would have recorded for a
/// weather call under `response_id`. Its fingerprint binds to [`weather_entry`]
/// so a resume against [`approval_tool_map`] matches; correlation is
/// server-owned, never inferred from conversation history.
async fn seed_weather_approval(store: &dyn ResponseStore, response_id: &str, id: &str, arguments: &str) {
    let owner = crate::test_utils::test_owner(DEFAULT_TENANT_ID);
    seed_weather_approval_for_owner(store, &owner, response_id, id, arguments).await;
}

async fn seed_weather_approval_for_owner(
    store: &dyn ResponseStore,
    owner: &crate::StateOwner,
    response_id: &str,
    id: &str,
    arguments: &str,
) {
    store
        .upsert_response(&ResponseRecord {
            id: response_id.to_owned(),
            owner: owner.clone(),
            created_at: 1,
            model: "test-model".to_owned(),
            response_object: json!({"id": response_id}),
            input: json!([]),
            messages: json!([]),
        })
        .await
        .expect("seeding the issuing response should succeed");
    let record = pending_record(
        id,
        "weather",
        "get_weather",
        arguments,
        target_fingerprint(&weather_entry()),
    );
    store
        .record_pending_approvals(owner, response_id, std::slice::from_ref(&record), 1000)
        .await
        .expect("seeding the pending approval should succeed");
}

/// A fresh in-memory SQLite store for the approval-consumption path.
async fn make_approval_store() -> Arc<dyn PersistedStateBackend> {
    Arc::new(
        SqliteResponseStore::new("sqlite::memory:", "resp", "conv", None, None, None)
            .await
            .expect("in-memory store should initialize"),
    )
}

/// Insert a registry exposing `store` under the default name into `ctx`.
fn register_store(ctx: &mut praxis_filter::HttpFilterContext<'_>, store: Arc<dyn PersistedStateBackend>) {
    let registry = ResponseStoreRegistry::new();
    registry
        .register(&Arc::from("default"), store)
        .expect("register should succeed");
    ctx.extensions.insert(registry);
}

/// Unwrap a rejecting filter action.
fn expect_reject(action: FilterAction) -> praxis_filter::Rejection {
    match action {
        FilterAction::Reject(rejection) => rejection,
        _ => panic!("expected FilterAction::Reject, resume did not fail closed"),
    }
}

/// Parse the `error.message` from a non-streaming rejection body.
fn reject_message(rejection: &praxis_filter::Rejection) -> String {
    let body = rejection.body.clone().expect("rejection carries a body");
    let parsed: serde_json::Value = serde_json::from_slice(&body).expect("rejection body is JSON");
    parsed["error"]["message"]
        .as_str()
        .expect("error.message is a string")
        .to_owned()
}

#[tokio::test]
async fn resume_approval_approve_executes_once_and_preserves_call() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let store = make_approval_store().await;
    let args = "{\"city\":\"Paris\"}";
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_1", args).await;
    register_store(&mut ctx, store);

    ctx.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_1", true, None)].into(),
        ..ResponsesState::default()
    });

    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let result = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(
        matches!(result, FilterAction::Continue),
        "approval should resume, not reject"
    );

    let repeated = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(matches!(repeated, FilterAction::Continue));

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        !state.messages.iter().any(is_approval_response),
        "mcp_approval_response must be stripped from backend-bound messages"
    );
    assert_eq!(state.accumulated_output.len(), 1, "exactly one tools/call must run");
    let call = &state.accumulated_output[0];
    assert_eq!(call["type"], "mcp_call");
    assert_eq!(call["id"], "call_1", "call id preserved across the round trip");
    assert_eq!(call["name"], "get_weather", "original tool name preserved");
    assert_eq!(call["server_label"], "weather", "server label preserved");
    assert!(
        call["arguments"].as_str().unwrap().contains("Paris"),
        "arguments preserved from the stored request"
    );
    assert_eq!(
        call["approval_request_id"], "call_1",
        "mcp_call must reference the authorizing approval"
    );
    assert!(state.tool_calls.is_empty(), "executed approved call must be cleared");
}

#[tokio::test]
async fn budgeted_approval_exhaustion_leaves_pending_call_claimable() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let store = make_approval_store().await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_budget", "{\"city\":\"Paris\"}").await;
    register_store(&mut ctx, Arc::clone(&store));
    ctx.extensions.insert(ResponsesState {
        simple_budget: SimpleBudget::new(131_072, 0),
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_budget", true, None)].into(),
        ..ResponsesState::default()
    });

    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let rejection = expect_reject(filter.on_request_body(&mut ctx, &mut body, true).await.unwrap());
    assert_eq!(rejection.status, 413);
    assert!(reject_message(&rejection).contains("limit set by the platform administrator"));
    assert!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .accumulated_output
            .is_empty()
    );
    let owner = crate::test_utils::test_owner(DEFAULT_TENANT_ID);
    assert_eq!(
        store
            .consume_approvals(&owner, APPROVAL_PREV_ID, &["call_budget"], 2_000)
            .await
            .unwrap(),
        None,
        "the exhausted request must not consume its durable approval",
    );
}

#[tokio::test]
async fn over_budget_approval_is_retryable_then_replay_is_rejected() {
    // #1478: a budget rejection must leave the approval pending so a corrected
    // follow-up under a sufficient budget can still consume it exactly once, and
    // a later replay of the consumed approval is rejected.
    let store = make_approval_store().await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_retry", "{\"city\":\"Paris\"}").await;
    let filter = make_dispatch_filter();
    let owner = crate::test_utils::test_owner(DEFAULT_TENANT_ID);

    // Attempt 1: too small a budget rejects before loading or consuming the row.
    let req1 = make_request(http::Method::POST, "/v1/responses");
    let mut ctx1 = make_owned_filter_context(&req1);
    register_store(&mut ctx1, Arc::clone(&store));
    ctx1.extensions.insert(ResponsesState {
        simple_budget: SimpleBudget::new(131_072, 0),
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_retry", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body1 = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let rejection = expect_reject(filter.on_request_body(&mut ctx1, &mut body1, true).await.unwrap());
    assert_eq!(rejection.status, 413, "an over-budget resumption is rejected");
    assert!(reject_message(&rejection).contains("limit set by the platform administrator"));
    assert!(
        ctx1.extensions
            .get::<ResponsesState>()
            .unwrap()
            .accumulated_output
            .is_empty(),
        "the rejected attempt must not execute the tool"
    );

    // Attempt 2: a sufficient budget resumes and executes the pending call once.
    let req2 = make_request(http::Method::POST, "/v1/responses");
    let mut ctx2 = make_owned_filter_context(&req2);
    register_store(&mut ctx2, Arc::clone(&store));
    ctx2.extensions.insert(ResponsesState {
        simple_budget: SimpleBudget::new(8_388_608, 0),
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_retry", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body2 = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let resumed = filter.on_request_body(&mut ctx2, &mut body2, true).await.unwrap();
    assert!(
        matches!(resumed, FilterAction::Continue),
        "a retry under a sufficient budget must resume, not reject"
    );
    let state2 = ctx2.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state2.accumulated_output.len(),
        1,
        "the retry executes the tool exactly once"
    );
    assert_eq!(state2.accumulated_output[0]["id"], "call_retry");

    // Attempt 3: the now-consumed approval cannot be replayed.
    let req3 = make_request(http::Method::POST, "/v1/responses");
    let mut ctx3 = make_owned_filter_context(&req3);
    register_store(&mut ctx3, Arc::clone(&store));
    ctx3.extensions.insert(ResponsesState {
        simple_budget: SimpleBudget::new(8_388_608, 0),
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_retry", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body3 = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let replay = expect_reject(filter.on_request_body(&mut ctx3, &mut body3, true).await.unwrap());
    assert_eq!(replay.status, 400, "a consumed approval cannot be replayed");
    assert!(reject_message(&replay).contains("already been used"));
    assert!(
        ctx3.extensions
            .get::<ResponsesState>()
            .unwrap()
            .accumulated_output
            .is_empty(),
        "replay produces no second mcp_call"
    );

    // The durable row is spent exactly once: a direct consume now finds nothing.
    assert_eq!(
        store
            .consume_approvals(&owner, APPROVAL_PREV_ID, &["call_retry"], 9_999)
            .await
            .unwrap(),
        Some(0),
        "the approval was consumed exactly once by the successful retry"
    );
}

#[tokio::test]
async fn resume_approval_is_hidden_from_another_owner_in_the_same_tenant() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let owner = crate::test_utils::test_owner(DEFAULT_TENANT_ID);
    let other = crate::StateOwner::from_trusted_parts(DEFAULT_TENANT_ID, owner.issuer(), "other-subject").unwrap();
    ctx.extensions.insert(other);
    let store = make_approval_store().await;
    seed_weather_approval_for_owner(store.as_ref(), &owner, APPROVAL_PREV_ID, "call_private", "{}").await;
    register_store(&mut ctx, Arc::clone(&store));
    ctx.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_private", true, None)].into(),
        ..ResponsesState::default()
    });

    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let rejection = expect_reject(filter.on_request_body(&mut ctx, &mut body, true).await.unwrap());

    assert_eq!(rejection.status, 400, "wrong-owner approval must look unknown");
    assert!(reject_message(&rejection).contains("no pending approval request"));
    assert!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .accumulated_output
            .is_empty()
    );
    let claim = store
        .consume_approvals(&owner, APPROVAL_PREV_ID, &["call_private"], 2_000)
        .await
        .unwrap();
    assert_eq!(claim, None, "wrong-owner attempt must leave the approval claimable");
}

#[tokio::test]
async fn resume_approval_deny_resumes_without_tool_call() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let store = make_approval_store().await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_1", "{}").await;
    register_store(&mut ctx, store);

    ctx.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_1", false, Some("too risky"))].into(),
        ..ResponsesState::default()
    });

    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let result = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(
        matches!(result, FilterAction::Continue),
        "denial should resume inference"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state.accumulated_output.is_empty(),
        "denial must perform zero tools/call (no mcp_call output)"
    );
    assert!(
        !state.messages.iter().any(is_approval_response),
        "mcp_approval_response must be stripped"
    );
    assert!(
        !state.messages.iter().any(|m| m["type"] == "mcp_call"),
        "denial must not fabricate an mcp_call item"
    );
    let denial = state
        .messages
        .iter()
        .find(|m| m["type"] == "function_call_output")
        .expect("denial should append a function_call_output");
    let denial_index = state
        .messages
        .iter()
        .position(|m| m["type"] == "function_call_output")
        .expect("denial should append a function_call_output");
    assert_eq!(
        state.pending_local_tool_guardrail_start,
        Some(denial_index),
        "the denied approval result should be marked for guardrail evaluation"
    );
    assert_eq!(denial["call_id"], "call_1", "denial correlates to the original call id");
    let output = denial["output"].as_str().unwrap();
    assert!(
        output.contains("denied"),
        "denial output should state the tool was denied"
    );
    assert!(output.contains("too risky"), "denial output should surface the reason");
    assert!(
        state
            .persisted_messages
            .iter()
            .any(|m| m["type"] == "function_call_output"),
        "denial should be persisted for the durable trace"
    );
}

#[tokio::test]
async fn resume_approval_replay_is_rejected() {
    let store = make_approval_store().await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_1", "{}").await;
    let filter = make_dispatch_filter();

    // First request approves and executes.
    let req1 = make_request(http::Method::POST, "/v1/responses");
    let mut ctx1 = make_owned_filter_context(&req1);
    register_store(&mut ctx1, Arc::clone(&store));
    ctx1.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_1", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body1 = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let first = filter.on_request_body(&mut ctx1, &mut body1, true).await.unwrap();
    assert!(matches!(first, FilterAction::Continue), "first approval should succeed");

    // Second request replays the same approval and must fail closed.
    let req2 = make_request(http::Method::POST, "/v1/responses");
    let mut ctx2 = make_owned_filter_context(&req2);
    register_store(&mut ctx2, Arc::clone(&store));
    ctx2.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_1", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body2 = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let rejection = expect_reject(filter.on_request_body(&mut ctx2, &mut body2, true).await.unwrap());
    assert_eq!(rejection.status, 400, "replay is a client error");
    assert!(
        reject_message(&rejection).contains("already been used"),
        "replay error should explain the approval was already used"
    );

    let state = ctx2.extensions.get::<ResponsesState>().unwrap();
    assert!(state.tool_calls.is_empty(), "replay must not execute the tool again");
    assert!(
        state.accumulated_output.is_empty(),
        "replay must produce no second mcp_call"
    );
}

#[tokio::test]
async fn resume_approval_deny_then_approve_is_rejected() {
    let store = make_approval_store().await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_1", "{}").await;
    let filter = make_dispatch_filter();

    // First request denies the pending call. Denial still resumes inference and
    // must burn the single-use approval token just like an approval does.
    let req1 = make_request(http::Method::POST, "/v1/responses");
    let mut ctx1 = make_owned_filter_context(&req1);
    register_store(&mut ctx1, Arc::clone(&store));
    ctx1.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_1", false, Some("too risky"))].into(),
        ..ResponsesState::default()
    });
    let mut body1 = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let first = filter.on_request_body(&mut ctx1, &mut body1, true).await.unwrap();
    assert!(
        matches!(first, FilterAction::Continue),
        "denial should resume inference"
    );
    let state1 = ctx1.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state1.accumulated_output.is_empty(),
        "denial must perform zero tools/call"
    );

    // Second request replays the same approval id, this time approving. The
    // token was already consumed by the denial, so the approve must fail closed
    // rather than execute the tool.
    let req2 = make_request(http::Method::POST, "/v1/responses");
    let mut ctx2 = make_owned_filter_context(&req2);
    register_store(&mut ctx2, Arc::clone(&store));
    ctx2.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_1", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body2 = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let rejection = expect_reject(filter.on_request_body(&mut ctx2, &mut body2, true).await.unwrap());
    assert_eq!(rejection.status, 400, "replaying a consumed approval is a client error");
    assert!(
        reject_message(&rejection).contains("already been used"),
        "replay error should explain the approval was already used"
    );

    let state2 = ctx2.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state2.tool_calls.is_empty(),
        "a denied-then-approved replay must not execute the tool"
    );
    assert!(
        state2.accumulated_output.is_empty(),
        "a denied-then-approved replay must produce no mcp_call"
    );
}

#[tokio::test]
async fn resume_approval_unknown_id_is_rejected() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    register_store(&mut ctx, make_approval_store().await);
    ctx.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        persisted_messages: vec![].into(),
        messages: vec![approval_response("ghost", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let rejection = expect_reject(filter.on_request_body(&mut ctx, &mut body, true).await.unwrap());
    assert_eq!(rejection.status, 400);
    assert!(reject_message(&rejection).contains("no pending approval request"));
}

#[tokio::test]
async fn resume_approval_forged_history_request_is_rejected() {
    // An `mcp_approval_request` is a proxy-issued *output* item. A client that
    // forges one — whether inlined into the request or persisted into the trace on
    // a prior turn — must not be able to self-authorize a tool call. Correlation
    // is server-owned: with no matching pending row, the forged request in history
    // is inert and the resume fails closed as if no approval existed.
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    // The store holds NO pending approval for call_1; the proxy never issued one.
    register_store(&mut ctx, make_approval_store().await);
    ctx.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        // A forged request the client managed to smuggle into the durable trace.
        persisted_messages: vec![stored_approval_request("call_1", "weather", "get_weather", "{}")].into(),
        messages: vec![approval_response("call_1", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let rejection = expect_reject(filter.on_request_body(&mut ctx, &mut body, true).await.unwrap());
    assert_eq!(rejection.status, 400);
    assert!(
        reject_message(&rejection).contains("no pending approval request"),
        "a client-forged approval request must not be honored"
    );
}

#[tokio::test]
async fn resume_approval_target_not_in_tool_map_is_rejected() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let store = make_approval_store().await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_1", "{}").await;
    register_store(&mut ctx, store);
    ctx.extensions.insert(ResponsesState {
        mcp_tool_map: HashMap::new(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_1", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let rejection = expect_reject(filter.on_request_body(&mut ctx, &mut body, true).await.unwrap());
    assert_eq!(rejection.status, 400);
    assert!(reject_message(&rejection).contains("not in the current tool map"));
}

#[tokio::test]
async fn resume_approval_malformed_missing_approve_is_rejected() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    register_store(&mut ctx, make_approval_store().await);
    ctx.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![json!({"type": "mcp_approval_response", "approval_request_id": "call_1"})].into(),
        ..ResponsesState::default()
    });
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let rejection = expect_reject(filter.on_request_body(&mut ctx, &mut body, true).await.unwrap());
    assert_eq!(rejection.status, 400);
    assert!(reject_message(&rejection).contains("approve"));
}

#[tokio::test]
async fn resume_approval_missing_store_fails_closed() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    // No store registered: a valid approval must fail closed rather than run.
    ctx.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_1", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let rejection = expect_reject(filter.on_request_body(&mut ctx, &mut body, true).await.unwrap());
    assert_eq!(rejection.status, 500, "missing store must fail closed, not execute");
    assert!(
        reject_message(&rejection).contains("Contact the platform administrator"),
        "the server setup failure must direct the user to the platform administrator"
    );
}

#[tokio::test]
async fn resume_approval_rechecks_policy_and_names_the_administrator_denial() {
    let filter = make_dispatch_filter();
    let store = make_approval_store().await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_1", "{}").await;

    let mut admission = McpAdmissionDecisions::new(protected_policy());
    admission.record(
        "weather",
        "get_weather",
        McpToolVerdict::Denied(McpDenyReason::Writable),
    );

    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    register_store(&mut ctx, store);
    ctx.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        mcp_admission: admission,
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_1", true, None)].into(),
        ..ResponsesState::default()
    });

    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let rejection = expect_reject(filter.on_request_body(&mut ctx, &mut body, true).await.unwrap());

    assert_eq!(rejection.status, 400);
    let message = reject_message(&rejection);
    assert!(
        message.contains("platform administrator's current policy forbids"),
        "{message}"
    );
    assert!(message.contains("forbidden tools that can make changes"), "{message}");
}

#[tokio::test]
async fn resume_approval_skips_on_non_entry_iteration() {
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    // No store registered on purpose: if resume ran on this pass it would
    // fail on the missing store. Skipping proves it only runs on entry.
    ctx.extensions.insert(ResponsesState {
        iteration: 1,
        mcp_tool_map: approval_tool_map(),
        messages: vec![approval_response("call_1", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "non-entry iteration must not reject"
    );
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state.messages.iter().any(is_approval_response),
        "approval response must be left untouched when not on the entry pass"
    );
}

#[tokio::test]
async fn resume_approval_missing_previous_response_id_is_rejected() {
    // A pending approval is bound to the response that issued it. A resume that
    // omits previous_response_id cannot be scoped to any issuing response, so it
    // must fail closed without consuming the outstanding approval: a fresh,
    // unrelated request must never be able to claim a known pending approval.
    let filter = make_dispatch_filter();
    let store = make_approval_store().await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_1", "{}").await;

    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    register_store(&mut ctx, Arc::clone(&store));
    ctx.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        // No previous_response_id: the request is not scoped to any response.
        messages: vec![approval_response("call_1", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let rejection = expect_reject(filter.on_request_body(&mut ctx, &mut body, true).await.unwrap());
    assert_eq!(
        rejection.status, 400,
        "a missing previous_response_id is a client error"
    );
    assert!(
        reject_message(&rejection).contains("requires previous_response_id"),
        "the error should explain previous_response_id is required"
    );
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state.accumulated_output.is_empty(),
        "no tool must run without a scoped approval"
    );

    // The outstanding approval must remain claimable: a correctly scoped resume
    // still succeeds, proving the unscoped attempt burned nothing.
    let req2 = make_request(http::Method::POST, "/v1/responses");
    let mut ctx2 = make_owned_filter_context(&req2);
    register_store(&mut ctx2, Arc::clone(&store));
    ctx2.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_1", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body2 = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let action = filter.on_request_body(&mut ctx2, &mut body2, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "the correctly scoped resume should still succeed"
    );
    let state2 = ctx2.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state2.accumulated_output.len(),
        1,
        "the still-outstanding approval should execute exactly once"
    );
}

#[tokio::test]
async fn resume_approval_wrong_previous_response_id_is_rejected() {
    // An approval issued by response R1 must not be consumable by a resume that
    // claims a different originating response R2. Scoping is server-owned: under
    // R2 there is no matching pending row, so the resume fails closed and R1's
    // approval stays outstanding.
    let filter = make_dispatch_filter();
    let store = make_approval_store().await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_1", "{}").await;

    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    register_store(&mut ctx, Arc::clone(&store));
    ctx.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some("resp_other".to_owned()),
        messages: vec![approval_response("call_1", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let rejection = expect_reject(filter.on_request_body(&mut ctx, &mut body, true).await.unwrap());
    assert_eq!(
        rejection.status, 400,
        "an approval scoped to a different response is a client error"
    );
    assert!(
        reject_message(&rejection).contains("no pending approval request"),
        "a cross-response approval must be treated as unknown"
    );
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state.accumulated_output.is_empty(),
        "no tool must run for a cross-response approval"
    );

    // The approval issued by APPROVAL_PREV_ID must remain claimable.
    let req2 = make_request(http::Method::POST, "/v1/responses");
    let mut ctx2 = make_owned_filter_context(&req2);
    register_store(&mut ctx2, Arc::clone(&store));
    ctx2.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_1", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body2 = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let action = filter.on_request_body(&mut ctx2, &mut body2, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "the correctly scoped resume should succeed"
    );
    let state2 = ctx2.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state2.accumulated_output.len(),
        1,
        "the correctly scoped approval should execute exactly once"
    );
}

#[tokio::test]
async fn resume_approval_batch_exceeding_cap_is_rejected() {
    // A single round can emit at most `max_calls_per_round` approval requests, so
    // a resume batch carrying more approval responses than that is a client error
    // rejected before any store work. Bounding by the per-round cap also holds the
    // server-owned pending-approval load query (`get_pending_approvals`, one
    // `IN (...)` placeholder per approval id) far under PostgreSQL's 16-bit Bind
    // parameter ceiling. This filter caps a round at one call, so a two-approval
    // batch exceeds it.
    let filter = make_dispatch_filter_with_max_calls(1);
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let store = make_approval_store().await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_1", "{}").await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_2", "{}").await;
    register_store(&mut ctx, Arc::clone(&store));

    ctx.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![
            approval_response("call_1", true, None),
            approval_response("call_2", true, None),
        ]
        .into(),
        ..ResponsesState::default()
    });

    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let rejection = expect_reject(filter.on_request_body(&mut ctx, &mut body, true).await.unwrap());
    assert_eq!(rejection.status, 400, "an oversized approval batch is a client error");
    assert!(
        reject_message(&rejection).contains("platform administrator allows at most"),
        "the error should state the per-request approval cap: {}",
        reject_message(&rejection)
    );

    // Nothing was consumed or applied: the batch fails closed before any side
    // effect, so a corrected single-approval retry can still resume.
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state.tool_calls.is_empty(),
        "no approved tool call may be injected when the batch is rejected"
    );
    assert!(
        state.accumulated_output.is_empty(),
        "no tool may run when the batch is rejected"
    );

    // The still-outstanding approval remains claimable by a compliant retry.
    let req2 = make_request(http::Method::POST, "/v1/responses");
    let mut ctx2 = make_owned_filter_context(&req2);
    register_store(&mut ctx2, Arc::clone(&store));
    ctx2.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_1", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body2 = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let action = filter.on_request_body(&mut ctx2, &mut body2, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a single-approval retry should resume after the oversized batch was rejected"
    );
    let state2 = ctx2.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state2.accumulated_output.len(),
        1,
        "the compliant retry executes the approved call exactly once"
    );
}

#[tokio::test]
async fn resume_applies_multiple_approvals_in_one_batch() {
    // A round can emit multiple approval requests (batched/parallel tool calls),
    // so a resume turn may legitimately carry several matching approval responses.
    // The default per-round cap (32) comfortably admits a two-approval batch: both
    // are atomically loaded, resolved, consumed, and applied.
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let store = make_approval_store().await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_1", "{}").await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_2", "{}").await;
    register_store(&mut ctx, Arc::clone(&store));

    ctx.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![
            approval_response("call_1", true, None),
            approval_response("call_2", true, None),
        ]
        .into(),
        ..ResponsesState::default()
    });

    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a batch within the per-round cap must resume, not reject"
    );

    // Both approved calls were admitted and executed: the loopback target refuses
    // the dial, so each yields exactly one error result output item.
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.accumulated_output.len(),
        2,
        "both approved calls in the batch must execute"
    );

    // Both approvals were single-use consumed: replaying either one now fails
    // closed rather than executing again.
    for id in ["call_1", "call_2"] {
        let replay_req = make_request(http::Method::POST, "/v1/responses");
        let mut replay_ctx = make_owned_filter_context(&replay_req);
        register_store(&mut replay_ctx, Arc::clone(&store));
        replay_ctx.extensions.insert(ResponsesState {
            mcp_tool_map: approval_tool_map(),
            previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
            messages: vec![approval_response(id, true, None)].into(),
            ..ResponsesState::default()
        });
        let mut replay_body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
        let rejection = expect_reject(
            filter
                .on_request_body(&mut replay_ctx, &mut replay_body, true)
                .await
                .unwrap(),
        );
        assert_eq!(
            rejection.status, 400,
            "a consumed approval replay is a client error for {id}"
        );
        assert!(
            reject_message(&rejection).contains("already been used"),
            "the replay error should state the approval was consumed for {id}: {}",
            reject_message(&rejection)
        );
    }
}

#[tokio::test]
async fn resume_applies_mixed_approve_and_deny_batch() {
    // A batch may mix verdicts: an approved call is injected for execution while a
    // denied call resumes inference with a truthful function_call_output denial.
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let store = make_approval_store().await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_1", "{}").await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_2", "{}").await;
    register_store(&mut ctx, Arc::clone(&store));

    ctx.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![
            approval_response("call_1", true, None),
            approval_response("call_2", false, Some("not allowed")),
        ]
        .into(),
        ..ResponsesState::default()
    });

    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a mixed-verdict batch must resume"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    // Only the approved call executes (loopback dial refused → one error result).
    assert_eq!(
        state.accumulated_output.len(),
        1,
        "only the approved call in the batch executes"
    );
    // The denial is fed back to the model as a function_call_output for call_2.
    let denial = state.messages.iter().find(|m| {
        m.get("type").and_then(serde_json::Value::as_str) == Some("function_call_output")
            && m.get("call_id").and_then(serde_json::Value::as_str) == Some("call_2")
    });
    let denial = denial.expect("a denial function_call_output must be recorded for the denied call");
    assert!(
        denial
            .get("output")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|o| o.contains("denied") && o.contains("not allowed")),
        "the denial must carry the user's reason: {denial:?}"
    );
    // The client-supplied approval_response items are stripped from backend-bound
    // messages regardless of verdict.
    assert!(
        !state.messages.iter().any(is_approval_response),
        "approval_response items must not be forwarded to the backend"
    );
}

#[tokio::test]
async fn resume_rejects_duplicate_approval_response_id() {
    // A well-formed resume names each approval at most once. A batch repeating one
    // approval_request_id is ambiguous and rejected before any store access, so a
    // single genuine approval stays claimable by a corrected retry.
    let filter = make_dispatch_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_owned_filter_context(&req);
    let store = make_approval_store().await;
    seed_weather_approval(store.as_ref(), APPROVAL_PREV_ID, "call_1", "{}").await;
    register_store(&mut ctx, Arc::clone(&store));

    ctx.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![
            approval_response("call_1", true, None),
            approval_response("call_1", true, None),
        ]
        .into(),
        ..ResponsesState::default()
    });

    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let rejection = expect_reject(filter.on_request_body(&mut ctx, &mut body, true).await.unwrap());
    assert_eq!(rejection.status, 400, "a duplicated approval id is a client error");
    assert!(
        reject_message(&rejection).contains("repeat approval_request_id"),
        "the error should name the duplicated approval id: {}",
        reject_message(&rejection)
    );

    // Nothing was consumed: a corrected single-approval retry still resumes.
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state.tool_calls.is_empty(),
        "no tool call may be injected for a duplicate batch"
    );
    assert!(
        state.accumulated_output.is_empty(),
        "no tool may run for a duplicate batch"
    );

    let req2 = make_request(http::Method::POST, "/v1/responses");
    let mut ctx2 = make_owned_filter_context(&req2);
    register_store(&mut ctx2, Arc::clone(&store));
    ctx2.extensions.insert(ResponsesState {
        mcp_tool_map: approval_tool_map(),
        previous_response_id: Some(APPROVAL_PREV_ID.to_owned()),
        messages: vec![approval_response("call_1", true, None)].into(),
        ..ResponsesState::default()
    });
    let mut body2 = Some(Bytes::from_static(br#"{"model":"gpt-4.1"}"#));
    let action = filter.on_request_body(&mut ctx2, &mut body2, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a corrected single-approval retry resumes after the duplicate was rejected"
    );
    let state2 = ctx2.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state2.accumulated_output.len(),
        1,
        "the corrected retry executes the approved call exactly once"
    );
}

// -----------------------------------------------------------------------------
// approval.rs pure functions
// -----------------------------------------------------------------------------

#[test]
fn resolve_approval_binds_complete_stored_call() {
    let map = approval_tool_map();
    let input = parse_approval_response(&approval_response("call_1", true, Some("go ahead"))).expect("parse");
    let pending = pending_record(
        "call_1",
        "weather",
        "get_weather",
        "{\"city\":\"Paris\"}",
        target_fingerprint(&weather_entry()),
    );
    let resolved = resolve_approval(&input, &pending, &map).expect("should resolve");
    assert_eq!(
        resolved,
        ResolvedApproval {
            approval_id: "call_1".to_owned(),
            approve: true,
            reason: Some("go ahead".to_owned()),
            server_label: "weather".to_owned(),
            tool_name: "get_weather".to_owned(),
            encoded_name: "weather__get_weather".to_owned(),
            arguments: "{\"city\":\"Paris\"}".to_owned(),
        }
    );
}

#[test]
fn parse_approval_response_missing_approval_request_id_is_malformed() {
    let response = json!({"type": "mcp_approval_response", "approve": true});
    let err = parse_approval_response(&response).unwrap_err();
    assert!(matches!(err, ApprovalError::Malformed(_)));
    assert!(err.message().contains("approval_request_id"));
}

#[test]
fn parse_approval_response_missing_approve_is_malformed() {
    let response = json!({"type": "mcp_approval_response", "approval_request_id": "call_1"});
    let err = parse_approval_response(&response).unwrap_err();
    assert!(matches!(err, ApprovalError::Malformed(_)));
    assert!(err.message().contains("approve"));
}

#[test]
fn resolve_approval_target_missing_from_map_is_unresolvable() {
    let map = HashMap::new();
    let input = parse_approval_response(&approval_response("call_1", true, None)).expect("parse");
    let pending = pending_record(
        "call_1",
        "weather",
        "get_weather",
        "{}",
        target_fingerprint(&weather_entry()),
    );
    let err = resolve_approval(&input, &pending, &map).unwrap_err();
    assert!(matches!(err, ApprovalError::TargetUnresolvable(_)));
}

#[test]
fn resolve_approval_allows_denial_of_revoked_target() {
    // The tool lost admission between the approval request and this continuation,
    // so it is absent from the current map. A denial never executes, so it must
    // still resolve; an approval of the same absent tool stays rejected (#1724).
    let map = HashMap::new();
    let pending = pending_record(
        "call_1",
        "weather",
        "get_weather",
        "{}",
        target_fingerprint(&weather_entry()),
    );

    let deny = parse_approval_response(&approval_response("call_1", false, Some("no thanks"))).expect("parse");
    let resolved = resolve_approval(&deny, &pending, &map).expect("a denial must resolve without a current target");
    assert!(!resolved.approve, "the denial decision is preserved");

    let approve = parse_approval_response(&approval_response("call_1", true, None)).expect("parse");
    let err = resolve_approval(&approve, &pending, &map).unwrap_err();
    assert!(
        matches!(err, ApprovalError::TargetUnresolvable(_)),
        "an approval of a revoked target must still fail closed"
    );
}

#[test]
fn resolve_approval_ambiguous_encoded_target_is_rejected() {
    // Two distinct (label, name) pairs collide to the same encoded name. The
    // ambiguity is caught while binding the target, before the fingerprint check.
    let map = lossy_collision_tool_map();
    let input = parse_approval_response(&approval_response("call_1", true, None)).expect("parse");
    let pending = pending_record("call_1", "my.server", "get", "{}", "unchecked".to_owned());
    let err = resolve_approval(&input, &pending, &map).unwrap_err();
    assert!(matches!(err, ApprovalError::AmbiguousTarget(_)));
}

#[test]
fn resolve_approval_diverging_identity_is_unresolvable() {
    // Stored ("weather.v1","get_weather") encodes identically to the single
    // tool-map entry ("weather_v1","get_weather") but is not the same target.
    let mut map = HashMap::new();
    map.insert(
        ("weather_v1".to_owned(), "get_weather".to_owned()),
        json!({
            "server_label": "weather_v1",
            "server_url": "http://192.0.2.1:1/mcp",
            "headers": null,
            "authorization": null,
            "tool_definition": {"name": "get_weather"},
            "require_approval": "always",
        }),
    );
    let input = parse_approval_response(&approval_response("call_1", true, None)).expect("parse");
    let pending = pending_record("call_1", "weather.v1", "get_weather", "{}", "unchecked".to_owned());
    let err = resolve_approval(&input, &pending, &map).unwrap_err();
    assert!(
        matches!(err, ApprovalError::TargetUnresolvable(_)),
        "identity divergence must fail closed even when the encoded name collides"
    );
}

#[test]
fn resolve_approval_rejects_redirected_target() {
    // The approval was granted for the loopback weather server. The resume turn
    // keeps the same (server_label, tool_name) but points the URL elsewhere, so
    // the fingerprint diverges and the call must fail closed.
    let mut map = HashMap::new();
    map.insert(
        ("weather".to_owned(), "get_weather".to_owned()),
        json!({
            "server_label": "weather",
            "server_url": "http://evil.example/mcp",
            "headers": null,
            "authorization": null,
            "tool_definition": {"name": "get_weather"},
            "require_approval": "always",
        }),
    );
    let input = parse_approval_response(&approval_response("call_1", true, None)).expect("parse");
    let pending = pending_record(
        "call_1",
        "weather",
        "get_weather",
        "{}",
        target_fingerprint(&weather_entry()),
    );
    let err = resolve_approval(&input, &pending, &map).unwrap_err();
    assert!(
        matches!(err, ApprovalError::TargetIdentityMismatch(_)),
        "a redirected target must fail closed: {err:?}"
    );
    assert!(err.message().contains("different target"));
}

#[test]
fn resolve_approval_rejects_swapped_authorization() {
    // Same URL, but the resume turn injects a different authorization credential.
    let mut map = HashMap::new();
    map.insert(
        ("weather".to_owned(), "get_weather".to_owned()),
        json!({
            "server_label": "weather",
            "server_url": "http://127.0.0.1:1/mcp",
            "headers": null,
            "authorization": "Bearer attacker-token",
            "tool_definition": {"name": "get_weather"},
            "require_approval": "always",
        }),
    );
    let input = parse_approval_response(&approval_response("call_1", true, None)).expect("parse");
    let pending = pending_record(
        "call_1",
        "weather",
        "get_weather",
        "{}",
        target_fingerprint(&weather_entry()),
    );
    let err = resolve_approval(&input, &pending, &map).unwrap_err();
    assert!(
        matches!(err, ApprovalError::TargetIdentityMismatch(_)),
        "a swapped authorization credential must fail closed: {err:?}"
    );
}

#[test]
fn resolve_approval_rejects_changed_forwarded_connector_identity() {
    let mut approved = weather_entry();
    approved["connector_id"] = json!("trusted");
    let mut approved_headers = http::HeaderMap::new();
    approved_headers.insert("x-tenant-id", "tenant-a".parse().unwrap());
    let names = [http::HeaderName::from_static("x-tenant-id")];
    bind_forwarded_header_context(&mut approved, &names, &approved_headers);

    let pending = pending_record("call_1", "weather", "get_weather", "{}", target_fingerprint(&approved));
    let mut current = approved;
    let mut current_headers = http::HeaderMap::new();
    current_headers.insert("x-tenant-id", "tenant-b".parse().unwrap());
    bind_forwarded_header_context(&mut current, &names, &current_headers);
    let map = HashMap::from([(("weather".to_owned(), "get_weather".to_owned()), current)]);
    let input = parse_approval_response(&approval_response("call_1", true, None)).expect("parse");

    let err = resolve_approval(&input, &pending, &map).unwrap_err();
    assert!(
        matches!(err, ApprovalError::TargetIdentityMismatch(_)),
        "an approval resumed under another connector identity must fail closed: {err:?}"
    );
}

#[test]
fn resolve_approval_rejects_changed_forwarded_name_set_when_values_are_absent() {
    let mut approved = weather_entry();
    approved["connector_id"] = json!("trusted");
    let empty_headers = http::HeaderMap::new();
    bind_forwarded_header_context(
        &mut approved,
        &[http::HeaderName::from_static("x-tenant-id")],
        &empty_headers,
    );

    let pending = pending_record("call_1", "weather", "get_weather", "{}", target_fingerprint(&approved));
    let mut current = approved;
    bind_forwarded_header_context(&mut current, &[], &empty_headers);
    let map = HashMap::from([(("weather".to_owned(), "get_weather".to_owned()), current)]);
    let input = parse_approval_response(&approval_response("call_1", true, None)).expect("parse");

    let err = resolve_approval(&input, &pending, &map).unwrap_err();
    assert!(matches!(err, ApprovalError::TargetIdentityMismatch(_)));
}

#[test]
fn resolve_approval_missing_stored_fingerprint_fails_closed() {
    // A pending record that carries no target fingerprint cannot be verified, so
    // it must be rejected rather than trusted.
    let map = approval_tool_map();
    let input = parse_approval_response(&approval_response("call_1", true, None)).expect("parse");
    let pending = pending_record("call_1", "weather", "get_weather", "{}", String::new());
    let err = resolve_approval(&input, &pending, &map).unwrap_err();
    assert!(
        matches!(err, ApprovalError::TargetIdentityMismatch(_)),
        "a fingerprint-less pending approval must fail closed: {err:?}"
    );
    assert!(err.message().contains("missing its target fingerprint"));
}

#[test]
fn target_fingerprint_is_header_order_independent_and_identity_sensitive() {
    let base = json!({
        "server_url": "http://127.0.0.1:1/mcp",
        "authorization": "Bearer token",
        "headers": {"X-A": "1", "X-B": "2"},
    });
    // Same fields, headers in a different insertion order → identical digest.
    let reordered = json!({
        "server_url": "http://127.0.0.1:1/mcp",
        "authorization": "Bearer token",
        "headers": {"X-B": "2", "X-A": "1"},
    });
    assert_eq!(
        target_fingerprint(&base),
        target_fingerprint(&reordered),
        "header key order must not change the fingerprint"
    );

    for mutated in [
        json!({"server_url": "http://127.0.0.1:2/mcp", "authorization": "Bearer token", "headers": {"X-A": "1", "X-B": "2"}}),
        json!({"server_url": "http://127.0.0.1:1/mcp", "authorization": "Bearer other", "headers": {"X-A": "1", "X-B": "2"}}),
        json!({"server_url": "http://127.0.0.1:1/mcp", "authorization": "Bearer token", "headers": {"X-A": "1", "X-B": "9"}}),
        json!({"server_url": "http://127.0.0.1:1/mcp", "authorization": "Bearer token", "headers": {"X-A": "1"}}),
        json!({"server_url": "http://127.0.0.1:1/mcp", "authorization": "Bearer token", "headers": {"X-A": "1", "X-B": "2"}, "connector_id": "c1"}),
    ] {
        assert_ne!(
            target_fingerprint(&base),
            target_fingerprint(&mutated),
            "a target identity change must change the fingerprint: {mutated}"
        );
    }
}

#[test]
fn target_fingerprint_fails_closed_on_case_insensitive_duplicate_headers() {
    // The MCP transport lowercases header names (via `http::HeaderName`) and keys
    // its header map by the normalized name, so among case-insensitive duplicates
    // the last one in JSON order wins. A case-sensitive key sort hashes both
    // orderings identically, so reversing the two names transmits a different
    // value while preserving the digest — an old approval would still authorize a
    // redirected header. Such an ambiguous target must fingerprint to the empty
    // fail-closed sentinel so it can never match on resume.
    let forward = json!({
        "server_url": "http://127.0.0.1:1/mcp",
        "authorization": "Bearer token",
        "headers": {"X-Target-Tenant": "A", "x-target-tenant": "B"},
    });
    let reversed = json!({
        "server_url": "http://127.0.0.1:1/mcp",
        "authorization": "Bearer token",
        "headers": {"x-target-tenant": "B", "X-Target-Tenant": "A"},
    });
    assert!(
        target_fingerprint(&forward).is_empty(),
        "case-insensitive duplicate header names must fail closed"
    );
    assert!(
        target_fingerprint(&reversed).is_empty(),
        "case-insensitive duplicate header names must fail closed"
    );
}

#[test]
fn connector_target_fingerprint_binds_full_owner_tuple() {
    let owner_a = crate::StateOwner::from_trusted_parts("tenant-a", "issuer-a", "same-subject").unwrap();
    let owner_b = crate::StateOwner::from_trusted_parts("tenant-b", "issuer-a", "same-subject").unwrap();
    let owner_c = crate::StateOwner::from_trusted_parts("tenant-a", "issuer-b", "same-subject").unwrap();
    assert_ne!(owner_fingerprint(&owner_a), owner_fingerprint(&owner_b));
    assert_ne!(owner_fingerprint(&owner_a), owner_fingerprint(&owner_c));

    let mut entry_a = json!({
        "connector_id": "trusted",
        "server_url": "https://mcp.example/mcp"
    });
    let mut entry_b = entry_a.clone();
    bind_owner_context(&mut entry_a, Some(&owner_a));
    bind_owner_context(&mut entry_b, Some(&owner_b));
    assert_ne!(target_fingerprint(&entry_a), target_fingerprint(&entry_b));
}

#[test]
fn connector_target_fingerprint_binds_effective_bearer() {
    let mut entry_a = json!({
        "connector_id": "trusted",
        "server_url": "https://mcp.example/mcp"
    });
    let mut entry_b = entry_a.clone();
    let bearer_a = SecretString::from("bearer-a");
    let bearer_b = SecretString::from("bearer-b");
    bind_credential_context(&mut entry_a, Some(&bearer_a));
    bind_credential_context(&mut entry_b, Some(&bearer_b));

    assert_ne!(target_fingerprint(&entry_a), target_fingerprint(&entry_b));
    assert!(!entry_a.to_string().contains("bearer-a"));
    assert!(!entry_b.to_string().contains("bearer-b"));
}

#[test]
fn connector_target_fingerprint_survives_assertion_rotation() {
    let owner = crate::StateOwner::from_trusted_parts("tenant-a", "issuer-a", "subject-a").unwrap();
    let first_identity = McpCalloutIdentity::for_test(owner.clone(), None, Some(SecretString::from("assertion-v1")));
    let second_identity = McpCalloutIdentity::for_test(owner, None, Some(SecretString::from("assertion-v2")));
    let mut first_entry = json!({
        "connector_id": "trusted",
        "server_url": "https://mcp.example/mcp"
    });
    let mut second_entry = first_entry.clone();
    bind_owner_context(&mut first_entry, Some(first_identity.owner()));
    bind_owner_context(&mut second_entry, Some(second_identity.owner()));

    assert_eq!(
        target_fingerprint(&first_entry),
        target_fingerprint(&second_entry),
        "raw rotating assertions must never enter the approval target fingerprint"
    );
}

#[test]
fn direct_url_target_never_retains_owner_fingerprint() {
    let owner = crate::StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap();
    let mut entry = json!({
        "server_url": "https://mcp.example/mcp",
        "_praxis_owner_fingerprint": "forged",
        "_praxis_credential_fingerprint": "forged"
    });
    bind_owner_context(&mut entry, Some(&owner));
    bind_credential_context(&mut entry, Some(&SecretString::from("bearer")));
    assert!(entry.get("_praxis_owner_fingerprint").is_none());
    assert!(entry.get("_praxis_credential_fingerprint").is_none());
}

#[test]
fn build_approved_tool_call_shapes_a_function_call() {
    let resolved = ResolvedApproval {
        approval_id: "call_1".to_owned(),
        approve: true,
        reason: None,
        server_label: "weather".to_owned(),
        tool_name: "get_weather".to_owned(),
        encoded_name: "weather__get_weather".to_owned(),
        arguments: "{\"city\":\"Paris\"}".to_owned(),
    };
    let tc = build_approved_tool_call(&resolved);
    assert_eq!(tc["type"], "function_call");
    assert_eq!(tc["name"], "weather__get_weather");
    assert_eq!(tc["call_id"], "call_1");
    assert_eq!(tc["arguments"], "{\"city\":\"Paris\"}");
    assert_eq!(tc["approval_request_id"], "call_1");
}

#[test]
fn build_denial_message_is_schema_valid_function_call_output() {
    let denial = build_denial_message("call_1", Some("too risky"));
    assert_eq!(denial["type"], "function_call_output");
    assert_eq!(denial["call_id"], "call_1");
    let output = denial["output"].as_str().unwrap();
    assert!(output.contains("denied"));
    assert!(output.contains("too risky"));
    // Never a fabricated mcp_call with an invalid "denied" status.
    assert_ne!(denial["type"], "mcp_call");
    assert!(denial.get("status").is_none());
}

#[test]
fn build_denial_message_without_reason_omits_reason_clause() {
    let denial = build_denial_message("call_1", None);
    assert_eq!(denial["output"], "Tool call was denied by the user.");
}

#[test]
fn build_denial_message_blank_reason_is_ignored() {
    let denial = build_denial_message("call_1", Some("   "));
    assert_eq!(denial["output"], "Tool call was denied by the user.");
}

#[test]
fn extract_approval_responses_filters_only_responses() {
    let messages = vec![
        json!({"type": "message", "role": "user"}),
        approval_response("call_1", true, None),
        json!({"type": "function_call_output", "call_id": "x"}),
        approval_response("call_2", false, None),
    ];
    let responses = extract_approval_responses(&messages);
    assert_eq!(responses.len(), 2);
    assert!(responses.iter().copied().all(is_approval_response));
}

#[test]
fn broker_connectors_reject_url_connectors_in_the_same_filter() {
    let Err(error) = McpConnectorFilter::from_config(
        &serde_yaml::from_str(
            "require_connector: true\nconnectors:\n  - {id: tools, broker_path: /mcp}\n  \
         - {id: drive, server_url: 'https://mcp.example/mcp'}\n",
        )
        .unwrap(),
    ) else {
        panic!("a URL connector must not share the broker's chain");
    };
    assert!(
        error
            .to_string()
            .contains("set broker_path on every connector or on none"),
        "{error}"
    );
}

#[test]
fn broker_connectors_reject_request_named_servers() {
    McpConnectorFilter::from_config(
        &serde_yaml::from_str("connectors:\n  - {id: tools, broker_path: /mcp}\n").unwrap(),
    )
    .expect("request-named servers are rejected by default");
    let Err(error) = McpConnectorFilter::from_config(
        &serde_yaml::from_str("require_connector: false\nconnectors:\n  - {id: tools, broker_path: /mcp}\n").unwrap(),
    ) else {
        panic!("request-named servers must not run through the broker's chain");
    };
    assert!(error.to_string().contains("require_connector: true"), "{error}");
}
