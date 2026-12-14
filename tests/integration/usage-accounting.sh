#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

# Run from the workspace root. Check the individual sentinel names too:
# the registry tests could still pass if a feature gate hid an entire suite.
set -euo pipefail
export CARGO_TERM_COLOR=never
results=$(mktemp)
trap 'rm -f "$results"' EXIT

run_suite() {
    local expected=$1
    shift
    cargo test --locked "$@" --color never --format pretty | tee "$results"
    grep -Eq '^test result: ok\. [1-9][0-9]* passed' "$results"
    for name in $expected; do
        if ! grep -Fq "::$name ... ok" "$results"; then
            echo "Expected test did not pass or was not selected: $name" >&2
            exit 1
        fi
    done
}

features=responses-websocket-filter
units="bounds_input_stream_and_final_snapshot quota_chain_tracks_health_across_reloads blocked_snapshot_preserves_only_valid_usage"
integration=example_config_charges_each_turn_before_returning_completion
case "${1:-}" in
    lean) unset PRAXIS_USAGE_DATABASE_URL ;;
    postgres)
        : "${PRAXIS_USAGE_DATABASE_URL:?Specify an isolated test database with the usage schema}"
        features+=,usage-accounting-postgres
        units+=" restart_distinguishes_unused_from_uncertain_writes mixed_policies_are_atomic_at_every_level"
        units+=" rollover_preserves_old_settlements_and_retry_keys recovery_and_adjustments_preserve_history"
        integration+=" revocation_during_settlement_keeps_the_provider_total replicas_share_the_last_reservation revocation_before_dispatch_refunds_the_entire_hold mutual_tls_isolates_workloads_and_shares_a_budget_across_protocols"
        integration+=" withheld_terminal_settles_provider_total observation_retries_after_lock_timeout signed_tool_admission_charges_once_after_authorization"
        integration+=" signed_upgrade_checks_claims_wss_credentials_limits_and_revocation provider_hostname_mismatch_fails_before_upgrade"
        ;;
    bootstrap)
        : "${PRAXIS_USAGE_DATABASE_URL:?Specify a disposable local test database}"
        run_suite install_test_schema -p praxis-ai-filters --features "$features,usage-accounting-postgres" --lib -- \
            usage_accounting::tests::install_test_schema --ignored --exact
        exit 0 ;;
    *) echo "Expected lean, postgres or bootstrap" >&2; exit 2 ;;
esac
run_suite "$units" -p praxis-ai-filters --features "$features" --lib -- \
    responses_websocket usage_accounting agentic::mcp::tests build_ai_registry_gates_experimental_filters \
    --include-ignored --skip install_test_schema
# The agentic accounting fixture targets future Kuadrant MCP Gateway integration.
run_suite "$integration" -p praxis-tests-integration --features "$features" --test suite -- \
    examples::responses_websocket body_contracts::inventory::every_registered_ai_filter_has_a_body_contract_decision \
    --include-ignored
