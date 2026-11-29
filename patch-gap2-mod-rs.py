#!/usr/bin/env python3
"""Patch filters/src/agentic/mcp/mod.rs to integrate MCP audit logging.

Designed to run AFTER the metrics patch (patch-mod-rs.py) has already been
applied, so the mod.rs already has:
  - pub(crate) mod metrics;
  - McpMethod, McpMetricsState, Instant imports
  - metrics recording in on_request_body
  - on_response method with McpMetricsState retrieval

This script adds audit logging alongside the existing metrics wiring, using
the same proven APIs:
  - ctx.insert_filter_state(state) for AuditState cross-phase storage
  - ctx.get_filter_state::<AuditState>() for response-phase retrieval
  - std::time::Instant for monotonic duration measurement

Usage:
    python3 patch-audit-mod-rs.py

The script is idempotent: re-running on an already-patched file is safe.
"""

import re
import sys

MOD_PATH = "filters/src/agentic/mcp/mod.rs"

try:
    with open(MOD_PATH, "r") as f:
        content = f.read()
except FileNotFoundError:
    print(f"ERROR: {MOD_PATH} not found. Run from the praxis-proxy/ai root.")
    sys.exit(1)

original = content
errors = []


def patch(name: str, new: str) -> str:
    print(f"  [patch] {name}")
    return new


# ---------------------------------------------------------------------------
# Patch 1 — Add audit module declaration after "mod broker;"
# ---------------------------------------------------------------------------
if "pub(crate) mod audit;" not in content:
    # Insert after metrics module if present, else after broker
    if "pub(crate) mod metrics;" in content:
        content = patch(
            "Add `pub(crate) mod audit;`",
            content.replace(
                "pub(crate) mod metrics;",
                "pub(crate) mod metrics;\npub(crate) mod audit;"
            ),
        )
    elif "mod broker;" in content:
        content = patch(
            "Add `pub(crate) mod audit;`",
            content.replace("mod broker;", "mod broker;\npub(crate) mod audit;"),
        )
    else:
        errors.append("patch 1: anchor 'mod broker;' not found")

# ---------------------------------------------------------------------------
# Patch 2 — Add Instant import (may already exist from metrics patch)
# ---------------------------------------------------------------------------
if "time::Instant" not in content:
    if "use std::borrow::Cow;" in content:
        content = patch(
            "Add Instant import",
            content.replace(
                "use std::borrow::Cow;",
                "use std::{borrow::Cow, time::Instant};"
            ),
        )
    else:
        # Might already be "use std::{borrow::Cow, time::Instant};" from metrics
        print("  [patch 2] SKIP: Instant import already present or Cow import reshaped")

# ---------------------------------------------------------------------------
# Patch 3 — Add audit imports after existing use self:: block
# ---------------------------------------------------------------------------
AUDIT_IMPORT = (
    "use self::audit::{\n"
    "    AuditState, emit_completed, emit_non_tool, emit_rejected,\n"
    "};"
)

if "emit_rejected" not in content:
    lines = content.split("\n")
    insert_idx = None
    for i, line in enumerate(lines):
        if "use self::" in line or "use super::" in line:
            j = i
            while j < len(lines) and not lines[j].rstrip().endswith(";"):
                j += 1
            insert_idx = j + 1
    if insert_idx:
        lines.insert(insert_idx, AUDIT_IMPORT)
        content = patch("Add audit imports", "\n".join(lines))
    else:
        errors.append("patch 3: could not find 'use self::' insertion point")

# ---------------------------------------------------------------------------
# Patch 3b — Ensure record_tool_call_completed is imported
#
# Gap 1 may have already imported it; if not, add it so the combined
# response-phase block can call both metrics + audit from AuditState.
# ---------------------------------------------------------------------------
if "record_tool_call_completed" not in content:
    if "use self::metrics::" in content:
        # Extend existing metrics import block
        content = patch(
            "Add record_tool_call_completed to existing metrics import",
            content.replace(
                "use self::metrics::{",
                "use self::metrics::{\n    record_tool_call_completed,"
            ),
        )
    else:
        # Add standalone import after audit imports
        content = patch(
            "Add record_tool_call_completed import",
            content.replace(
                AUDIT_IMPORT,
                AUDIT_IMPORT + "\nuse self::metrics::record_tool_call_completed;"
            ),
        )

# ---------------------------------------------------------------------------
# Patch 3c — Remove McpMetricsState import (replaced by AuditState)
#
# Since Patch 8 replaces McpMetricsState with AuditState in the request
# phase, and Patch 9 replaces it in the response phase, the import is
# no longer needed. Remove it to avoid an unused-import compiler error.
# ---------------------------------------------------------------------------
if "McpMetricsState" in content:
    # Remove from the metrics import block
    # e.g. "    McpMetricsState,\n" or just "McpMetricsState"
    content = patch(
        "Remove McpMetricsState import (replaced by AuditState)",
        content.replace("    McpMetricsState,\n", ""),
    )
    # If it was the only extra item and the line is now empty, clean up
    if "McpMetricsState" in content:
        content = content.replace(", McpMetricsState", "")
        content = content.replace("McpMetricsState, ", "")

# ---------------------------------------------------------------------------
# Patch 4 — Ensure McpMethod import exists (may already be from metrics)
# ---------------------------------------------------------------------------
if "McpMethod" not in content:
    if "use self::envelope::" in content:
        # Find the McpEnvelope import and add McpMethod
        content = patch(
            "Add McpMethod import",
            content.replace(
                "use self::envelope::McpEnvelope;",
                "use self::envelope::{McpEnvelope, McpMethod};"
            ) if "use self::envelope::McpEnvelope;" in content else
            content.replace(
                "envelope::{McpEnvelope, extract_mcp_envelope}",
                "envelope::{McpEnvelope, McpMethod, extract_mcp_envelope}"
            ),
        )
    else:
        print("  [patch 4] SKIP: McpMethod likely imported via different path")

# ---------------------------------------------------------------------------
# Patch 5 — Extract tenant header early in on_request_body
#
# Insert right before the first `reject_missing_required_selector` call.
# ---------------------------------------------------------------------------
TENANT_EXTRACT = (
    'let tenant_header = ctx.request.headers\n'
    '            .get("x-tenant-id")\n'
    '            .and_then(|v| v.to_str().ok());\n\n        '
)

if "tenant_header" not in content:
    target = "if let Some(action) = reject_missing_required_selector("
    if target in content:
        content = patch(
            "Extract tenant_header before first rejection check",
            content.replace(target, TENANT_EXTRACT + target, 1),
        )
    else:
        errors.append("patch 5: anchor 'reject_missing_required_selector' not found")

# ---------------------------------------------------------------------------
# Patch 6 — Emit audit event at invalid_params rejection path
# ---------------------------------------------------------------------------
OLD_MISSING_SELECTOR = (
    "if let Some(action) = reject_missing_required_selector(&mcp_envelope, &parsed.envelope, &self.config) {\n"
    "            return Ok(action);\n"
    "        }"
)
NEW_MISSING_SELECTOR = (
    "if let Some(action) = reject_missing_required_selector(&mcp_envelope, &parsed.envelope, &self.config) {\n"
    "            emit_rejected(\n"
    "                mcp_envelope.method.as_str(),\n"
    "                mcp_envelope.name.as_deref(),\n"
    "                mcp_envelope.session_id.as_deref(),\n"
    "                mcp_envelope.protocol_version.as_deref(),\n"
    "                tenant_header,\n"
    '                "invalid_params",\n'
    "            );\n"
    "            return Ok(action);\n"
    "        }"
)

if "emit_rejected" not in content or OLD_MISSING_SELECTOR in content:
    if OLD_MISSING_SELECTOR in content:
        content = patch(
            "Add emit_rejected at invalid_params path",
            content.replace(OLD_MISSING_SELECTOR, NEW_MISSING_SELECTOR, 1),
        )
    else:
        errors.append("patch 6: could not find reject_missing_required_selector return block")

# ---------------------------------------------------------------------------
# Patch 7 — Emit audit event at header_mismatch rejection path
# ---------------------------------------------------------------------------
OLD_HEADER_CHECK = (
    "if let Err(action) = validate_mcp_headers(ctx, &mcp_envelope, &parsed.envelope, &self.config) {\n"
    "            return Ok(action);\n"
    "        }"
)
NEW_HEADER_CHECK = (
    "if let Err(action) = validate_mcp_headers(ctx, &mcp_envelope, &parsed.envelope, &self.config) {\n"
    "            emit_rejected(\n"
    "                mcp_envelope.method.as_str(),\n"
    "                mcp_envelope.name.as_deref(),\n"
    "                mcp_envelope.session_id.as_deref(),\n"
    "                mcp_envelope.protocol_version.as_deref(),\n"
    "                tenant_header,\n"
    '                "header_mismatch",\n'
    "            );\n"
    "            return Ok(action);\n"
    "        }"
)

if OLD_HEADER_CHECK in content:
    content = patch(
        "Add emit_rejected at header_mismatch path",
        content.replace(OLD_HEADER_CHECK, NEW_HEADER_CHECK, 1),
    )

# ---------------------------------------------------------------------------
# Patch 8 — Replace McpMetricsState insert with AuditState insert
#
# The metrics PR already inserts McpMetricsState in the request phase.
# AuditState is a superset (adds method, session_id, protocol_version,
# tenant). We REPLACE the metrics-only block with a combined block that:
#   - For tools/call: stores AuditState (which carries everything
#     McpMetricsState had, plus audit fields)
#   - For non-tool methods: emits the audit event immediately
# ---------------------------------------------------------------------------
NEW_AUDIT_STATE_BLOCK = (
    "        // ── MCP audit + metrics (request phase) ──────────────────────────\n"
    "        // For tools/call: store AuditState in filter_state for response-phase\n"
    "        //   metrics recording AND audit event emit.\n"
    "        // AuditState replaces McpMetricsState — it carries start time and\n"
    "        //   tool_name (for metrics) plus method, session, tenant (for audit).\n"
    "        // For all other methods: emit the audit event now (no response follows).\n"
    "        if matches!(mcp_envelope.method, McpMethod::ToolsCall) {\n"
    "            ctx.insert_filter_state(AuditState {\n"
    "                start: Instant::now(),\n"
    "                method: mcp_envelope.method.as_str().to_owned(),\n"
    "                tool_name: mcp_envelope.name.clone().unwrap_or_default(),\n"
    "                session_id: mcp_envelope.session_id.clone(),\n"
    "                protocol_version: mcp_envelope.protocol_version.clone(),\n"
    "                tenant: tenant_header.map(str::to_owned),\n"
    "            });\n"
    "        } else {\n"
    "            emit_non_tool(\n"
    "                mcp_envelope.method.as_str(),\n"
    "                mcp_envelope.session_id.as_deref(),\n"
    "                mcp_envelope.protocol_version.as_deref(),\n"
    "                tenant_header,\n"
    "            );\n"
    "        }"
)

if "ctx.insert_filter_state(AuditState" not in content:
    # Use regex to find the McpMetricsState insert block structurally,
    # regardless of whether .clone() is present or minor whitespace diffs.
    # Matches from the comment block through the closing "}"
    mcs_pattern = re.compile(
        r'        // For tools/call, store per-instance metrics state.*?'
        r'ctx\.insert_filter_state\(McpMetricsState\s*\{.*?\}\);'
        r'\n        \}',
        re.DOTALL,
    )
    mcs_match = mcs_pattern.search(content)
    if mcs_match:
        content = patch(
            "Replace McpMetricsState insert with AuditState (superset)",
            content[:mcs_match.start()] + NEW_AUDIT_STATE_BLOCK + content[mcs_match.end():],
        )
    else:
        # Fallback: insert before Release if metrics block not found
        release_pattern = r'(\n        Ok\(FilterAction::Release\))'
        match = re.search(release_pattern, content)
        if match:
            insert_at = match.start(1)
            content = patch(
                "Add AuditState storage / non-tool emit (no metrics block found)",
                content[:insert_at] + "\n" + NEW_AUDIT_STATE_BLOCK + "\n\n" + content[insert_at:],
            )
        else:
            errors.append("patch 8: could not find McpMetricsState block or Ok(FilterAction::Release)")

# ---------------------------------------------------------------------------
# Patch 9 — Replace metrics-only on_response with combined metrics+audit
#
# The metrics PR already has an on_response that uses McpMetricsState.
# Since Patch 8 replaced McpMetricsState with AuditState in the request
# phase, we must REPLACE the entire on_response body to use AuditState
# for both metrics recording AND audit event emit.
#
# If we just inserted before Ok(FilterAction::Continue), the old
# McpMetricsState block would remain → metrics recorded twice, and
# get_filter_state::<McpMetricsState>() would fail (we store AuditState now).
# ---------------------------------------------------------------------------

# Combined metrics+audit on_response (uses AuditState for both)
NEW_COMBINED_ON_RESPONSE = (
    "    async fn on_response(\n"
    "        &self,\n"
    "        ctx: &mut HttpFilterContext<'_>,\n"
    "    ) -> Result<FilterAction, FilterError> {\n"
    "        // ── MCP metrics + audit (response phase) ──────────────────────────\n"
    "        // AuditState replaced McpMetricsState in the request phase.\n"
    "        // It carries start time + tool_name (for metrics) plus method,\n"
    "        // session, protocol_version, tenant (for audit).\n"
    "        // We record Prometheus metrics AND emit the audit event from it.\n"
    "        if let Some(audit) = ctx.get_filter_state::<AuditState>() {\n"
    "            let cluster = ctx\n"
    "                .cluster_name()\n"
    '                .unwrap_or("unknown");\n'
    "            let upstream_status = ctx\n"
    "                .response_header\n"
    "                .as_ref()\n"
    "                .map_or(200u16, |r| r.status.as_u16());\n"
    "\n"
    "            // Prometheus metrics (from PR #2030)\n"
    "            let duration_seconds = audit.start.elapsed().as_secs_f64();\n"
    '            let transport_status = if upstream_status >= 400 { "error" } else { "ok" };\n'
    "            record_tool_call_completed(\n"
    "                &audit.tool_name, cluster, transport_status, duration_seconds,\n"
    "            );\n"
    "\n"
    "            // Structured audit log event\n"
    "            emit_completed(&audit, cluster, upstream_status);\n"
    "        }\n"
    "        Ok(FilterAction::Continue)\n"
    "    }"
)

if "emit_completed(&audit" not in content:
    if "fn on_response" in content:
        # Metrics on_response exists but doesn't match exactly — find and
        # replace the body between fn on_response and its closing brace.
        on_resp_start = content.index("fn on_response")
        brace_depth = 0
        on_resp_body_start = content.index("{", on_resp_start)
        on_resp_end = None
        for i in range(on_resp_body_start, len(content)):
            if content[i] == "{":
                brace_depth += 1
            elif content[i] == "}":
                brace_depth -= 1
                if brace_depth == 0:
                    on_resp_end = i + 1
                    break

        if on_resp_end is not None:
            # Find the start of the fn signature (back up to "    async fn")
            fn_line_start = content.rfind("\n", 0, on_resp_start)
            if fn_line_start == -1:
                fn_line_start = 0
            else:
                fn_line_start += 1
            content = patch(
                "Replace on_response body with combined metrics+audit (fuzzy match)",
                content[:fn_line_start] + NEW_COMBINED_ON_RESPONSE + content[on_resp_end:],
            )
        else:
            errors.append("patch 9: could not find closing brace of on_response")
    else:
        # No on_response yet — create standalone
        impl_match = re.search(r'impl\s+HttpFilter\s+for\s+McpFilter', content)
        if impl_match:
            pos = impl_match.start()
            brace_count = 0
            impl_end = None
            for i in range(pos, len(content)):
                if content[i] == "{":
                    brace_count += 1
                elif content[i] == "}":
                    brace_count -= 1
                    if brace_count == 0:
                        impl_end = i
                        break
            if impl_end is not None:
                content = patch(
                    "Create on_response with combined metrics+audit (standalone)",
                    content[:impl_end] + "\n" + NEW_COMBINED_ON_RESPONSE + "\n" + content[impl_end:],
                )
            else:
                errors.append("patch 9: could not find closing brace of HttpFilter impl")
        else:
            errors.append("patch 9: could not find 'impl HttpFilter for McpFilter'")

# ---------------------------------------------------------------------------
# Write out if changed
# ---------------------------------------------------------------------------
if errors:
    print("\n  ERRORS — the following patches failed:")
    for e in errors:
        print(f"    x {e}")
    sys.exit(1)

if content != original:
    with open(MOD_PATH, "w") as f:
        f.write(content)
    patches = content.count("[patch]") if False else len([l for l in content.split("\n") if "MCP audit" in l])
    print(f"\n  Audit patches applied to {MOD_PATH}")
else:
    print(f"\n  No changes needed — {MOD_PATH} already up to date")
