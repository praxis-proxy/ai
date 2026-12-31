#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "httpx>=0.27,<1",
#     "openai>=2.16,<4",
#     "pytest>=8.0,<9",
# ]
# ///
"""
OpenAI Responses API integration tests against either a lightweight simulator
or a real vLLM backend.

The default ``VLLM_TEST_BACKEND=live`` mode starts Praxis against real vLLM.
``VLLM_TEST_BACKEND=simulator`` uses llm-d-inference-sim for deterministic
gateway, persistence, tool-loop, and SDK protocol coverage. Tests marked
``real_inference`` or ``vllm_compat`` are skipped in simulator mode.

Usage:
    cargo build -p praxis-ai-proxy --features full,openai-all,store-sqlite
    uv run tests/integration/sdk/openai/test_openai_responses_vllm.py -s
"""

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import io
from itertools import islice
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import Mock
from urllib.parse import urlparse

import httpx
import openai
import pytest
from openai import (
    APIConnectionError,
    APIStatusError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    PermissionDeniedError,
)
from openai.types.responses import ResponseCustomToolCall

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp_sdk_harness import WEATHER_REPORT, McpSdkServer  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000")
VLLM_MODEL = os.environ.get("VLLM_MODEL", "Qwen/Qwen3-0.6B")
VLLM_TEST_BACKEND = os.environ.get("VLLM_TEST_BACKEND", "live")

# The pinned Codex apply_patch grammar, read from the same vendored file the compat
# filter recognizes so the SDK declares the exact grammar the backend constrains.
APPLY_PATCH_GRAMMAR = (
    Path(__file__).resolve().parents[4]
    / "apis/src/openai/responses/openai_client_tool_compat/apply_patch.lark"
).read_text()
OGX_BASE_URL = os.environ.get("OGX_BASE_URL", "http://127.0.0.1:8321")
PRAXIS_AI_BIN = os.environ.get("PRAXIS_AI_BIN")
DATABASE_URL = os.environ.get("DATABASE_URL", "")
REQUIRE_LIVE_WEB_SEARCH = os.environ.get("PRAXIS_TEST_REQUIRE_LIVE_WEB_SEARCH") == "1"
CONFIG_PATH = "examples/configs/openai/responses/full-flow-agentic.yaml"
# The full-flow example trusts these only after an authentication gateway has
# overwritten them. This harness connects directly to Praxis, so it emulates
# that boundary for clients using the full-flow configuration.
TRUSTED_OWNER_HEADERS = {
    "x-auth-tenant": "test-tenant",
    "x-auth-user": "test-user",
}
# These emulated values are normally established by a trusted authentication
# boundary and captured into the dedicated MCP credential/assertion slots.
TRUSTED_MCP_HEADERS = {
    "x-user-mcp-key": "sdk-mcp-user-key",
    "x-mcp-authorized": "Bearer sdk-mcp-authorized",
}
# The full-flow binding router maps model "vllm-chat" to the Chat Completions
# backend — the ONLY route that runs openai_responses_to_chat_completions. Every
# Chat-translation test MUST send this model or it silently routes to the native
# Responses backend instead. The writer's chat_translation_model kwarg then
# rewrites the body model (instance A) at whatever the live Chat backend serves.
CHAT_TRANSLATION_MODEL = "vllm-chat"
TTFT_CONFIG_PATH = "examples/configs/time-to-first-token.yaml"

TERMINAL_RESPONSE_EVENTS = {
    "response.cancelled",
    "response.completed",
    "response.failed",
    "response.incomplete",
}
WEB_SEARCH_FR = {"type": "web_search", "user_location": {"type": "approximate", "country": "FR"}}
WEB_SEARCH_PREVIEW_FR = {
    "type": "web_search_preview",
    "user_location": {"type": "approximate", "country": "FR"},
}
WEB_SEARCH_PREVIEW_DE = {
    "type": "web_search_preview",
    "user_location": {"type": "approximate", "country": "DE"},
}

if VLLM_TEST_BACKEND not in {"live", "simulator"}:
    raise RuntimeError(
        "VLLM_TEST_BACKEND must be either 'live' or 'simulator'; "
        f"got {VLLM_TEST_BACKEND!r}"
    )


def requires_real_inference(test):
    """Mark a semantic inference test and skip it on the simulator."""
    test = pytest.mark.real_inference(test)
    return pytest.mark.skipif(
        VLLM_TEST_BACKEND != "live",
        reason="test requires real model inference",
    )(test)


def requires_vllm_compat(test):
    """Mark a vLLM-specific contract test and skip it on the simulator."""
    test = pytest.mark.vllm_compat(test)
    return pytest.mark.skipif(
        VLLM_TEST_BACKEND != "live",
        reason="test requires real vLLM compatibility behavior",
    )(test)


def requires_simulator(test):
    """Mark a deterministic simulator-only test and skip it in live mode."""
    return pytest.mark.skipif(
        VLLM_TEST_BACKEND != "simulator",
        reason="test requires deterministic simulator behavior",
    )(test)


def qualification_profile(name):
    """Override GPU report attribution for a test with dynamic fixtures."""
    def decorate(test):
        test.qualification_profile = name
        return test
    return decorate

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _find_binary() -> str:
    if PRAXIS_AI_BIN:
        if os.path.isfile(PRAXIS_AI_BIN):
            return PRAXIS_AI_BIN
        raise FileNotFoundError(f"PRAXIS_AI_BIN={PRAXIS_AI_BIN!r} not found")
    for candidate in ["target/debug/praxis-ai", "target/release/praxis-ai"]:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        "praxis-ai binary not found: run `cargo build -p praxis-ai-proxy --features full,openai-all,store-sqlite` first"
    )


def _vllm_endpoint() -> str:
    parsed = urlparse(VLLM_BASE_URL)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8000
    return f"{host}:{port}"


def _ogx_endpoint() -> str:
    parsed = urlparse(OGX_BASE_URL)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8321
    return f"{host}:{port}"


def _make_openai_client(
    praxis_port: int,
    *,
    default_headers: dict[str, str] | None = None,
    timeout: float = 300,
) -> OpenAI:
    """Point an SDK client at a test proxy with the shared client settings."""
    options: dict[str, Any] = {}
    if default_headers is not None:
        options["default_headers"] = default_headers
    return OpenAI(
        base_url=f"http://127.0.0.1:{praxis_port}/v1",
        api_key="test",
        max_retries=0,
        timeout=timeout,
        **options,
    )


def _patch_store_backend(config: str, db_path: str) -> str:
    if DATABASE_URL.startswith("postgres"):
        config = config.replace(
            'database_url: "sqlite://responses.db?mode=rwc"',
            f'database_url: "{DATABASE_URL}"\n'
            "        allow_private_database_url: true\n"
            "        ssl_mode: disable",
        )
        config = config.replace("backend: sqlite", "backend: postgres")
    else:
        config = config.replace(
            "sqlite://responses.db?mode=rwc",
            f"sqlite://{db_path}?mode=rwc",
        )
    return config


def _enable_response_store_compression(config: str) -> str:
    """Append a zstd compression block to the openai_responses_store filter."""
    anchor = (
        "        responses_table: openai_responses\n"
        "        conversations_table: openai_conversations\n"
    )
    if anchor not in config:
        raise AssertionError(
            "response-store filter anchor not found; the example config layout "
            "changed and _enable_response_store_compression needs updating"
        )
    return config.replace(
        anchor,
        anchor + "        compression:\n          algorithm: zstd\n          level: 3\n",
    )


def _persist_config(config: str) -> str:
    """Write a generated Praxis config to a temp file and return its path.

    When the harness runs as root — as it does on the ephemeral EC2 GPU runner
    used by the nightly/label-triggered full suite — Praxis refuses to start
    unless ``insecure_options.allow_root`` is set. Inject it here so every config
    writer inherits the override in one place; non-root local and CPU CI runs are
    left byte-for-byte unchanged.
    """
    if os.geteuid() == 0 and "allow_root:" not in config:
        block = "\ninsecure_options:\n"
        override = "\ninsecure_options:\n  allow_root: true\n"
        if block in config:
            config = config.replace(block, override, 1)
        elif config.startswith("insecure_options:\n"):
            config = "insecure_options:\n  allow_root: true\n" + config[len("insecure_options:\n") :]
        else:
            config = config.rstrip("\n") + override

    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as handle:
        handle.write(config)
    return path


def _load_example_config(
    example_path: str,
    praxis_port: int,
    *,
    backend_endpoint: str | None = None,
    db_path: str | None = None,
) -> str:
    """Load a shipped example and substitute its routine test endpoints."""
    with open(example_path) as f:
        config = f.read()

    config = config.replace("127.0.0.1:8080", f"127.0.0.1:{praxis_port}")
    if backend_endpoint is not None:
        config = config.replace("127.0.0.1:3001", backend_endpoint)
    if db_path is not None:
        config = _patch_store_backend(config, db_path)
    return config


def _drop_clock_mcp_server(config: str) -> str:
    """Leave the weather server alone behind the example's broker."""
    server = (
        "                        - name: clock\n"
        "                          cluster: clock-mcp\n"
        "                          path: /mcp\n"
        '                          tool_prefix: "clock_"\n'
        "                          discover: true\n"
    )
    # A URL connector has already replaced the broker and its servers.
    assert config.count(server) == ("name: mcp-broker" in config), config
    return config.replace(server, "")


def _use_url_connector(config: str, server_url: str) -> str:
    """Replace the example's broker connector and its outbound chain with a URL
    connector and a chain that holds only ``policy``.

    Tests of client-selected ``server_url`` targets need
    ``require_connector: false``, which a ``broker_path`` connector rejects and
    which requires an ``outbound_chain`` holding ``policy``.
    """
    start = config.index("                    broker_path: /mcp\n")
    end_anchor = "                        - name: clock-mcp\n"
    end = config.index(end_anchor, start) + len(end_anchor)
    chain = (
        f"                    server_url: {server_url}\n"
        "                outbound_chain:\n"
        "                  name: mcp-egress\n"
        "                  filters:\n"
        "                    - filter: policy\n"
        "                      config_path: examples/configs/openai/responses/mcp-egress.ppe.yaml\n"
        "                      body_access: read_only\n"
    )
    return config[:start] + chain + config[end:]


def _write_full_flow_config(
    praxis_port: int,
    db_path: str,
    compression: bool = False,
    *,
    backend_endpoint: str | None = None,
    search_port: int | None = None,
    mcp_endpoint: str | None = None,
    clock_mcp_endpoint: str | None = None,
    nemo_port: int | None = None,
    max_event_bytes: int | None = None,
    chat_rewrite_model: str | None = None,
    chat_translation_model: str | None = None,
    reasoning_dialect: str | None = None,
    compact_inference_port: int | None = None,
    compact_default_model: str | None = None,
    vector_store_endpoint: str | None = None,
    ogx_endpoint: str | None = None,
    files_api_path: str | None = None,
    file_url_origin: str | None = None,
    web_search_provider: str = "brave",
    tool_admission: str | None = None,
    require_connector: bool | None = None,
    url_connector: bool = False,
    mcp_minimum_approval: str | None = None,
    max_retained_bytes: int | None = None,
) -> str:
    """Patch the shared full-flow example for live or recording backends."""
    resolved_backend = backend_endpoint or _vllm_endpoint()
    config = _load_example_config(
        CONFIG_PATH,
        praxis_port,
        backend_endpoint=resolved_backend,
    )
    if tool_admission is not None:
        # Inject an operator metadata-admission policy under the resolver so the
        # SDK suite can exercise protected mode (#1724).
        marker = "              - filter: openai_mcp_connector\n"
        assert config.count(marker) == 1, config
        config = config.replace(marker, marker + "".join("        " + line for line in tool_admission.splitlines(keepends=True)))
    if require_connector is not None:
        marker = "                require_connector: true\n"
        assert config.count(marker) == 1, config
        config = config.replace(
            marker,
            f"                require_connector: {str(require_connector).lower()}\n",
        )
    if url_connector or require_connector is False:
        config = _use_url_connector(config, mcp_endpoint or "http://127.0.0.1:8001/mcp")
    config = config.replace("127.0.0.1:9999", ogx_endpoint or _ogx_endpoint())
    # The unified gateway wires openai_web_search_dispatch into the IRR; its config
    # resolves the `env_var: WEB_SEARCH_API_KEY` source at startup and fails closed
    # when unset. These vLLM turns never emit a web_search_call, so a literal inline
    # key keeps the dispatcher inert while letting the binary start. The Tavily
    # provider rejects ``user_credential`` at startup, so a Tavily test replaces
    # the whole provider block below instead of swapping in the placeholder key.
    if web_search_provider != "tavily":
        config = config.replace(
            "env_var: WEB_SEARCH_API_KEY", "value: test-key"
        )
    else:
        provider_block = (
            "                provider: brave\n"
            "                api_key:\n"
            "                  env_var: WEB_SEARCH_API_KEY\n"
            "                # Require the per-user key captured by the outer\n"
            "                # callout_credentials filter. The secret is injected only at\n"
            "                # the exact resolved provider authority.\n"
            "                user_credential: brave_search\n"
        )
        assert config.count(provider_block) == 1, config
        config = config.replace(
            provider_block,
            "                provider: tavily\n"
            "                api_key:\n"
            "                  env_var: TAVILY_API_KEY\n",
        )
    if chat_rewrite_model is not None:
        # The native Chat ingress model policy (instance B) rewrites the
        # client-facing ``codex-*`` alias and the default model to the example's
        # placeholder. Retarget both at the model the live Chat backend actually
        # serves so the rewritten name is accepted rather than 404'd.
        assert config.count("llama-3.3-70b") == 2, config
        config = config.replace("llama-3.3-70b", chat_rewrite_model)
    if chat_translation_model is not None:
        # Model-rewrite instance A (path /v1/responses) ships the identity alias
        # ``vllm-chat`` -> ``vllm-chat``. Retarget ONLY the alias value at the
        # model the live Chat backend actually serves. The router key
        # (x-praxis-ai-model) was frozen from the ORIGINAL body before this
        # filter, so cluster selection still binds chat-completions-backend while
        # the translated POST /v1/chat/completions carries an accepted model.
        anchor = '"vllm-chat": "vllm-chat"'
        assert config.count(anchor) == 1, config
        config = config.replace(anchor, f'"vllm-chat": "{chat_translation_model}"')
    if reasoning_dialect is not None:
        # full-flow hardcodes ``dialect: vllm`` on openai_responses_to_chat_completions.
        # Retarget it so the dialect=none fail-closed path survives convergence
        # (passing "vllm" is a no-op that still runs the drift guard).
        assert config.count("dialect: vllm") == 1, config
        config = config.replace("dialect: vllm", f"dialect: {reasoning_dialect}")
    if compact_inference_port is not None:
        # Retarget ONLY the openai_responses_compact summarization callout at the
        # deterministic mock while the shared inference backend keeps serving real
        # model turns, so the mock records summarizer callouts alone. The 3001
        # cluster was already rewritten to ``resolved_backend`` by the loader.
        compact_anchor = "        cluster: chat-completions-backend\n        # Summarizer"
        assert config.count(compact_anchor) == 1, config
        config = config.replace(
            compact_anchor,
            "        cluster: compact-mock\n"
            "        path: /summary\n"
            "        outbound_chain:\n"
            "          name: compact-outbound\n"
            "          filters:\n"
            "            - filter: headers\n"
            "              request_set: [{name: x-summarizer, value: compact}]\n"
            "        # Summarizer",
        )
        config = config.replace(
            "\nclusters:\n",
            f'\nclusters:\n  - name: compact-mock\n    endpoints: ["127.0.0.1:{compact_inference_port}"]\n',
            1,
        )
    if compact_default_model is not None:
        # The summarizer callout body's model defaults to the compact filter's
        # default_model; retarget it at the model the mock/backend expects.
        assert config.count("default_model: gpt-4o-mini") == 1, config
        config = config.replace(
            "default_model: gpt-4o-mini",
            f"default_model: {compact_default_model}",
        )
    if vector_store_endpoint is not None:
        # Retarget the IRR openai_file_search_dispatch at the test vector store
        # (a recording shim or OGX directly). The deferred ogx_files credential
        # binds to this authority, so Authorization is injected at the callout.
        anchor = "vector_store_url: http://127.0.0.1:3002"
        assert config.count(anchor) == 1, config
        config = config.replace(
            anchor, f"vector_store_url: http://{vector_store_endpoint}"
        )
    if files_api_path is not None:
        anchor = "      - filter: openai_file_resolve\n        cluster: files-api\n"
        assert config.count(anchor) == 1, config
        config = config.replace(
            anchor, anchor + f"        path: {files_api_path}\n"
        )
    if file_url_origin is not None:
        # full-flow omits allowed_file_url_origins (file_url downloads default to
        # the public-only policy). Permit the loopback file_url stub used by the
        # file-resolve outbound-chain test. ``on_missing: reject`` is unique.
        anchor = "        on_missing: reject\n"
        assert config.count(anchor) == 1, config
        config = config.replace(
            anchor,
            "        allowed_file_url_origins:\n"
            f'          - "{file_url_origin}"\n' + anchor,
        )
    if search_port is not None:
        search_anchor = "value: test-key\n                # Require the per-user key"
        assert config.count(search_anchor) == 1
        config = config.replace(
            search_anchor,
            "value: test-key\n"
            f"                base_url: http://127.0.0.1:{search_port}\n"
            "                # Require the per-user key",
        )
    if mcp_endpoint is not None:
        # The broker reaches each MCP server through its cluster and keeps the
        # /mcp path, so only the cluster endpoints change. A test that passes
        # one endpoint gets a broker with the weather server only.
        for example_port, endpoint in ((8001, mcp_endpoint), (8002, clock_mcp_endpoint)):
            if endpoint is None:
                config = _drop_clock_mcp_server(config)
                continue
            parsed = urlparse(endpoint)
            assert parsed.path == "/mcp", endpoint
            mcp_anchor = f'endpoints: ["127.0.0.1:{example_port}"]'
            assert config.count(mcp_anchor) == 1, config
            config = config.replace(mcp_anchor, f'endpoints: ["{parsed.netloc}"]')
    if nemo_port is not None:
        nemo_anchor = "http://127.0.0.1:3003/v1/checks"
        assert config.count(nemo_anchor) == 1
        config = config.replace(
            nemo_anchor,
            f"http://127.0.0.1:{nemo_port}/v1/checks",
        )
    if max_event_bytes is not None:
        anchor = (
            "        responses_table: openai_responses\n"
            "        conversations_table: openai_conversations\n"
        )
        assert config.count(anchor) == 1
        config = config.replace(anchor, anchor + f"        max_event_bytes: {max_event_bytes}\n")
    if mcp_minimum_approval is not None:
        # Inject the operator approval floor onto openai_mcp_connector so the
        # pipeline requires approval for every MCP call regardless of the client's
        # per-tool require_approval (issue #1723).
        anchor = "              - filter: openai_mcp_connector\n"
        assert config.count(anchor) == 1, config
        config = config.replace(
            anchor,
            anchor + f"                minimum_approval: {mcp_minimum_approval}\n",
        )
    if max_retained_bytes is not None:
        anchor = "                max_infer_iters: 7\n"
        assert config.count(anchor) == 1, config
        config = config.replace(
            anchor, anchor + f"                max_retained_bytes: {max_retained_bytes}\n"
        )
    if compression:
        config = _enable_response_store_compression(config)

    # Widen the IRR inference deadlines for slow CPU-only vLLM, matching the
    # file-search fixtures. The shipped example ships a 300s per-step budget
    # tuned for a fast provider, but a full-context prefill (the
    # over-context truncation case forwards the complete oversized history for
    # vLLM to truncate natively) takes ~160s on a healthy CI runner and tips
    # past 300s on a slow/co-located one, surfacing as a sub-request 504. Keep
    # the production example untouched; only the test config gets the headroom.
    config = config.replace("step_timeout_ms: 300000", "step_timeout_ms: 600000")
    config = config.replace("timeout_ms: 360000", "timeout_ms: 660000")

    config = _patch_store_backend(config, db_path)
    return _persist_config(config)


def _write_ttft_config(praxis_port: int, metrics_port: int, *, backend_endpoint: str) -> str:
    """Patch the TTFT example to target the test backend and expose /metrics.

    The shipped example forwards every path to one backend and records the
    ``praxis_ai_ttft_seconds`` histogram. An ``admin`` block with a
    ``metrics_address`` listener is appended so the test can scrape that histogram
    and confirm the model label ``openai_chat_completions_request`` published for a
    native chat completion. Since praxis 0.7.4 the admin ``address`` serves only
    ``/api/*``; ``/metrics`` (and ``/healthy``, ``/ready``) moved to the separate
    ``metrics_address`` listener.
    """
    with open(TTFT_CONFIG_PATH) as f:
        config = f.read()

    config = config.replace("127.0.0.1:8080", f"127.0.0.1:{praxis_port}")
    config = config.replace("127.0.0.1:3000", backend_endpoint)

    admin_block = f'\nadmin:\n  metrics_address: "127.0.0.1:{metrics_port}"\n'
    anchor = "\ninsecure_options:\n"
    assert config.count(anchor) == 1, "TTFT example should declare insecure_options once"
    config = config.replace(anchor, admin_block + anchor, 1)

    return _persist_config(config)


def _scrape_metrics(metrics_port: int) -> str:
    """Fetch the Prometheus exposition text from the metrics endpoint."""
    response = httpx.get(f"http://127.0.0.1:{metrics_port}/metrics", timeout=5)
    response.raise_for_status()
    return response.text


def _has_ttft_sample_for_model(metrics_text: str, model: str) -> bool:
    """Whether the TTFT histogram carries a sample labeled with ``model``."""
    label = f'model="{model}"'
    return any(
        line.startswith("praxis_ai_ttft_seconds") and label in line
        for line in metrics_text.splitlines()
    )


def _read_log_tail(log_path: str, max_lines: int = 50) -> str:
    """Best-effort read of a Praxis log file's tail for error diagnostics."""
    try:
        with open(log_path) as f:
            lines = f.readlines()
    except OSError as exc:
        return f"(could not read {log_path}: {exc})"
    if not lines:
        return "(no output captured)"
    return "".join(lines[-max_lines:])


def _assert_usage(usage) -> None:
    """Assert the stable token-accounting invariants shared by providers."""
    assert usage is not None, "response should include token usage"
    assert usage.input_tokens > 0, usage
    assert usage.output_tokens > 0, usage
    assert usage.total_tokens == usage.input_tokens + usage.output_tokens, usage


def _collect_stream(stream):
    """Consume an SDK stream and return its typed events."""
    with stream:
        return list(stream)


def _assert_stream_contract(
    events,
    *,
    expected_text: str | None = None,
    require_usage: bool = True,
) -> object:
    """Validate the provider-neutral Responses SSE lifecycle."""
    assert events, "stream should emit at least one event"
    event_types = [event.type for event in events]
    assert event_types[0] == "response.created", event_types
    assert event_types[-1] in TERMINAL_RESPONSE_EVENTS, event_types
    assert event_types.count("response.created") == 1, event_types
    assert sum(t in TERMINAL_RESPONSE_EVENTS for t in event_types) == 1, event_types

    sequence_numbers = [event.sequence_number for event in events]
    assert all(isinstance(number, int) for number in sequence_numbers), sequence_numbers
    assert sequence_numbers == sorted(set(sequence_numbers)), sequence_numbers

    created = events[0].response
    terminal = events[-1].response
    assert created.id == terminal.id
    assert created.status == "in_progress"

    deltas = "".join(
        event.delta for event in events if event.type == "response.output_text.delta"
    )
    if terminal.status == "completed":
        assert "response.output_item.added" in event_types, event_types
        assert "response.output_item.done" in event_types, event_types
        assert "response.content_part.added" in event_types, event_types
        assert "response.content_part.done" in event_types, event_types
        assert "response.output_text.done" in event_types, event_types
        assert deltas.strip() == terminal.output_text.strip(), (
            deltas,
            terminal.output_text,
        )
        if expected_text is not None:
            assert expected_text in terminal.output_text, terminal.output_text
        if require_usage:
            _assert_usage(terminal.usage)

    return terminal


@qualification_profile("supporting")
def test_full_flow_config_writer_inherits_root_override(tmp_path, monkeypatch):
    """Keep the converged full-flow writer compatible with the root-run GPU worker."""
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    db_path = str(tmp_path / "responses.db")
    path = _write_full_flow_config(
        18_080,
        db_path,
        backend_endpoint=_vllm_endpoint(),
        chat_translation_model=VLLM_MODEL,
        reasoning_dialect="vllm",
        require_connector=False,
    )
    try:
        with open(path) as config_file:
            config = config_file.read()
        assert config.count("allow_root: true") == 1, config
        assert config.count("require_connector: false") == 1, config
    finally:
        os.unlink(path)


@qualification_profile("supporting")
@pytest.mark.parametrize(
    ("writer", "args", "postgres_port"),
    [
        (_write_full_flow_config, (18_080, "/unused.db"), 9999),
        (_write_full_flow_config, (18_080, "/unused.db"), 3001),
    ],
)
def test_store_url_survives_endpoint_rewrites(writer, args, postgres_port, monkeypatch):
    database_url = f"postgres://test:test@127.0.0.1:{postgres_port}/responses"
    monkeypatch.setattr(sys.modules[__name__], "DATABASE_URL", database_url)
    path = writer(*args)
    try:
        with open(path) as config_file:
            config = config_file.read()
        assert f'database_url: "{database_url}"' in config
    finally:
        os.unlink(path)


def _wait_for_proxy(
    port: int, proc: subprocess.Popen, log_path: str, timeout: float = 30.0
) -> None:
    """Wait for the listener and any asynchronous store provisioning."""
    deadline = time.monotonic() + timeout
    readiness_url = f"http://127.0.0.1:{port}/v1/responses/__praxis_readiness__"
    while time.monotonic() < deadline:
        # A fatal config/startup error makes Praxis exit before it ever binds
        # the port. Surface its logs immediately instead of waiting out the
        # full timeout with a context-free error.
        exit_code = proc.poll()
        if exit_code is not None:
            raise RuntimeError(
                f"Praxis exited with code {exit_code} before binding port {port}:\n"
                f"{_read_log_tail(log_path)}"
            )
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                pass
        except OSError:
            time.sleep(0.2)
            continue

        try:
            response = httpx.get(
                readiness_url,
                headers=TRUSTED_OWNER_HEADERS,
                timeout=0.5,
            )
        except httpx.HTTPError:
            time.sleep(0.2)
            continue
        if not (
            response.status_code == 503
            and "Persisted state is still initializing." in response.text
        ):
            return
        time.sleep(0.2)
    raise TimeoutError(
        f"Praxis did not become ready within {timeout}s on port {port}:\n"
        f"{_read_log_tail(log_path)}"
    )


# ---------------------------------------------------------------------------
# MCP Mock Server
# ---------------------------------------------------------------------------


class MCPHandler(BaseHTTPRequestHandler):
    """Mock MCP server for replies a real server cannot produce on demand.

    Every other test uses the real servers in ``mcp_sdk_server.py``.
    """

    structured_content: ClassVar[dict] = {}
    _request_count = 0

    @classmethod
    def request_count(cls) -> int:
        """Return the number of MCP requests received by this handler class."""
        return cls._request_count

    def do_POST(self):
        type(self)._request_count += 1
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        req = json.loads(body)
        method = req.get("method")
        rid = req.get("id")

        if method == "initialize":
            # Answer with the requested version when this server supports it,
            # as MCP lifecycle negotiation requires.
            requested = (req.get("params") or {}).get("protocolVersion")
            supported = {"2025-03-26", "2025-06-18"}
            self._json_rpc(
                rid,
                {
                    "protocolVersion": requested if requested in supported else "2025-06-18",
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "weather-mock", "version": "0.1.0"},
                },
            )
        elif method == "notifications/initialized":
            self.send_response(202)
            self.end_headers()
        elif method == "tools/list":
            self._json_rpc(
                rid,
                {
                    "tools": [
                        {
                            "name": "get_weather",
                            "description": "Get current weather for a city",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                                "additionalProperties": False,
                            },
                        },
                    ]
                },
            )
        elif method == "tools/call":
            self._json_rpc(rid, {"content": [], "structuredContent": self.structured_content})
        else:
            self._json_rpc(
                rid,
                None,
                error={"code": -32601, "message": f"unknown method: {method}"},
            )

    def _json_rpc(self, rid, result, error=None):
        resp = {"jsonrpc": "2.0", "id": rid}
        if error:
            resp["error"] = error
        else:
            resp["result"] = result
        payload = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt, *args):
        pass


class McpInvalidArgsBackendHandler(BaseHTTPRequestHandler):
    """Deterministic native Responses backend that drives one schema-invalid
    MCP tool call, then a final message once the gateway rejects it.

    The handler is stateless: it replies based on whether the forwarded input
    already carries the rejection (a ``function_call_output``), so it needs no
    request counter and tolerates retries. On the first turn it emits a
    ``function_call`` to the resolved ``get_weather`` function tool with a
    type-invalid ``city`` argument; ``openai_mcp_connector`` must reject it against
    the advertised ``inputSchema`` before any outbound ``tools/call``.
    """

    # ``city`` must be a string per the advertised schema; a number violates it,
    # so the gateway rejects it before dispatch.
    call_arguments: ClassVar[dict] = {"city": 42}
    final_text: ClassVar[str] = "I passed the wrong type; let me correct it."

    @staticmethod
    def _encoded_tool(request_body: dict) -> str:
        """The one function tool the resolver advertised for the MCP entry."""
        (tool,) = request_body["tools"]
        return tool["name"]

    @staticmethod
    def _already_rejected(request_body: dict) -> bool:
        """True once the loop has fed the rejection back for a second turn."""
        items = request_body.get("input")
        if not isinstance(items, list):
            return False
        return any(
            isinstance(item, dict) and item.get("type") == "function_call_output"
            for item in items
        )

    def _output(self, request_body):
        if self._already_rejected(request_body):
            output = [
                {
                    "id": "msg_mcp_invalid_final",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": self.final_text}],
                }
            ]
        else:
            output = [
                {
                    "id": "fc_mcp_invalid_1",
                    "type": "function_call",
                    "call_id": "call_mcp_invalid_1",
                    "name": self._encoded_tool(request_body),
                    "arguments": json.dumps(self.call_arguments),
                    "status": "completed",
                }
            ]

        return output

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        request_body = json.loads(body) if body else {}

        output = self._output(request_body)
        response = {
            "id": f"resp_mcp_invalid_{time.time_ns()}",
            "object": "response",
            "created_at": int(time.time()),
            "model": request_body.get("model", VLLM_MODEL),
            "status": "completed",
            "output": output,
        }
        if request_body.get("stream"):
            events = [
                {"type": "response.created", "sequence_number": 0,
                 "response": {**response, "status": "in_progress", "output": []}},
            ]
            for index, item in enumerate(output):
                events.extend([
                    {"type": "response.output_item.added", "sequence_number": len(events),
                     "output_index": index, "item": item},
                    {"type": "response.output_item.done", "sequence_number": len(events) + 1,
                     "output_index": index, "item": item},
                ])
            events.append({"type": "response.completed", "sequence_number": len(events),
                           "response": response})
            payload = b"".join(
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
                for event in events
            )
            content_type = "text/event-stream"
        else:
            payload = json.dumps(response).encode()
            content_type = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()

    def log_message(self, fmt, *args):
        pass


class McpSequentialBackendHandler(McpInvalidArgsBackendHandler):
    """Emit one advertised MCP tool per round after receiving the prior result."""

    final_text = "Both tools completed."

    def _output(self, request_body):
        assert request_body["parallel_tool_calls"] is False
        inputs = request_body["input"]
        if isinstance(inputs, str):
            inputs = []
        results = {
            item["call_id"]: item["output"]
            for item in inputs
            if item["type"] == "function_call_output"
        }
        if "call_get_time" in results:
            assert "12:00 PM" in results["call_get_time"]
            return super()._output(request_body)
        tool_name = "get_weather"
        if "call_get_weather" in results:
            assert "72F and sunny" in results["call_get_weather"]
            tool_name = "get_time"
        advertised_name = next(
            tool["name"]
            for tool in request_body["tools"]
            if tool["type"] == "function" and tool["name"].endswith(tool_name)
        )
        return [
            {
                "id": f"fc_{tool_name}",
                "type": "function_call",
                "call_id": f"call_{tool_name}",
                "name": advertised_name,
                "arguments": json.dumps({"city": "Paris"}),
                "status": "completed",
            }
        ]


class OversizedStructuredMCPHandler(MCPHandler):
    """A structured-only result that exceeds the full-flow dispatch allowance."""

    structured_content: ClassVar[dict] = {"payload": "x" * 2_097_152}

    def _json_rpc(self, rid, result, error=None):
        try:
            super()._json_rpc(rid, result, error)
        except (BrokenPipeError, ConnectionResetError):
            # The proxy can close the callout as soon as its byte cap is exceeded.
            pass


class McpStructuredResultBackendHandler(McpInvalidArgsBackendHandler):
    """Scripts one valid ``get_weather`` call, then a final message."""

    call_arguments: ClassVar[dict] = {"city": "Paris"}
    final_text: ClassVar[str] = "done"
    request_count = 0
    captured_requests: ClassVar[list[dict]] = []

    def _output(self, request_body):
        type(self).captured_requests.append(request_body)
        return super()._output(request_body)

    def do_POST(self):
        type(self).request_count += 1
        super().do_POST()


class BraveSearchHandler(BaseHTTPRequestHandler):
    """Mock Brave Search API returning canned results.

    Counts every dispatched query so tests can assert the web-search
    provider is invoked exactly once per agentic round. Captures request
    headers so country-forwarding tests can assert ``X-Loc-Country``.
    """

    #: Total queries served across all instances since the last reset.
    request_count = 0
    response_code = 200
    successful_requests_remaining: ClassVar[int | None] = None
    #: Results served after the canned result, e.g. off-domain URLs.
    extra_results: ClassVar[list[dict[str, str]]] = []

    @classmethod
    def reset(cls):
        cls.request_count = 0
        cls.response_code = 200
        cls.successful_requests_remaining = None
        cls.extra_results = []
        cls.request_paths.clear()
        cls.request_headers.clear()

    request_paths: ClassVar[list[str]] = []
    #: Lower-cased header maps for each dispatched query (issue #1769).
    request_headers: ClassVar[list[dict[str, str]]] = []

    def do_GET(self):
        type(self).request_paths.append(self.path)
        type(self).request_headers.append(
            {key.lower(): value for key, value in self.headers.items()}
        )
        BraveSearchHandler.request_count += 1
        response_code = BraveSearchHandler.response_code
        if (
            response_code == 200
            and BraveSearchHandler.successful_requests_remaining is not None
        ):
            if BraveSearchHandler.successful_requests_remaining > 0:
                BraveSearchHandler.successful_requests_remaining -= 1
            else:
                response_code = 503
        if response_code != 200:
            self.send_response(response_code)
            self.end_headers()
            return
        payload = json.dumps(
            {
                "web": {
                    "results": [
                        {
                            "title": "Mock Search Result",
                            "url": "https://example.com/mock",
                            "description": "A mock search result for testing",
                        },
                        *BraveSearchHandler.extra_results,
                    ]
                }
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt, *args):
        pass


class NemoGuardrailsHandler(BaseHTTPRequestHandler):
    """Passing NeMo `/v1/checks` mock used by the full-flow SDK tests."""

    #: Total `/v1/checks` requests served across all instances since the last reset.
    request_count: ClassVar[int] = 0
    requests: ClassVar[list[dict[str, Any]]] = []
    lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def reset(cls):
        with cls.lock:
            cls.requests.clear()
            cls.request_count = 0

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        with self.lock:
            type(self).requests.append(json.loads(body))
            type(self).request_count += 1
        payload = json.dumps({"status": "passed", "content": "safe"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt, *args):
        pass


class CompactionHandler(BaseHTTPRequestHandler):
    """Deterministic Chat Completions summarizer for compaction tests."""

    requests: ClassVar[list[dict]] = []

    transports: ClassVar[list[tuple[str, str | None, str | None]]] = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        type(self).transports.append(
            (self.path, self.headers.get("x-summarizer"), self.headers.get("Authorization"))
        )
        type(self).requests.append(json.loads(body))
        payload = json.dumps(
            {
                "id": "chatcmpl_compaction_test",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": VLLM_MODEL,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": ("The persistent marker is COMPACT-KEEP-7412."),
                        },
                    }
                ],
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt, *args):
        pass


class ChatCaptureHandler(BaseHTTPRequestHandler):
    """Capturing mock Chat Completions backend for reasoning-replay tests.

    Records each request body and returns a fixed, properly framed completion
    so a test can assert on exactly what the proxy forwards upstream without
    depending on live vLLM or model output.
    """

    captured_bodies: ClassVar[list[dict]] = []
    stream_deltas: ClassVar[list[dict]] = []
    raw_stream: ClassVar[bytes | None] = None
    # When set, replaces the default single-choice array of the finite
    # (non-streaming) response so a test can script alternative shapes.
    finite_choices: ClassVar[list[dict] | None] = None
    finite_usage: ClassVar[dict | None] = None

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        if body:
            try:
                type(self).captured_bodies.append(json.loads(body))
            except json.JSONDecodeError:
                pass
        if body and json.loads(body).get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            if type(self).raw_stream is not None:
                self.wfile.write(type(self).raw_stream)
                self.wfile.flush()
                return
            for delta in type(self).stream_deltas:
                chunk = {
                    "id": "chatcmpl_reasoning_capture", "object": "chat.completion.chunk",
                    "model": VLLM_MODEL, "choices": [{"index": 0, "delta": delta}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
            self.wfile.flush()
            return
        choices = type(self).finite_choices or [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "reasoning": "I picked 42.",
                },
            }
        ]
        payload = json.dumps(
            {
                "id": "chatcmpl_reasoning_capture",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": VLLM_MODEL,
                "choices": choices,
                "usage": type(self).finite_usage
                if type(self).finite_usage is not None
                else {
                    "prompt_tokens": 12,
                    "completion_tokens": 1,
                    "total_tokens": 13,
                },
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt, *args):
        pass


WITNESS_IMAGE_INPUT = [
    {
        "role": "user",
        "content": [
            {"type": "input_image", "image_url": "https://example.test/image.png", "detail": "auto"}
        ],
    }
]


class ResponsesWitnessHandler(BaseHTTPRequestHandler):
    """Recording shim that sits between Praxis and the inference backend.

    Captures the JSON body of every request the backend receives, then forwards
    it transparently and streams the response back so the full
    native Responses pipeline still completes. The synthetic
    ``sdk-conversation-stream`` model returns deterministic native responses
    for Conversation append tests. Tests use the captured bodies to assert on
    what the proxy actually forwards upstream after its rewrites.
    """

    forwarded_bodies: ClassVar[list[dict]] = []
    concurrent_barrier: ClassVar[threading.Barrier | None] = None
    terminal_gate: ClassVar[threading.Event | None] = None
    tool_round_count: ClassVar[int] = 0

    def log_message(self, fmt, *args):
        pass

    def _forward(self):
        """Capture the request and serve a synthetic or forwarded response."""
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        request_body = None
        if body:
            try:
                request_body = json.loads(body)
                type(self).forwarded_bodies.append(request_body)
            except json.JSONDecodeError:
                pass
        if request_body and request_body.get("background") is True:
            self._send_background_response(request_body)
            return
        if request_body and (
            request_body.get("prompt") is not None
            or request_body.get("previous_input_messages")
            or request_body.get("input") == WITNESS_IMAGE_INPUT
            or "access_programs" in request_body
            or any(tool.get("type") == "code_interpreter" for tool in (request_body.get("tools") or []))
        ):
            self._send_provider_owned_response(request_body)
            return
        if request_body and request_body.get("model") in {
            "sdk-conversation-stream",
            "sdk-conversation-tool-stream",
        }:
            self._send_conversation_response(request_body)
            return
        headers = {
            k: v
            for k, v in self.headers.items()
            if k.lower() not in ("host", "content-length")
        }
        url = f"{VLLM_BASE_URL.rstrip('/')}{self.path}"
        # Match the widened IRR/SDK deadlines: the over-context truncation test
        # forwards a full ~context-length prompt that vLLM prefills on CPU, which
        # can run past 300s on a slow runner. A 300s cap here would drop the
        # upstream connection mid-prefill and surface as a spurious 502 before
        # the backend ever applies its context policy.
        with httpx.Client(timeout=600.0) as client:
            with client.stream(
                self.command, url, headers=headers, content=body
            ) as upstream:
                self.send_response(upstream.status_code)
                for key, value in upstream.headers.items():
                    if key.lower() in (
                        "transfer-encoding",
                        "content-length",
                        "connection",
                    ):
                        continue
                    self.send_header(key, value)
                self.end_headers()
                for chunk in upstream.iter_raw():
                    if chunk:
                        self.wfile.write(chunk)
                        self.wfile.flush()

    def _send_background_response(self, request_body):
        """Serve a provider-owned background create response."""
        response = {
            "id": f"resp_sdk_background_{time.time_ns()}",
            "object": "response",
            "created_at": int(time.time()),
            "model": request_body.get("model", "gpt-5"),
            "status": "queued",
            "background": True,
            "output": [],
        }

        if request_body.get("stream"):
            created = {**response, "status": "in_progress"}
            completed = {**response, "status": "completed"}
            events = [
                {
                    "type": "response.created",
                    "sequence_number": 0,
                    "response": created,
                },
                {
                    "type": "response.completed",
                    "sequence_number": 1,
                    "response": completed,
                },
            ]
            payload = b"".join(
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
                for event in events
            ) + b"data: [DONE]\n\n"
            content_type = "text/event-stream"
        else:
            payload = json.dumps(response).encode()
            content_type = "application/json"

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()

    def _send_provider_owned_response(self, request_body):
        """Serve a deterministic response for OpenAI-owned capabilities."""
        response = {
            "id": f"resp_sdk_prompt_{time.time_ns()}",
            "object": "response",
            "created_at": int(time.time()),
            "model": request_body.get("model", "gpt-5"),
            "status": "completed",
            "background": False,
            "output": [],
        }

        if request_body.get("stream"):
            created = {**response, "status": "in_progress"}
            events = [
                {
                    "type": "response.created",
                    "sequence_number": 0,
                    "response": created,
                },
                {
                    "type": "response.completed",
                    "sequence_number": 1,
                    "response": response,
                },
            ]
            payload = b"".join(
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
                for event in events
            ) + b"data: [DONE]\n\n"
            content_type = "text/event-stream"
        else:
            payload = json.dumps(response).encode()
            content_type = "application/json"

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()

    def _send_conversation_response(self, request_body):
        """Serve native Responses without a model so append/hydration is deterministic."""
        request_input = json.dumps(request_body.get("input"))
        leading_bom = "STREAM-LEADING-BOM-1546" in request_input
        local_tool_limit = "STREAM-LOCAL-DELETE-410" in request_input
        web_call_limit = "STREAM-WEB-LIMIT-410" in request_input
        tool_model = request_body["model"] == "sdk-conversation-tool-stream"
        if tool_model:
            type(self).tool_round_count += 1
        tool_first_round = tool_model and type(self).tool_round_count == 1
        if "STREAM-CONCURRENT-410" in request_input:
            barrier = type(self).concurrent_barrier
            assert barrier is not None
            barrier.wait(timeout=15)
        response_id = f"resp_sdk_conv_{time.time_ns()}"
        response = {
            "id": response_id,
            "object": "response",
            "created_at": int(time.time()),
            "model": request_body["model"],
            "status": "completed",
            "output": (
                [
                    {
                        "id": f"ws_{response_id}",
                        "type": "web_search_call",
                        "status": "completed",
                        "action": {"type": "search", "queries": ["test"]},
                    }
                ]
                if local_tool_limit or tool_first_round
                else [
                    {
                        "id": f"msg_{response_id}",
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "SDK tool answer" if tool_model else "SDK streamed turn",
                            }
                        ],
                    }
                ]
            ),
        }
        if web_call_limit:
            # The full-flow example allows 32 web calls per round. A completed
            # upstream snapshot with 33 calls makes IRR emit an SSE error in
            # place of the deferred response.completed terminal.
            response["output"] = [
                {
                    "id": f"ws_{response_id}_{index}",
                    "type": "web_search_call",
                    "status": "completed",
                    "action": {"type": "search", "queries": ["test"]},
                }
                for index in range(33)
            ]
        if request_body.get("stream"):
            created = {**response, "status": "in_progress", "output": []}
            if web_call_limit:
                # Exceed the one-byte replay limit plus decoder headroom before
                # IRR replaces the held completed terminal with an SSE error.
                created["instructions"] = "x" * 3072
            frames = [
                {"type": "response.created", "sequence_number": 0, "response": created},
                {"type": "response.completed", "sequence_number": 1, "response": response},
            ]
            if leading_bom:
                encoded_frames = [
                    f"data: {json.dumps(event)}\n\n".encode() for event in frames
                ]
            else:
                encoded_frames = [
                    f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
                    for event in frames
                ]
            payload = (
                (b"\xef\xbb\xbf" if leading_bom else b"")
                + b"".join(encoded_frames)
                + b"data: [DONE]\n\n"
            )
            content_type = "text/event-stream"
        else:
            payload = json.dumps(response).encode()
            content_type = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if request_body.get("stream") and (
            "STREAM-DELETE-410" in request_input
            or "STREAM-DISCONNECT-410" in request_input
            or local_tool_limit
        ):
            self.wfile.write(encoded_frames[0])
            self.wfile.flush()
            gate = type(self).terminal_gate
            assert gate is not None
            assert gate.wait(timeout=15), "test did not release the terminal event"
            self.wfile.write(encoded_frames[1] + b"data: [DONE]\n\n")
        else:
            self.wfile.write(payload)
        self.wfile.flush()

    def do_POST(self):
        self._forward()

    def do_GET(self):
        self._forward()


class NativeCompactionBackendHandler(BaseHTTPRequestHandler):
    """Deterministic native Responses backend for SDK rehydration coverage."""

    requests: ClassVar[list[dict]] = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        request_body = json.loads(body)
        type(self).requests.append(request_body)
        request_number = len(type(self).requests)
        output = []
        if request_number == 1:
            output = [
                {
                    "type": "compaction",
                    "id": "cmp_provider_sdk",
                    "encrypted_content": "provider-opaque-state",
                }
            ]
        payload = json.dumps(
            {
                "id": f"resp_provider_compaction_sdk_{request_number}",
                "object": "response",
                "created_at": 1,
                "model": VLLM_MODEL,
                "status": "completed",
                "output": output,
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt, *args):
        pass


class OversizedCallIdBackendHandler(BaseHTTPRequestHandler):
    """Native Responses backend scripting one MCP call with an escaping id.

    Issue #1400: a provider-emitted ``call_id`` at the raw-byte bound but whose
    JSON-serialized fallback exceeds the retained reservation must fail closed
    before an approval is persisted or the tool executes. Real vLLM cannot be
    forced to emit such an id, so this handler scripts deterministic output.
    """

    request_count: ClassVar[int] = 0

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        if length:
            self.rfile.read(length)
        type(self).request_count += 1
        payload = json.dumps(
            {
                "id": "resp_oversized_call_id",
                "object": "response",
                "created_at": 1,
                "model": VLLM_MODEL,
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc_oversized_call_id",
                        "call_id": "\0" * 128,
                        "name": "weather__weather_get_weather",
                        "arguments": json.dumps({"city": "Paris"}),
                        "status": "completed",
                    }
                ],
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class MalformedApplyPatchBackendHandler(BaseHTTPRequestHandler):
    """Native Responses backend scripting a grammar-violating ``apply_patch`` call.

    Live vLLM's constrained decoding cannot be forced to emit a backend call
    that violates the pinned ``apply_patch`` grammar, so this handler scripts
    one deterministically to exercise the buffered lossy-restore 502
    (``openai_client_tool_compat``'s ``reject_lossy_restore``).
    """

    request_count: ClassVar[int] = 0

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        if length:
            self.rfile.read(length)
        type(self).request_count += 1
        payload = json.dumps(
            {
                "id": "resp_malformed_apply_patch",
                "object": "response",
                "created_at": 1,
                "model": VLLM_MODEL,
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc_malformed_apply_patch",
                        "call_id": "call_malformed_apply_patch",
                        "name": "apply_patch",
                        "arguments": json.dumps({"input": "not a patch at all"}),
                        "status": "completed",
                    }
                ],
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class SimulatorBackendHandler(BaseHTTPRequestHandler):
    """Record Praxis requests and script hosted-tool Chat responses.

    ``llm-d-inference-sim`` does not deterministically select a tool for
    ``tool_choice=auto`` or stop selecting tools after a result. For the two
    translated hosted tools exercised in simulator mode, this handler acts as
    the backend and returns a deterministic tool call followed by assistant
    text. It never rewrites or re-serializes the request Praxis sent. All other
    requests, including native Responses requests, are forwarded byte-for-byte
    to the simulator.
    """

    recorded_requests: ClassVar[list[tuple[str, dict[str, Any]]]] = []
    web_search_queries: ClassVar[list[str]] = []
    web_search_multi_query_call: ClassVar[bool] = False

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        request_body = json.loads(body)
        type(self).recorded_requests.append((self.path, request_body))

        annotation_fixture = self._scripted_annotation_response(request_body)
        if annotation_fixture is not None:
            self._send_json_response(annotation_fixture)
            return

        scripted_tool = self._scripted_tool_name(request_body)
        if scripted_tool is not None:
            self._send_scripted_chat_response(request_body, scripted_tool)
            return
        if self._wants_service_tier_response(request_body):
            self._send_service_tier_chat_response(request_body)
            return

        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in ("host", "content-length")
        }
        url = f"{VLLM_BASE_URL.rstrip('/')}{self.path}"
        with httpx.Client(timeout=300.0) as client:
            with client.stream(
                self.command, url, headers=headers, content=body
            ) as upstream:
                self.send_response(upstream.status_code)
                for key, value in upstream.headers.items():
                    if key.lower() in (
                        "transfer-encoding",
                        "content-length",
                        "connection",
                    ):
                        continue
                    self.send_header(key, value)
                self.end_headers()
                for chunk in upstream.iter_raw():
                    if chunk:
                        self.wfile.write(chunk)
                        self.wfile.flush()

    def _scripted_annotation_response(
        self, request_body: dict[str, Any]
    ) -> dict[str, Any] | None:
        if not self.path.rstrip("/").endswith("/v1/chat/completions"):
            return None
        messages = request_body.get("messages", [])
        marker_message = next(
            (
                message
                for message in messages
                if isinstance(message, dict)
                and message.get("role") == "user"
                and message.get("content")
                in ("SDK-CITATION-FIXTURE", "SDK-NULL-ANNOTATIONS-FIXTURE")
            ),
            None,
        )
        if marker_message is None:
            return None

        citation_case = marker_message["content"] == "SDK-CITATION-FIXTURE"
        message: dict[str, Any] = {"role": "assistant", "content": "Source"}
        if citation_case:
            message["annotations"] = [
                {
                    "type": "url_citation",
                    "url_citation": {
                        "start_index": 0.0,
                        "end_index": 6.0,
                        "url": "https://example.com/source",
                        "title": "Example source",
                        "provider_metadata": {"source_id": "search-1"},
                    },
                }
            ]
        else:
            message["annotations"] = None

        return {
            "id": f"chatcmpl_annotations_{time.time_ns()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request_body.get("model", VLLM_MODEL),
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            },
        }

    def _send_json_response(self, response_body: dict[str, Any]) -> None:
        payload = json.dumps(response_body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _scripted_tool_name(self, request_body: dict[str, Any]) -> str | None:
        if not self.path.rstrip("/").endswith("/v1/chat/completions"):
            return None

        tool_names = [
            tool.get("function", {}).get("name")
            for tool in request_body.get("tools", [])
            if isinstance(tool, dict) and tool.get("type") == "function"
        ]
        for hosted_tool in ("web_search", "file_search"):
            if hosted_tool in tool_names:
                return hosted_tool
        return None

    def _wants_service_tier_response(self, request_body: dict[str, Any]) -> bool:
        if not self.path.rstrip("/").endswith("/v1/chat/completions"):
            return False
        return any(
            message.get("content") == "STREAM-SERVICE-TIER-1549"
            for message in request_body.get("messages", [])
            if isinstance(message, dict)
        )

    def _send_service_tier_chat_response(self, request_body: dict[str, Any]) -> None:
        completion_id = f"chatcmpl_service_tier_{time.time_ns()}"
        chunks = [
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": request_body.get("model", VLLM_MODEL),
                "choices": [{"index": 0, "delta": {"role": "assistant"}}],
            },
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": request_body.get("model", VLLM_MODEL),
                "service_tier": "scale",
                "choices": [{"index": 0, "delta": {"content": "Service tier recorded"}}],
            },
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": request_body.get("model", VLLM_MODEL),
                "service_tier": "scale",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
        ]
        payload = b"".join(
            f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks
        ) + b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_scripted_chat_response(
        self, request_body: dict[str, Any], tool_name: str
    ) -> None:
        messages = request_body.get("messages", [])
        has_tool_result = any(
            message.get("role") == "tool"
            for message in messages
            if isinstance(message, dict)
        )
        if has_tool_result:
            tool_results = [
                message.get("content", "")
                for message in messages
                if isinstance(message, dict) and message.get("role") == "tool"
            ]
            message = {
                "role": "assistant",
                "content": "Tool result received: " + " ".join(tool_results),
            }
            finish_reason = "stop"
        else:
            queries = (
                SimulatorBackendHandler.web_search_queries
                if tool_name == "web_search"
                and SimulatorBackendHandler.web_search_queries
                else [
                    "latest Praxis Proxy release"
                    if tool_name == "web_search"
                    else "Praxis marker"
                ]
            )
            if (
                tool_name == "web_search"
                and SimulatorBackendHandler.web_search_multi_query_call
            ):
                tool_calls = [
                    {
                        "id": f"call_simulator_{tool_name}",
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps({"queries": queries}),
                        },
                    }
                ]
            else:
                tool_calls = [
                    {
                        "id": (
                            f"call_simulator_{tool_name}_{index}"
                            if len(queries) > 1
                            else f"call_simulator_{tool_name}"
                        ),
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps({"query": query}),
                        },
                    }
                    for index, query in enumerate(queries)
                ]
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": tool_calls,
            }
            finish_reason = "tool_calls"

        completion = {
            "id": f"chatcmpl_simulator_{time.time_ns()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request_body.get("model", VLLM_MODEL),
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 10,
                "total_tokens": 20,
            },
        }
        payload = json.dumps(completion).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def _assert_simulator_auto_tool_round(
    request_start: int,
    *,
    tool_name: str,
) -> None:
    """Assert the exact Chat requests Praxis emitted for a scripted round."""
    recorded = [
        body
        for path, body in SimulatorBackendHandler.recorded_requests[request_start:]
        if path.rstrip("/").endswith("/v1/chat/completions")
        and any(
            tool.get("function", {}).get("name") == tool_name
            for tool in body.get("tools", [])
            if isinstance(tool, dict)
        )
    ]
    assert len(recorded) == 2, (
        f"expected exactly two {tool_name} Chat requests; got {recorded}"
    )
    first, reentry = recorded

    description, max_length = {
        "web_search": ("Search the web for up-to-date information.", 4_096),
        "file_search": (
            "Search the configured vector stores for relevant files.",
            65_536,
        ),
    }[tool_name]
    if tool_name == "web_search":
        parameters = {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": max_length,
                    },
                    "minItems": 1,
                    "maxItems": 64,
                }
            },
            "required": ["queries"],
            "additionalProperties": False,
        }
    else:
        parameters = {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": max_length,
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        }
    expected_tools = [
        {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": description,
                "parameters": parameters,
                "strict": True,
            },
        }
    ]

    for round_name, request_body in (("first", first), ("re-entry", reentry)):
        assert request_body.get("tool_choice") == "auto", (
            f"{round_name} request must preserve tool_choice='auto'; "
            f"got {request_body.get('tool_choice')!r} in {request_body}"
        )
        assert request_body.get("tools") == expected_tools, (
            f"{round_name} request has incorrect declared tools: {request_body}"
        )

    first_roles = [message.get("role") for message in first.get("messages", [])]
    reentry_roles = [
        message.get("role") for message in reentry.get("messages", [])
    ]
    assert "tool" not in first_roles, first
    assert "tool" in reentry_roles, reentry


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def backend_endpoint():
    """Return the live backend or the recording simulator backend."""
    if VLLM_TEST_BACKEND == "live":
        yield _vllm_endpoint()
        return

    SimulatorBackendHandler.recorded_requests = []
    port = _free_port()
    server = HTTPServer(("127.0.0.1", port), SimulatorBackendHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"127.0.0.1:{port}"
    finally:
        server.shutdown()
        thread.join()


@pytest.fixture(scope="session")
def praxis_proxy(tmp_path_factory, request, backend_endpoint):
    """Start a Praxis proxy backed by vLLM for the test session."""
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("responses")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(port, db_path, backend_endpoint=backend_endpoint)
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False

    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def ttft_proxy(tmp_path_factory, request, backend_endpoint):
    """Start a Praxis proxy on the TTFT example with the /metrics endpoint exposed.

    Native ``POST /v1/chat/completions`` is forwarded straight to the backend, so
    ``openai_chat_completions_request`` publishes the request model for the
    ``time_to_first_token`` histogram. Yields the proxy and admin (metrics) ports.
    """
    port = _free_port()
    metrics_port = _free_port()
    log_dir = tmp_path_factory.mktemp("ttft")
    config_path = _write_ttft_config(port, metrics_port, backend_endpoint=backend_endpoint)
    binary = _find_binary()

    log_path = str(log_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False

    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port, metrics_port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(f"\n=== TTFT proxy Praxis logs ===\n{f.read()}", file=sys.stderr)
        os.unlink(config_path)


@pytest.fixture(scope="session")
def compression_proxy(tmp_path_factory, request, backend_endpoint):
    """Start a Praxis proxy whose response store has zstd compression enabled."""
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("responses-compression")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(port, db_path, compression=True, backend_endpoint=backend_endpoint)
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False

    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Compression store Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def chat_streaming_proxy(tmp_path_factory, request, backend_endpoint):
    """Start the shared full-flow gateway on its Chat-translation route.

    The full-flow router binds model ``vllm-chat`` to the Chat Completions
    backend, so every request on this fixture must send ``CHAT_TRANSLATION_MODEL``
    to reach ``openai_responses_to_chat_completions``. ``chat_translation_model``
    retargets the managed Chat-translation alias (instance A) at the model the
    live Chat backend actually serves so the rewritten name is accepted.
    """
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("responses-chat-streaming")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=backend_endpoint,
        chat_translation_model=VLLM_MODEL,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False

    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Chat streaming Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def reasoning_proxy(tmp_path_factory, request):
    """Start the reasoning-dialect example against live vLLM."""
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("responses-reasoning")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=_vllm_endpoint(),
        chat_translation_model=VLLM_MODEL,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False

    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Reasoning Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def client_tool_compat_proxy(tmp_path_factory, request):
    """Start the client-tool-compat example against live vLLM."""
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("client-tool-compat")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=_vllm_endpoint(),
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False

    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Client tool compat Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def client_tool_compat_client(client_tool_compat_proxy):
    """Return an SDK client using the client-tool-compat pipeline."""
    return _make_openai_client(
        client_tool_compat_proxy, default_headers=TRUSTED_OWNER_HEADERS
    )


@pytest.fixture(scope="session")
def client_tool_compat_malformed_client(tmp_path_factory, request):
    """Run the client-tool-compat pipeline against a backend scripting a
    grammar-violating ``apply_patch`` call, instead of live vLLM."""
    MalformedApplyPatchBackendHandler.request_count = 0
    backend_port = _free_port()
    backend = HTTPServer(("127.0.0.1", backend_port), MalformedApplyPatchBackendHandler)
    thread = threading.Thread(target=backend.serve_forever, daemon=True)
    thread.start()

    port = _free_port()
    db_dir = tmp_path_factory.mktemp("client-tool-compat-malformed")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port, db_path, backend_endpoint=f"127.0.0.1:{backend_port}"
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False
    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield _make_openai_client(port, default_headers=TRUSTED_OWNER_HEADERS)
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        backend.shutdown()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Malformed apply_patch Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def client_tool_compat_chat_proxy(tmp_path_factory, request):
    """Start the composed client-tool-compat + Chat Completions example (#1206)."""
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("client-tool-compat-chat")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=_vllm_endpoint(),
        chat_translation_model=VLLM_MODEL,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False

    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Client tool compat (Chat) Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def client_tool_compat_chat_client(client_tool_compat_chat_proxy):
    """Return an SDK client using the composed compat + Chat Completions pipeline."""
    return _make_openai_client(
        client_tool_compat_chat_proxy, default_headers=TRUSTED_OWNER_HEADERS
    )


@pytest.fixture(scope="session")
def compaction_server():
    """Start a deterministic summarization backend for compact callouts."""
    port = _free_port()
    server = HTTPServer(("127.0.0.1", port), CompactionHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield port
    server.shutdown()


@pytest.fixture(scope="session")
def compact_proxy(tmp_path_factory, request, compaction_server):
    """Start the compact example against inference and the mock summarizer."""
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("responses-compact")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        compact_inference_port=compaction_server,
        compact_default_model=VLLM_MODEL,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False
    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Compact Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


def _witness_proxy_session(
    tmp_path_factory, request, search_port=None, max_event_bytes=None, nemo_port=None
):
    """Start a proxy whose native backend is a recording shim in front of vLLM.

    Shared generator body for the witness fixtures. Yields ``(client,
    forwarded_bodies)`` where ``forwarded_bodies`` accumulates the JSON bodies
    the vLLM Responses backend receives, letting a test assert on the request
    the proxy actually forwards upstream after its rewrites.
    """
    ResponsesWitnessHandler.forwarded_bodies = []
    ResponsesWitnessHandler.tool_round_count = 0
    forwarded = ResponsesWitnessHandler.forwarded_bodies
    backend_port = _free_port()
    server = ThreadingHTTPServer(("127.0.0.1", backend_port), ResponsesWitnessHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    port = _free_port()
    db_dir = tmp_path_factory.mktemp("responses-witness")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=f"127.0.0.1:{backend_port}",
        search_port=search_port,
        nemo_port=nemo_port,
        max_event_bytes=max_event_bytes,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False
    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        client = _make_openai_client(port, default_headers=TRUSTED_OWNER_HEADERS)
        yield client, forwarded
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        server.shutdown()
        ResponsesWitnessHandler.concurrent_barrier = None
        ResponsesWitnessHandler.terminal_gate = None
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Witness backend Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture()
def witness_backend_client(tmp_path_factory, request):
    """Function-scoped witness proxy with the stock rehydrate config."""
    yield from _witness_proxy_session(tmp_path_factory, request)


@pytest.fixture()
def witness_backend_tool_client(tmp_path_factory, request, nemo_guardrails_server):
    """Witness proxy whose IRR tool-result guardrail has a reachable NeMo endpoint.

    A request-side tool-limit completion still produces a (failed) tool result
    that the full-flow guardrail screens before re-entry, so the phase needs a
    live endpoint even though no hosted search is dispatched.
    """
    yield from _witness_proxy_session(
        tmp_path_factory, request, nemo_port=nemo_guardrails_server
    )


@pytest.fixture()
def witness_tool_client(tmp_path_factory, request, search_server, nemo_guardrails_server):
    """Full-flow witness with a deterministic hosted web-search endpoint."""
    yield from _witness_proxy_session(
        tmp_path_factory, request, search_server, nemo_port=nemo_guardrails_server
    )


@pytest.fixture()
def witness_replay_limited_tool_client(
    tmp_path_factory, request, search_server, nemo_guardrails_server
):
    """Hosted web-search witness whose Response replay limit is one byte."""
    yield from _witness_proxy_session(
        tmp_path_factory,
        request,
        search_server,
        max_event_bytes=1,
        nemo_port=nemo_guardrails_server,
    )


@pytest.fixture()
def provider_compaction_client(tmp_path_factory, request):
    """Function-scoped native Responses backend with a provider compaction."""
    NativeCompactionBackendHandler.requests = []
    requests = NativeCompactionBackendHandler.requests
    backend_port = _free_port()
    server = HTTPServer(("127.0.0.1", backend_port), NativeCompactionBackendHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    port = _free_port()
    db_dir = tmp_path_factory.mktemp("responses-provider-compaction")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port, db_path, backend_endpoint=f"127.0.0.1:{backend_port}"
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False
    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        client = _make_openai_client(port, default_headers=TRUSTED_OWNER_HEADERS)
        yield client, requests
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        server.shutdown()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Provider compaction Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


def _reasoning_capture_session(
    tmp_path_factory,
    request,
    *,
    pre_routing_filter=True,
    reasoning_dialect=None,
    translation_only=False,
):
    """Start the reasoning example with a capturing mock Chat backend.

    Yields ``(client, captured_bodies)`` where ``captured_bodies`` accumulates
    the Chat Completions request bodies the backend receives. A mock backend
    (rather than live vLLM) keeps the assertion deterministic and independent of
    model output: the test checks the assistant reasoning field forwarded upstream.
    """
    ChatCaptureHandler.captured_bodies = []
    ChatCaptureHandler.stream_deltas = [{"reasoning": "I picked "}, {"reasoning_content": "42."}]
    ChatCaptureHandler.finite_choices = None
    ChatCaptureHandler.finite_usage = None
    ChatCaptureHandler.raw_stream = None
    captured = ChatCaptureHandler.captured_bodies
    backend_port = _free_port()
    server = HTTPServer(("127.0.0.1", backend_port), ChatCaptureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    port = _free_port()
    db_dir = tmp_path_factory.mktemp("responses-reasoning-capture")
    db_path = str(db_dir / "responses.db")
    # Converged onto full-flow-agentic.yaml: the binding router maps model
    # "vllm-chat" (CHAT_TRANSLATION_MODEL) to the Chat Completions backend, and
    # model-rewrite then rewrites that body model to VLLM_MODEL. Reasoning tests
    # MUST send CHAT_TRANSLATION_MODEL to route through the translator; a native
    # VLLM_MODEL request lands on the Responses backend instead. full-flow's IRR
    # step already runs openai_agentic_loop ahead of
    # openai_responses_to_chat_completions (so the "agentic" param needs no extra
    # wiring). Map that param onto the vLLM dialect; "none" disables it.
    param = getattr(request, "param", "vllm")
    if isinstance(param, dict):
        param_dialect = param.get("dialect", "vllm")
        allow_lossy_features = param.get("allow_lossy_features", [])
    else:
        param_dialect = param
        allow_lossy_features = []
    dialect = reasoning_dialect or ("vllm" if param_dialect == "agentic" else param_dialect)
    if translation_only:
        config = _load_example_config(
            "examples/configs/openai/responses/responses-to-chat-completions.yaml",
            port, backend_endpoint=f"127.0.0.1:{backend_port}", db_path=db_path,
        )
        anchor = "              - filter: openai_responses_to_chat_completions\n"
        assert config.count(anchor) == 1, config
        config = config.replace(
            anchor, anchor + f"                reasoning:\n                  dialect: {dialect}\n",
        )
        config_path = _persist_config(config)
    else:
        config_path = _write_full_flow_config(
            port,
            db_path,
            backend_endpoint=f"127.0.0.1:{backend_port}",
            chat_translation_model=VLLM_MODEL,
            reasoning_dialect=dialect,
        )
    if allow_lossy_features:
        with open(config_path) as config_file:
            config = config_file.read()
        reasoning_anchor = f"                reasoning:\n                  dialect: {dialect}\n"
        assert config.count(reasoning_anchor) == 1, config
        feature_list = ", ".join(allow_lossy_features)
        config = config.replace(
            reasoning_anchor,
            f"                allow_lossy_features: [{feature_list}]\n" + reasoning_anchor,
        )
        with open(config_path, "w") as config_file:
            config_file.write(config)
    if not pre_routing_filter:
        with open(config_path) as config_file:
            config = config_file.read()
        pre_routing_request_filter = (
            "      - filter: openai_responses_request\n"
            "        initialize_state: false\n"
            "        on_invalid: continue\n"
            "        headers:\n"
            "          format: x-praxis-ai-format\n"
            "          model: x-praxis-ai-model\n"
            "          stream: x-praxis-ai-stream\n"
            "          mode: x-praxis-responses-mode\n"
        )
        assert config.count(pre_routing_request_filter) == 1, config
        config = config.replace(pre_routing_request_filter, "", 1)
        # Without the pre-routing classifier, bind this isolated integration
        # lane to its mock Chat backend by path so the managed request filter
        # can be exercised independently.
        route_marker = (
            '          - path_prefix: "/v1/vector_stores"\n'
            '            cluster: "vector-stores-backend"\n'
        )
        assert config.count(route_marker) == 1, config
        config = config.replace(
            route_marker,
            '          - path: "/v1/responses"\n'
            '            cluster: "chat-completions-backend"\n'
            + route_marker,
            1,
        )
        with open(config_path, "w") as config_file:
            config_file.write(config)
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False
    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        client = _make_openai_client(
            port, default_headers=TRUSTED_OWNER_HEADERS
        )
        yield client, captured
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        server.shutdown()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Reasoning capture Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture()
def reasoning_capture_client(tmp_path_factory, request):
    """Function-scoped reasoning proxy with a capturing mock Chat backend."""
    yield from _reasoning_capture_session(tmp_path_factory, request)


@pytest.fixture()
def translation_only_capture_client(tmp_path_factory, request):
    """Translation-only proxy (responses-to-chat-completions.yaml) with a
    capturing mock Chat backend.

    This pipeline has no openai_responses_compact, so compact and input_tokens
    reach the translator's guard and are rejected there. (The store still
    answers cancel/get/delete/input_items before the translator, so those stay
    covered by the unit tests rather than here.)
    """
    yield from _reasoning_capture_session(tmp_path_factory, request, translation_only=True)


def test_compact_rejected_through_translation_route(translation_only_capture_client):
    """A compact call on a Chat-translation route is rejected by the translator
    with a 400 naming the operation, and never reaches the Chat backend."""
    client, forwarded = translation_only_capture_client
    with pytest.raises(BadRequestError) as exc_info:
        client.responses.compact(model=CHAT_TRANSLATION_MODEL, input="Summarize our chat.")
    error = exc_info.value
    assert error.status_code == 400
    assert error.type == "invalid_request_error"
    assert "compact" in str(error), f"error must name the operation: {error}"
    assert forwarded == [], "compact must not reach the Chat backend"


def test_input_tokens_rejected_through_translation_route(translation_only_capture_client):
    """A count-input-tokens call on a Chat-translation route is rejected by the
    translator with a 400 naming the operation, and never reaches the backend."""
    client, forwarded = translation_only_capture_client
    with pytest.raises(BadRequestError) as exc_info:
        client.responses.input_tokens.count(model=CHAT_TRANSLATION_MODEL, input="Hello")
    error = exc_info.value
    assert error.status_code == 400
    assert error.type == "invalid_request_error"
    assert "count input tokens" in str(error), f"error must name the operation: {error}"
    assert forwarded == [], "count input tokens must not reach the Chat backend"


@pytest.fixture()
def cache_breakpoint_capture_client(tmp_path_factory, request, large_output):
    """Keep 1 MiB results within the translation example's supported limits.

    Small cases retain the full agentic pipeline. Large cases use the checked-in
    translation/store/rehydration pipeline, which has no hosted-tool admission
    budget or document-extraction reservations unrelated to these text results.
    """
    yield from _reasoning_capture_session(
        tmp_path_factory, request, translation_only=large_output,
    )


@pytest.mark.parametrize("ending", [b"\n", b"\r", b"\r\n"], ids=["lf", "cr", "crlf"])
def test_colonless_data_frame_fails_closed_through_sdk(reasoning_capture_client, ending):
    """An empty data frame is decoded, then rejected as non-JSON, not discarded."""
    client, _ = reasoning_capture_client
    chunk = json.dumps({
        "id": "chatcmpl_colonless", "object": "chat.completion.chunk",
        "model": VLLM_MODEL,
        "choices": [{"index": 0, "delta": {"content": "hello"}}],
    }).encode()
    ChatCaptureHandler.raw_stream = ending.join([
        b"data: " + chunk, b"", b"data", b"", b"data: [DONE]", b"", b"",
    ])
    events = _collect_stream(client.responses.create(
        model=CHAT_TRANSLATION_MODEL, input="Hello", stream=True, store=False,
    ))
    assert events[-1].type == "response.failed"
    assert events[-1].response.error.code == "server_error"
    assert "malformed streaming chunk" in events[-1].response.error.message
    assert not any(event.type == "response.completed" for event in events)


@pytest.fixture()
def code_interpreter_capture_client(tmp_path_factory, request):
    """Capture managed SDK requests with or without a preceding facts-only pass."""
    yield from _reasoning_capture_session(
        tmp_path_factory,
        request,
        pre_routing_filter=request.param == "two-phase",
        reasoning_dialect="vllm",
    )


@pytest.fixture(scope="session")
def openai_client(praxis_proxy):
    """Return an OpenAI client pointed at the local Praxis proxy."""
    return _make_openai_client(
        praxis_proxy,
        default_headers={
            **TRUSTED_OWNER_HEADERS,
            "x-user-ogx-key": "Bearer test",
        },
    )


@pytest.fixture(scope="session")
def other_owner_openai_client(praxis_proxy):
    """Return a same-tenant Responses client with another subject."""
    return _make_openai_client(
        praxis_proxy,
        default_headers={**TRUSTED_OWNER_HEADERS, "x-auth-user": "other-test-user"},
    )


@pytest.fixture(scope="session")
def compression_openai_client(compression_proxy):
    """Return an OpenAI client pointed at the compression-enabled proxy."""
    return _make_openai_client(
        compression_proxy, default_headers=TRUSTED_OWNER_HEADERS
    )


@pytest.fixture(scope="session")
def chat_streaming_client(chat_streaming_proxy):
    """Return an SDK client using Responses-to-Chat stream translation."""
    return _make_openai_client(
        chat_streaming_proxy, default_headers=TRUSTED_OWNER_HEADERS
    )


@pytest.fixture(scope="session")
def reasoning_client(reasoning_proxy):
    """Return an SDK client using the reasoning-dialect example."""
    return _make_openai_client(
        reasoning_proxy, default_headers=TRUSTED_OWNER_HEADERS
    )


@pytest.fixture(scope="session")
def compact_client(compact_proxy):
    """Return an SDK client using the compact filter example."""
    return _make_openai_client(
        compact_proxy, default_headers=TRUSTED_OWNER_HEADERS
    )


@pytest.fixture()
def interrupted_web_search_client(tmp_path, request, monkeypatch):
    """Run the hosted-search example against isolated Chat and search servers."""
    class Backend(ChatCaptureHandler):
        captured_bodies = []
        raw_stream = None
        finite_choices = None

        def do_POST(self):
            if self.captured_bodies:
                _set_search_completion(type(self), None, "stop")
            super().do_POST()

    class Search(BaseHTTPRequestHandler):
        calls = []

        def log_message(self, *args):
            pass

        def do_GET(self):
            self.calls.append(self.path)
            payload = b'{"web":{"results":[{"title":"Local result","url":"https://example.com/","description":"fixture-answer"}]}}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    servers = []
    for handler in (Backend, Search):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        request.addfinalizer(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        request.addfinalizer(server.shutdown)
        servers.append(server)
    port = _free_port()
    config = Path("examples/configs/openai/responses/web-search-chat-completions.yaml").read_text()
    config = config.replace("127.0.0.1:8080", f"127.0.0.1:{port}")
    config = config.replace("127.0.0.1:3001", f"127.0.0.1:{servers[0].server_port}")
    config = config.replace("provider: brave", "provider: brave\n" +
                            f'                base_url: "http://127.0.0.1:{servers[1].server_port}"')
    monkeypatch.setenv("WEB_SEARCH_API_KEY", "local-fixture")
    config_path = _persist_config(config)
    request.addfinalizer(lambda: os.unlink(config_path))
    log_path = tmp_path / "praxis.log"
    with log_path.open("w") as log_file:
        proc = subprocess.Popen([_find_binary(), "-c", config_path],
                                stdout=log_file, stderr=subprocess.STDOUT)
        try:
            _wait_for_proxy(port, proc, str(log_path))
            with _make_openai_client(port, timeout=15) as client:
                yield client, Backend, Search.calls
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _set_search_completion(backend, arguments, finish_reason):
    message = {"role": "assistant", "content": "fixture-answer"}
    if arguments is not None:
        message = {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_search", "type": "function",
            "function": {"name": "web_search", "arguments": arguments},
        }]}
    backend.finite_choices = [{"index": 0, "message": message, "finish_reason": finish_reason}]
    deltas = [message]
    if arguments is not None:
        # Classify from name-only fragments, then retain that classification
        # while consuming argument-only fragments (including empty arguments).
        deltas = [{"tool_calls": [{"index": 0, "id": "call_search", "type": "function",
                                   "function": {"name": "web_"}}]},
                  {"tool_calls": [{"index": 0, "function": {"name": "search"}}]}]
        midpoint = len(arguments) // 2
        deltas.extend({"tool_calls": [{"index": 0, "function": {"arguments": part}}]}
                      for part in (arguments[:midpoint], arguments[midpoint:]))
    frames = [{"id": "chatcmpl_search", "object": "chat.completion.chunk", "model": VLLM_MODEL,
               "choices": [{"index": 0, "delta": part, "finish_reason": reason}]}
              for part, reason in [*((delta, None) for delta in deltas), ({}, finish_reason)]]
    backend.raw_stream = ("".join("data: " + json.dumps(frame) + "\n\n" for frame in frames)
                          + "data: [DONE]\n\n").encode()


@pytest.mark.parametrize("stream", [False, True], ids=["finite", "streaming"])
@pytest.mark.parametrize("finish_reason,reason", [("length", "max_output_tokens"),
                                                 ("content_filter", "content_filter")])
@pytest.mark.parametrize("arguments", ['{"queries":["par', "", '{"queries":["complete"]}'],
                         ids=["truncated", "empty", "complete-json"])
def test_interrupted_web_search_preserves_incomplete(
    interrupted_web_search_client, stream, finish_reason, reason, arguments,
):
    client, backend, searches = interrupted_web_search_client
    _set_search_completion(backend, arguments, finish_reason)
    response = client.responses.create(model=VLLM_MODEL, input="Search", store=False,
                                       stream=stream, tools=[{"type": "web_search"}],
                                       max_output_tokens=16)
    if stream:
        events = _collect_stream(response)
        terminals = [event for event in events if event.type in TERMINAL_RESPONSE_EVENTS]
        assert [event.type for event in terminals] == ["response.incomplete"]
        response = terminals[0].response
        done = [event.item.model_dump(exclude_none=True) for event in events
                if event.type == "response.output_item.done"]
        assert done == [item.model_dump(exclude_none=True) for item in response.output]
        assert [event.output_index for event in events if event.type == "response.output_item.done"] == [0]
        assert not any(event.type.startswith("response.web_search_call.") for event in events), (
            "an interrupted argument string must not claim search execution progress"
        )
    assert response.status == "incomplete"
    assert response.incomplete_details.reason == reason
    item, = response.output
    assert item.type == "web_search_call"
    assert item.status == "failed"
    assert item.model_dump(exclude_none=True).get("action") is None
    assert searches == [], "an interrupted call must never reach the search provider"
    assert len(backend.captured_bodies) == 1, "an interrupted response must not resume inference"
    assert backend.captured_bodies[0]["max_completion_tokens"] == 16


@pytest.mark.parametrize("stream", [False, True], ids=["finite", "streaming"])
def test_completed_web_search_still_executes(interrupted_web_search_client, stream):
    client, backend, searches = interrupted_web_search_client
    _set_search_completion(backend, '{"queries":["complete"]}', "tool_calls")
    response = client.responses.create(model=VLLM_MODEL, input="Search", store=False,
                                       stream=stream, tools=[{"type": "web_search"}])
    if stream:
        events = _collect_stream(response)
        assert events[-1].type == "response.completed"
        response = events[-1].response
    assert response.status == "completed"
    assert response.output_text == "fixture-answer"
    assert len(searches) == 1
    assert len(backend.captured_bodies) == 2


@pytest.mark.parametrize("stream", [False, True], ids=["finite", "streaming"])
def test_malformed_completed_web_search_still_fails(interrupted_web_search_client, stream):
    client, backend, searches = interrupted_web_search_client
    _set_search_completion(backend, '{"queries":["par', "tool_calls")
    options = dict(model=VLLM_MODEL, input="Search", store=False,
                   stream=stream, tools=[{"type": "web_search"}])
    if stream:
        events = _collect_stream(client.responses.create(**options))
        assert events[-1].type == "response.failed"
        assert events[-1].response.error.code == "server_error"
    else:
        with pytest.raises(APIStatusError) as error:
            client.responses.create(**options)
        assert error.value.status_code == 500
    assert searches == []
    assert len(backend.captured_bodies) == 1


@pytest.fixture(scope="session")
def web_search_chat_streaming_proxy(
    tmp_path_factory, request, search_server, backend_endpoint, nemo_guardrails_server
):
    """Start the streaming web-search-through-Chat example."""
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("web-search-chat-streaming")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=backend_endpoint,
        search_port=search_server,
        chat_translation_model=VLLM_MODEL,
        nemo_port=nemo_guardrails_server,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False

    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port, search_server
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Web search chat streaming Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def web_search_chat_streaming_client(web_search_chat_streaming_proxy):
    """Return an SDK client using streaming web-search-through-Chat translation."""
    proxy_port, _ = web_search_chat_streaming_proxy
    return _make_openai_client(
        proxy_port, default_headers=TRUSTED_OWNER_HEADERS
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code_interpreter_capture_client",
    ["two-phase", "managed"],
    indirect=True,
    ids=["pre-routing-and-managed", "managed-only"],
)
@pytest.mark.parametrize("stream", [False, True], ids=["finite", "streaming"])
def test_code_interpreter_is_rejected_before_backend_contact(
    code_interpreter_capture_client, stream
):
    """Managed requests reject unsupported tools with either request-filter layout."""
    client, forwarded = code_interpreter_capture_client

    with pytest.raises(BadRequestError) as error:
        client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="Compute 1 + 1.",
            store=False,
            stream=stream,
            tools=[{"type": "code_interpreter", "container": {"type": "auto"}}],
        )

    assert error.value.status_code == 400, "unsupported tools must return a client error"
    error_body = error.value.response.json()["error"]
    assert error_body["type"] == "invalid_request_error", (
        "unsupported tools must use the OpenAI invalid-request error type"
    )
    assert error_body["code"] == "invalid_request_error", (
        "unsupported tools must use the same error code as Chat Completions translation"
    )
    assert error_body["message"] == "The code_interpreter tool is not supported by this gateway.", (
        "the request filter must identify the tool the gateway cannot execute"
    )
    assert forwarded == [], "rejected Code Interpreter requests must not reach the backend"

    response = client.responses.create(
        model=CHAT_TRANSLATION_MODEL,
        input="Answer directly.",
        store=False,
        tools=[
            {
                "type": "function",
                "name": "lookup",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
        tool_choice="none",
    )
    assert response.status == "completed", "supported client function tools must remain accepted"
    assert len(forwarded) == 1, "only the supported-tool request must reach the backend"
    assert forwarded[0]["tools"][0]["function"]["name"] == "lookup", (
        "the supported function tool must be preserved in the backend request"
    )


@pytest.mark.parametrize("stream", [False, True], ids=["finite", "streaming"])
def test_openai_bound_code_interpreter_is_forwarded_unchanged(witness_backend_client, stream):
    """Direct OpenAI routes preserve Code Interpreter through the stock full-flow pipeline."""
    client, forwarded = witness_backend_client
    request_body = {
        "model": "gpt-5",
        "input": "Compute 1 + 1.",
        "store": False,
        "stream": stream,
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
    }

    response = client.responses.create(**request_body)
    if stream:
        events = list(response)
        assert [event.type for event in events] == ["response.created", "response.completed"], (
            "direct OpenAI streams must retain the provider's response lifecycle"
        )
        response = events[-1].response

    assert response.status == "completed", "direct OpenAI requests must receive the provider's response"
    assert forwarded == [request_body], (
        "the direct OpenAI route must forward the complete Code Interpreter request unchanged"
    )


@pytest.mark.parametrize(
    "body",
    [
        {"input": WITNESS_IMAGE_INPUT},
        {"prompt": {"id": "pmpt_sdk", "variables": {"picture": {"type": "input_image", "file_id": "file_sdk"}}}},
    ],
    ids=["input", "prompt-variable"],
)
def test_openai_bound_image_input_is_forwarded_unchanged(witness_backend_client, body):
    client, forwarded = witness_backend_client
    request_body = {"model": "gpt-5", "store": False, **body}

    response = client.responses.create(**request_body)

    assert response.status == "completed", "image classification must preserve direct OpenAI forwarding"
    assert forwarded == [request_body], "the complete image request must reach the backend unchanged"


class TestOpenAIResponsesStoreCompression:
    """Integration tests for response store with zstd payload compression enabled."""

    def test_compressed_store_and_retrieve(self, compression_openai_client):
        client = compression_openai_client
        response = client.responses.create(
            model=VLLM_MODEL,
            input="Say exactly: COMPRESSED-OK. /no_think",
            temperature=0,
            store=True,
            max_output_tokens=512,
        )

        assert response.status == "completed"
        assert response.id

        retrieved = client.responses.retrieve(response.id)

        assert retrieved.id == response.id
        assert retrieved.status == "completed"
        # The full response object survives the compress -> BLOB -> decompress
        # trip unchanged.
        assert retrieved.output_text == response.output_text
        _assert_usage(retrieved.usage)

    def test_compressed_input_items_round_trip(self, compression_openai_client):
        client = compression_openai_client
        response = client.responses.create(
            model=VLLM_MODEL,
            input=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "The marker is COMPRESSED-INPUT-OK.",
                        }
                    ],
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Repeat the marker exactly. /no_think",
                        }
                    ],
                },
            ],
            store=True,
            max_output_tokens=128,
        )

        # Reading the stored input items back decompresses the `input` column;
        # the original marker text must be intact.
        items = client.responses.input_items.list(response.id, order="asc")
        texts = [
            block.text
            for item in items.data
            if item.type == "message"
            for block in item.content
            if block.type == "input_text"
        ]
        assert any("COMPRESSED-INPUT-OK" in text for text in texts), texts

    def test_compressed_previous_response_chaining(
        self, compression_openai_client
    ):
        client = compression_openai_client
        first = client.responses.create(
            model=VLLM_MODEL,
            input="Say exactly: FIRST-TURN-OK. /no_think",
            temperature=0,
            store=True,
            max_output_tokens=512,
        )
        assert first.status == "completed"

        # Chaining rehydrates first's compressed messages/input on the read
        # path before the next turn is assembled.
        second = client.responses.create(
            model=VLLM_MODEL,
            input="Say exactly: SECOND-TURN-OK. /no_think",
            previous_response_id=first.id,
            temperature=0,
            store=True,
            max_output_tokens=512,
        )
        assert second.status == "completed"
        assert second.id != first.id


class TestOpenAIResponsesVLLM:
    """Responses API integration tests against the selected backend."""

    def test_stateless_request(self, openai_client):
        response = openai_client.responses.create(
            model=VLLM_MODEL,
            input="Say exactly: HELLO-PRAXIS /no_think",
            temperature=0,
            store=False,
            max_output_tokens=128,
        )

        assert response.status == "completed"
        assert "HELLO-PRAXIS" in response.output_text
        assert response.object == "response"
        assert response.id.startswith("resp_")
        assert response.error is None
        assert response.incomplete_details is None
        _assert_usage(response.usage)

        with pytest.raises(NotFoundError) as exc_info:
            openai_client.responses.retrieve(response.id)
        assert exc_info.value.status_code == 404, "store=false response must not be retrievable"

    @pytest.mark.parametrize("store_options", [{}, {"store": True}], ids=["default", "explicit"])
    def test_store_and_retrieve(self, openai_client, store_options):
        response = openai_client.responses.create(
            model=VLLM_MODEL,
            input="Say exactly: STORED-OK /no_think",
            temperature=0,
            **store_options,
            max_output_tokens=128,
        )

        assert response.status == "completed"
        assert response.id

        retrieved = openai_client.responses.retrieve(response.id)

        assert retrieved.id == response.id
        assert retrieved.status == "completed"
        assert retrieved.output_text == response.output_text
        _assert_usage(retrieved.usage)

    def test_same_tenant_other_owner_cannot_access_response(
        self, openai_client, other_owner_openai_client
    ):
        response = openai_client.responses.create(
            model=VLLM_MODEL,
            input="Say exactly: OWNER-PRIVATE /no_think",
            temperature=0,
            store=True,
            max_output_tokens=128,
        )

        with pytest.raises(NotFoundError):
            other_owner_openai_client.responses.retrieve(response.id)
        with pytest.raises(NotFoundError):
            other_owner_openai_client.responses.input_items.list(response.id)
        with pytest.raises(NotFoundError):
            other_owner_openai_client.responses.delete(response.id)
        with pytest.raises(BadRequestError):
            other_owner_openai_client.responses.create(
                model=VLLM_MODEL,
                input="This must not use another owner's state.",
                previous_response_id=response.id,
                store=True,
            )

        assert openai_client.responses.retrieve(response.id).id == response.id

    def test_stored_input_items_pagination_and_delete(self, openai_client):
        response = openai_client.responses.create(
            model=VLLM_MODEL,
            input=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "The marker is INPUT-ITEMS-OK.",
                        }
                    ],
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Repeat the marker exactly. /no_think",
                        }
                    ],
                },
            ],
            store=True,
            max_output_tokens=128,
        )

        page = openai_client.responses.input_items.list(
            response.id,
            limit=1,
            order="asc",
        )
        assert page.object == "list"
        assert len(page.data) == 1
        assert page.first_id == page.data[0].id
        assert page.last_id == page.data[-1].id
        assert page.has_more is True
        assert page.data[0].type == "message"
        assert page.data[0].role == "user"
        assert page.data[0].content[0].type == "input_text"
        assert "INPUT-ITEMS-OK" in page.data[0].content[0].text

        next_page = openai_client.responses.input_items.list(
            response.id,
            after=page.last_id,
            limit=1,
            order="asc",
        )
        assert len(next_page.data) == 1
        assert next_page.has_more is False
        assert "Repeat the marker" in next_page.data[0].content[0].text

        desc_page = openai_client.responses.input_items.list(
            response.id,
            limit=1,
            order="desc",
        )
        assert desc_page.object == "list"
        assert len(desc_page.data) == 1
        assert desc_page.first_id == desc_page.data[0].id
        assert desc_page.last_id == desc_page.data[-1].id
        assert desc_page.first_id == next_page.data[0].id
        assert desc_page.has_more is True

        assert openai_client.responses.delete(response.id) is None
        with pytest.raises(NotFoundError) as exc_info:
            openai_client.responses.retrieve(response.id)
        assert exc_info.value.status_code == 404
        with pytest.raises(NotFoundError) as exc_info:
            openai_client.responses.input_items.list(response.id)
        assert exc_info.value.status_code == 404

    def test_input_items_after_foreign_item_id_returns_404(self, openai_client):
        """listInputItems must 404 when `after` names an item from another response."""
        response_a = openai_client.responses.create(
            model=VLLM_MODEL,
            input="first",
            store=True,
            max_output_tokens=16,
        )
        response_b = openai_client.responses.create(
            model=VLLM_MODEL,
            input="second",
            store=True,
            max_output_tokens=16,
        )

        a_items = openai_client.responses.input_items.list(response_a.id, order="asc")
        b_items = openai_client.responses.input_items.list(response_b.id, order="asc")
        assert len(a_items.data) == 1
        assert len(b_items.data) == 1
        aid = a_items.data[0].id
        bid = b_items.data[0].id
        assert aid != bid

        # Positive control: own-response after cursor yields an empty page.
        own_page = openai_client.responses.input_items.list(
            response_b.id,
            after=bid,
            order="asc",
        )
        assert own_page.object == "list"
        assert own_page.data == []

        with pytest.raises(NotFoundError) as exc_info:
            openai_client.responses.input_items.list(
                response_b.id,
                after=aid,
                order="asc",
            )
        assert exc_info.value.status_code == 404, (
            "a genuine item id from another same-owner response must be 404, not 400"
        )

    def test_duplicate_input_item_ids_auto_paginate(self, witness_backend_client):
        client, _forwarded = witness_backend_client
        response = client.responses.create(
            model="sdk-conversation-stream",
            input=[
                {"type": "item_reference", "id": "dup"},
                {"type": "item_reference", "id": "dup"},
                {"type": "item_reference", "id": "c"},
            ],
            store=True,
            max_output_tokens=16,
        )

        first = client.responses.input_items.list(
            response.id,
            limit=1,
            order="asc",
        )
        pages = list(islice(first.iter_pages(), 3))
        assert len(pages) == 2, (
            "SDK pagination must advance past an ambiguous duplicate target and terminate"
        )
        assert all(len(page.data) == 1 for page in pages), (
            "the requested one-item page size must remain stable during SDK iteration"
        )
        ids = [page.data[0].id for page in pages]
        assert ids == ["dup", "c"], (
            "SDK-derived after=dup must reach the later unique item without rewriting the reference target"
        )
        assert all(page.last_id == page.data[-1].id for page in pages), (
            "the documented last_id field must remain the final returned item ID"
        )
        assert pages[-1].has_more is False, (
            "SDK pagination must terminate after reaching the final unique item"
        )

    def test_response_resource_not_found_errors(self, openai_client):
        missing_id = "resp_missing_sdk_integration"
        with pytest.raises(NotFoundError) as exc_info:
            openai_client.responses.retrieve(missing_id)
        assert exc_info.value.status_code == 404, "retrieving a missing response must return 404"

        with pytest.raises(NotFoundError) as exc_info:
            openai_client.responses.input_items.list(missing_id)
        assert exc_info.value.status_code == 404, "listing input items for a missing response must return 404"

        with pytest.raises(NotFoundError) as exc_info:
            openai_client.responses.delete(missing_id)
        assert exc_info.value.status_code == 404, "deleting a missing response must return 404"

    def test_invalid_previous_response_id_is_rejected(self, openai_client):
        with pytest.raises(BadRequestError) as exc_info:
            openai_client.responses.create(
                model=VLLM_MODEL,
                input="This request must not reach vLLM.",
                previous_response_id="resp_missing_sdk_integration",
                store=True,
            )
        assert exc_info.value.status_code == 400, "unknown previous_response_id must return 400"
        assert "resp_missing_sdk_integration" in str(exc_info.value), "error must name the missing previous_response_id"

    def test_streaming_validation_failure_returns_json_not_sse(self, openai_client):
        """Issue #1001: a request that fails pre-stream validation must return
        the JSON ``{"error": {...}}`` envelope with a non-2xx status -- never a
        nonconforming ``text/event-stream`` SSE error event on an uncommitted
        stream -- even when the caller set ``stream: true``.

        OpenAI raises the typed error from the JSON body before opening the
        stream, so the official client surfaces this as a ``BadRequestError``
        rather than a live event stream. Praxis matches that transport: locally
        generated pre-commitment rejections always use ``application/json``.
        This is the streaming sibling of
        ``test_invalid_previous_response_id_is_rejected`` and the live-backend
        counterpart of the Rust unit coverage in the ``responses::error`` and
        ``responses::validate`` modules.
        """
        # The official SDK surfaces the pre-stream failure as a typed error, not
        # a stream object -- proving it parsed a JSON error body, not an SSE one.
        with pytest.raises(BadRequestError) as exc_info:
            openai_client.responses.create(
                model=VLLM_MODEL,
                input="This request must not reach vLLM.",
                previous_response_id="resp_missing_sdk_integration",
                stream=True,
                store=True,
            )
        assert exc_info.value.status_code == 400, "stream:true rejection must return 400"
        assert "resp_missing_sdk_integration" in str(exc_info.value), "error must name the missing previous_response_id"

        # Assert the wire shape precisely: a stream:true rejection must be an
        # application/json error envelope, not an SSE error event.
        raw = httpx.post(
            f"{str(openai_client.base_url).rstrip('/')}/responses",
            headers={"Authorization": "Bearer test", **TRUSTED_OWNER_HEADERS},
            json={
                "model": VLLM_MODEL,
                "input": "This request must not reach vLLM.",
                "previous_response_id": "resp_missing_sdk_integration",
                "stream": True,
                "store": True,
            },
            timeout=10,
        )
        assert raw.status_code == 400, "stream:true pre-stream rejection must return 400"
        content_type = raw.headers.get("content-type", "")
        assert content_type.startswith("application/json"), (
            "a stream:true pre-stream rejection must use application/json, not "
            f"text/event-stream; got: {content_type!r}"
        )
        error = raw.json()["error"]
        assert isinstance(error["message"], str) and error["message"], "error envelope must carry a non-empty message string"
        assert isinstance(error["type"], str) and error["type"], "error envelope must carry a non-empty type string"
        assert "resp_missing_sdk_integration" in error["message"], "error message must name the missing previous_response_id"

    def test_malformed_request_has_sdk_compatible_error(self, openai_client):
        response = httpx.post(
            f"{str(openai_client.base_url).rstrip('/')}/responses",
            headers={"Authorization": "Bearer test", **TRUSTED_OWNER_HEADERS},
            json={},
            timeout=10,
        )
        assert response.status_code == 400, "malformed request must return 400"
        error = response.json()["error"]
        assert isinstance(error["message"], str), "error envelope message must be a string"
        assert error["message"], "error envelope message must be non-empty"
        assert isinstance(error["type"], str), "error envelope type must be a string"
        assert error["type"], "error envelope type must be non-empty"

    def test_invalid_input_container_is_rejected(self, openai_client):
        with pytest.raises(BadRequestError) as exc_info:
            openai_client.responses.create(
                model=VLLM_MODEL,
                input=["not-an-input-item"],
                store=False,
            )
        assert exc_info.value.status_code == 400, "invalid input item must return 400"

    def test_repeated_top_level_model_is_rejected_before_backend(
        self, openai_client
    ):
        """A raw body can repeat ``model`` where the SDK's dict serialization
        cannot, and routing must refuse it instead of picking one occurrence."""
        model = VLLM_MODEL.encode()
        duplicate_body = (
            b'{"model":"' + model + b'","input":"hi","model":"' + model + b'"}'
        )
        recorded_request_count = len(SimulatorBackendHandler.recorded_requests)

        with pytest.raises(BadRequestError) as exc_info:
            openai_client.post(
                "/responses",
                cast_to=dict,
                content=duplicate_body,
                options={"headers": {"Content-Type": "application/json"}},
            )

        assert exc_info.value.status_code == 400
        error = exc_info.value.response.json()["error"]
        assert error["type"] == "invalid_request_error", error
        assert "more than one top-level 'model' field" in error["message"], error
        if VLLM_TEST_BACKEND == "simulator":
            assert (
                len(SimulatorBackendHandler.recorded_requests)
                == recorded_request_count
            ), "a repeated model must not be forwarded to the backend"

        # Control: the same client and route still serve one unambiguous model.
        control = openai_client.responses.create(
            model=VLLM_MODEL,
            input="Say exactly: ONE-MODEL /no_think",
            temperature=0,
            store=False,
            max_output_tokens=64,
        )
        assert control.status == "completed"
        assert "ONE-MODEL" in control.output_text

    @pytest.mark.critical_vllm
    @requires_real_inference
    def test_rehydrated_second_turn(self, openai_client):
        first = openai_client.responses.create(
            model=VLLM_MODEL,
            input=("Remember this nonce: VIOLET-7319. Acknowledge it. /no_think"),
            temperature=0,
            store=True,
            max_output_tokens=128,
        )

        assert first.status == "completed"

        second = openai_client.responses.create(
            model=VLLM_MODEL,
            input=("What nonce did I just tell you? Repeat it exactly. /no_think"),
            temperature=0,
            previous_response_id=first.id,
            store=True,
            max_output_tokens=128,
        )

        assert second.status == "completed"
        assert "VIOLET-7319" in second.output_text

    def test_rehydrated_response_echoes_previous_response_id(self, openai_client):
        """Issue #932: the rehydrated response must echo the caller's
        previous_response_id back to the client.

        On the rehydrated path the proxy replays prior turns via the `input`
        array and strips previous_response_id from the upstream request, so the
        inference backend never sees it and echoes previous_response_id: null.
        The rehydrate filter restores the caller's id into the response body so
        the client always sees the id it sent, per the Responses API contract.

        This assertion is metadata-only and independent of model output, so it
        is deterministic with either the simulator or a real backend.

        Manifest linkage: this is the SDK regression counterpart of the
        committed synthetic inference fixture -- coverage feature
        ``responses.native.continuation``, scenario
        ``responses/native-continuation`` (see
        tests/integration/fixtures/inference/). No live recording is committed
        for that feature -- it stays ``synthetic_only`` because a live recording
        requires explicit authorization -- so this SDK test provides the
        gateway-level confidence instead.
        """
        first = openai_client.responses.create(
            model=VLLM_MODEL,
            input="Say exactly: ECHO-BASE /no_think",
            temperature=0,
            store=True,
            max_output_tokens=128,
        )

        assert first.status == "completed"
        assert first.id

        second = openai_client.responses.create(
            model=VLLM_MODEL,
            input="Say exactly: ECHO-NEXT /no_think",
            temperature=0,
            previous_response_id=first.id,
            store=True,
            max_output_tokens=128,
        )

        assert second.status == "completed"
        assert second.previous_response_id == first.id, (
            "the proxy must echo the caller's previous_response_id back to the "
            "client even though it strips the id from the rehydrated upstream "
            f"request; got: {second.previous_response_id!r}"
        )

    def test_leading_bom_preserves_first_data_only_stream_event(
        self, witness_backend_client
    ):
        """A leading UTF-8 BOM must not hide the first data-only SSE event.

        RFC 3629 Section 6 documents U+FEFF's UTF-8 BOM representation:
        https://datatracker.ietf.org/doc/html/rfc3629#section-6
        The requirement to strip one leading BOM while interpreting SSE comes
        from the WHATWG HTML Standard Section 9.2.6:
        https://html.spec.whatwg.org/multipage/server-sent-events.html#interpreting-an-event-stream
        """
        client, _ = witness_backend_client

        events = list(
            client.responses.create(
                model="sdk-conversation-stream",
                input="STREAM-LEADING-BOM-1546",
                stream=True,
                store=False,
            )
        )
        event_types = [event.type for event in events]

        assert event_types == ["response.created", "response.completed"], (
            "the OpenAI client must receive the first data-only event after the "
            f"proxy strips one leading UTF-8 BOM; got: {event_types}"
        )

    def test_streamed_conversation_append_and_follow_up(self, witness_backend_client):
        """The shipped full-flow graph appends a streamed turn before completion.

        The witness backend supplies deterministic native SSE. The same test
        runs with SQLite locally and PostgreSQL when DATABASE_URL is set.
        """
        client, forwarded = witness_backend_client
        conversation = client.conversations.create(metadata={"retained": "yes"})
        try:
            foreign_client = OpenAI(
                base_url=client.base_url,
                api_key="test",
                default_headers={**TRUSTED_OWNER_HEADERS, "x-auth-user": "other-user"},
                max_retries=0,
            )
            try:
                with pytest.raises(BadRequestError):
                    foreign_client.responses.create(
                        model="sdk-conversation-stream",
                        input="foreign turn",
                        conversation=conversation.id,
                        stream=True,
                    )
            finally:
                foreign_client.close()

            events = list(
                client.responses.create(
                    model="sdk-conversation-stream",
                    input="STREAM-FIRST-410",
                    conversation=conversation.id,
                    stream=True,
                    store=True,
                )
            )
            completed = [event for event in events if event.type == "response.completed"]
            assert len(completed) == 1
            first = completed[0].response
            assert first.status == "completed"
            assert client.responses.retrieve(first.id).output == first.output

            items = client.conversations.items.list(conversation.id, order="asc")
            assert [item.role for item in items.data if item.type == "message"] == [
                "user",
                "assistant",
            ]
            assert len(items.data) == 2
            assert "STREAM-FIRST-410" in json.dumps(
                [item.model_dump() for item in items.data], default=str
            )
            retrieved_conversation = client.conversations.retrieve(conversation.id)
            assert retrieved_conversation.metadata == {"retained": "yes"}
            assert retrieved_conversation.created_at == conversation.created_at

            before_follow_up = len(forwarded)
            second = client.responses.create(
                model="sdk-conversation-stream",
                input="STREAM-SECOND-410",
                conversation=conversation.id,
                store=True,
            )
            assert second.status == "completed"
            assert len(forwarded) == before_follow_up + 1
            replay = json.dumps(forwarded[-1]["input"])
            assert "STREAM-FIRST-410" in replay
            assert "SDK streamed turn" in replay
            assert "STREAM-SECOND-410" in replay

            items = client.conversations.items.list(conversation.id, order="asc")
            assert [item.role for item in items.data if item.type == "message"] == [
                "user",
                "assistant",
                "user",
                "assistant",
            ]

            unstored = list(
                client.responses.create(
                    model="sdk-conversation-stream",
                    input="STREAM-UNSTORED-410",
                    conversation=conversation.id,
                    stream=True,
                    store=False,
                )
            )
            unstored_completed = [event for event in unstored if event.type == "response.completed"]
            assert len(unstored_completed) == 1
            with pytest.raises(NotFoundError):
                client.responses.retrieve(unstored_completed[0].response.id)
            items = client.conversations.items.list(conversation.id, order="asc")
            assert [item.role for item in items.data if item.type == "message"] == [
                "user", "assistant", "user", "assistant", "user", "assistant"
            ]

            # Hold both backend completions until both requests have read the
            # same Conversation snapshot. Their inserts must then allocate
            # distinct positions atomically instead of overwriting one turn.
            ResponsesWitnessHandler.concurrent_barrier = threading.Barrier(2)

            def concurrent_turn(marker):
                worker = OpenAI(
                    base_url=client.base_url,
                    api_key="test",
                    default_headers=TRUSTED_OWNER_HEADERS,
                    max_retries=0,
                    timeout=30,
                )
                try:
                    events = list(
                        worker.responses.create(
                            model="sdk-conversation-stream",
                            input=f"STREAM-CONCURRENT-410-{marker}",
                            conversation=conversation.id,
                            stream=True,
                            store=True,
                        )
                    )
                    completed = [
                        event for event in events if event.type == "response.completed"
                    ]
                    assert len(completed) == 1
                    return completed[0].response.id
                finally:
                    worker.close()

            try:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    ids = list(executor.map(concurrent_turn, ("A", "B")))
            finally:
                ResponsesWitnessHandler.concurrent_barrier = None
            assert len(set(ids)) == 2
            items = client.conversations.items.list(
                conversation.id, order="asc", limit=20
            )
            assert len(items.data) == 10
            payload = json.dumps([item.model_dump() for item in items.data], default=str)
            assert "STREAM-CONCURRENT-410-A" in payload
            assert "STREAM-CONCURRENT-410-B" in payload
        finally:
            client.conversations.delete(conversation.id)

    def test_streamed_hosted_tool_appends_once_and_rehydrates(self, witness_tool_client):
        """A real IRR search round appends one canonical tool item and replays its turn."""
        client, forwarded = witness_tool_client
        conversation = client.conversations.create()
        searches_before = BraveSearchHandler.request_count
        with NemoGuardrailsHandler.lock:
            nemo_before = NemoGuardrailsHandler.request_count
        try:
            events = list(
                client.responses.create(
                    model="sdk-conversation-tool-stream",
                    input="STREAM-TOOL-410",
                    conversation=conversation.id,
                    stream=True,
                    store=True,
                    tools=[{"type": "web_search"}],
                    max_tool_calls=1,
                    extra_headers={"x-user-brave-key": "controlled-test-only"},
                )
            )
            completed = [event for event in events if event.type == "response.completed"]
            assert len(completed) == 1
            output = completed[0].response.output
            assert [item.type for item in output] == ["web_search_call", "message"]
            assert BraveSearchHandler.request_count == searches_before + 1
            with NemoGuardrailsHandler.lock:
                assert NemoGuardrailsHandler.request_count == nemo_before + 1
                nemo_request = NemoGuardrailsHandler.requests[-1]
            assert "Mock Search Result" in json.dumps(nemo_request["messages"]), (
                "NeMo must inspect the hosted search result before model re-entry"
            )
            assert len(forwarded) == 2, "one tool dispatch should produce one re-entry"
            assert "Mock Search Result" in json.dumps(forwarded[1]["input"])

            items = client.conversations.items.list(conversation.id, order="asc")
            assert [item.type for item in items.data] == [
                "message",
                "web_search_call",
                "message",
            ]
            assert items.data[0].role == "user"
            assert items.data[2].role == "assistant"
            assert items.data[1].id == output[0].id

            follow_up = client.responses.create(
                model="sdk-conversation-stream",
                input="STREAM-TOOL-FOLLOW-UP-410",
                conversation=conversation.id,
                store=True,
            )
            assert follow_up.status == "completed"
            replay = json.dumps(forwarded[-1]["input"])
            assert "STREAM-TOOL-410" in replay
            assert "SDK tool answer" in replay
            items = client.conversations.items.list(conversation.id, order="asc")
            assert [item.type for item in items.data] == [
                "message",
                "web_search_call",
                "message",
                "message",
                "message",
            ]
        finally:
            client.conversations.delete(conversation.id)

    def test_preprocessed_input_file_keeps_hosted_tool_results(self, witness_tool_client):
        """#1907: doc_extract rewrite must not drop agentic tool results on re-entry.

        Sends an inline ``input_file`` through the shipped full-flow graph so
        ``openai_doc_extract`` rewrites the working history in place while
        ``state.input`` keeps the client snapshot. The witness then drives a
        hosted ``web_search`` round; the second upstream body must still carry
        the search result after selected-input rebuild.
        """
        client, forwarded = witness_tool_client
        file_bytes = b"STREAM-TOOL-410 from attached notes"
        file_data = "data:text/plain;base64," + base64.b64encode(file_bytes).decode()
        response = client.responses.create(
            model="sdk-conversation-tool-stream",
            input=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_file",
                            "filename": "notes.txt",
                            "file_data": file_data,
                        }
                    ],
                }
            ],
            store=False,
            tools=[{"type": "web_search"}],
            max_tool_calls=1,
            extra_headers={"x-user-brave-key": "controlled-test-only"},
        )
        assert response.status == "completed", response
        assert [item.type for item in response.output] == ["web_search_call", "message"]
        assert len(forwarded) == 2, (
            "preprocess + one tool dispatch should produce one re-entry; "
            f"got {len(forwarded)} upstream bodies"
        )
        extracted = "STREAM-TOOL-410 from attached notes"

        def _input_text_parts(request_input):
            texts = []
            if not isinstance(request_input, list):
                return texts
            for item in request_input:
                if not isinstance(item, dict):
                    continue
                content = item.get("content")
                if not isinstance(content, list):
                    continue
                for part in content:
                    if (
                        isinstance(part, dict)
                        and part.get("type") == "input_text"
                        and isinstance(part.get("text"), str)
                    ):
                        texts.append(part["text"])
            return texts

        first_texts = _input_text_parts(forwarded[0]["input"])
        assert any(extracted in text for text in first_texts), (
            "first upstream body must carry doc_extract input_text with the "
            f"decoded file bytes; got input_text parts: {first_texts!r}"
        )
        reentry_texts = _input_text_parts(forwarded[1]["input"])
        reentry = json.dumps(forwarded[1]["input"])
        assert "Mock Search Result" in reentry, (
            "selected-input rebuild must keep the hosted tool result after "
            f"document preprocessing; re-entry input was: {reentry[:500]}"
        )
        assert any(extracted in text for text in reentry_texts), (
            "re-entry must keep the preprocessed input_text (not just the "
            f"filename); got input_text parts: {reentry_texts!r}"
        )

    @pytest.mark.parametrize("max_tool_calls", [None, 1], ids=["no-response-cap", "response-cap"])
    def test_hosted_web_search_enforces_allowed_domains(self, witness_tool_client, max_tool_calls):
        """Native hosted search drops provider results outside ``allowed_domains`` (#1768).

        The Brave mock returns one result inside and one outside the allow-list.
        Only the allowed result may reach the model re-entry or the public
        ``action.sources``; the provider cannot be trusted to apply the filter.
        Exercise dispatch with and without response-wide tool-call admission.
        """
        client, forwarded = witness_tool_client
        tool_limit = {} if max_tool_calls is None else {"max_tool_calls": max_tool_calls}
        BraveSearchHandler.reset()
        BraveSearchHandler.extra_results = [
            {
                "title": "Outside Domain Result",
                "url": "https://outside.example/result",
                "description": "A result outside the allowed domains",
            }
        ]
        try:
            response = client.responses.create(
                model="sdk-conversation-tool-stream",
                input="DOMAIN-FILTER-1768",
                tools=[{"type": "web_search", "filters": {"allowed_domains": ["example.com"]}}],
                include=["web_search_call.action.sources"],
                store=False,
                extra_headers={"x-user-brave-key": "controlled-test-only"},
                **tool_limit,
            )
            assert response.status == "completed", (
                "the filtered response should complete: "
                f"{getattr(response, 'error', None)}"
            )
            assert [item.type for item in response.output] == ["web_search_call", "message"], (
                "a filtered search should still produce a call and a message"
            )
            assert BraveSearchHandler.request_count == 1, (
                "the dispatcher should issue exactly one provider request"
            )
            sources = response.output[0].model_dump()["action"]["sources"]
            assert [source["url"] for source in sources] == ["https://example.com/mock"], (
                "only allowed-domain results may be public sources"
            )
            assert len(forwarded) == 2, "one tool dispatch should produce one re-entry"
            reentry = json.dumps(forwarded[1]["input"])
            assert "Mock Search Result" in reentry, (
                "the allowed result must reach the model"
            )
            assert "outside.example" not in reentry, (
                "an off-domain result must not reach the model"
            )
        finally:
            BraveSearchHandler.reset()

    def test_hosted_web_search_enforces_blocked_domains(self, witness_tool_client):
        """Native hosted search drops provider results on ``blocked_domains`` (#1768).

        The Brave mock returns a result on a blocked host and one on a blocked
        subdomain of an allowed domain. Only the result inside the allow-list
        and outside the block-list may reach the model re-entry or the public
        ``action.sources``.
        """
        client, forwarded = witness_tool_client
        BraveSearchHandler.reset()
        BraveSearchHandler.extra_results = [
            {
                "title": "Blocked Domain Result",
                "url": "https://outside.example/result",
                "description": "A result on a blocked domain",
            },
            {
                "title": "Blocked Subdomain Result",
                "url": "https://docs.example.com/private",
                "description": "A result on a blocked subdomain",
            },
        ]
        try:
            response = client.responses.create(
                model="sdk-conversation-tool-stream",
                input="DOMAIN-FILTER-BLOCKED-1768",
                tools=[
                    {
                        "type": "web_search",
                        "filters": {
                            "allowed_domains": ["example.com"],
                            "blocked_domains": ["outside.example", "docs.example.com"],
                        },
                    }
                ],
                include=["web_search_call.action.sources"],
                max_tool_calls=1,
                store=False,
                extra_headers={"x-user-brave-key": "controlled-test-only"},
            )
            assert response.status == "completed", (
                "the filtered response should complete: "
                f"{getattr(response, 'error', None)}"
            )
            assert BraveSearchHandler.request_count == 1, (
                "the dispatcher should issue exactly one provider request"
            )
            sources = response.output[0].model_dump()["action"]["sources"]
            assert [source["url"] for source in sources] == ["https://example.com/mock"], (
                "blocked domains must not be public sources"
            )
            assert len(forwarded) == 2, "one tool dispatch should produce one re-entry"
            reentry = json.dumps(forwarded[1]["input"])
            assert "Mock Search Result" in reentry, (
                "the permitted result must reach the model"
            )
            assert "outside.example" not in reentry, (
                "a blocked-domain result must not reach the model"
            )
            assert "docs.example.com" not in reentry, (
                "a blocked subdomain result must not reach the model"
            )
        finally:
            BraveSearchHandler.reset()

    @pytest.mark.parametrize("restricted_last", [False, True], ids=["unrestricted-last", "restricted-last"])
    def test_hosted_web_search_applies_last_tool_filters(self, witness_tool_client, restricted_last):
        """Only the last web-search tool's ``filters`` apply, as on OpenAI (#2142).

        An earlier tool's ``allowed_domains`` is ignored, so it neither restricts
        results nor conflicts with a later tool that declares no filters.
        """
        client, forwarded = witness_tool_client
        BraveSearchHandler.reset()
        BraveSearchHandler.extra_results = [
            {
                "title": "Outside Domain Result",
                "url": "https://outside.example/result",
                "description": "A result outside the allowed domains",
            }
        ]
        restricted = {"type": "web_search", "filters": {"allowed_domains": ["example.com"]}}
        unrestricted = {"type": "web_search_preview"}
        tools = [unrestricted, restricted] if restricted_last else [restricted, unrestricted]
        try:
            response = client.responses.create(
                model="sdk-conversation-tool-stream",
                input="DOMAIN-FILTER-LAST-2142",
                tools=tools,
                include=["web_search_call.action.sources"],
                max_tool_calls=1,
                store=False,
                extra_headers={"x-user-brave-key": "controlled-test-only"},
            )
            assert response.status == "completed", (
                f"the response should complete: {getattr(response, 'error', None)}"
            )
            assert BraveSearchHandler.request_count == 1, (
                "the dispatcher should issue exactly one provider request"
            )
            sources = [s["url"] for s in response.output[0].model_dump()["action"]["sources"]]
            assert len(forwarded) == 2, "one tool dispatch should produce one re-entry"
            reentry = json.dumps(forwarded[1]["input"])
            if restricted_last:
                assert sources == ["https://example.com/mock"], sources
                assert "outside.example" not in reentry, "the last tool's allow-list must apply"
            else:
                assert sources == ["https://example.com/mock", "https://outside.example/result"], sources
                assert "outside.example" in reentry, "an earlier tool's allow-list must not apply"
        finally:
            BraveSearchHandler.reset()

    def test_hosted_web_search_rejects_unenforceable_filters(self, witness_tool_client):
        """Unenforceable web-search ``filters`` fail closed before any round (#1768)."""
        client, forwarded = witness_tool_client
        BraveSearchHandler.reset()
        cases = [
            ({"search_domain_filter": ["example.com"]}, "unsupported_parameter"),
            ({"allowed_domains": ["example.com/path"]}, "invalid_value"),
            ({"allowed_domains": ["*.example.com"]}, "invalid_value"),
            ({"allowed_domains": ["%2a.example.com"]}, "invalid_value"),
            ({"allowed_domains": ["example.com.."]}, "invalid_value"),
            ({"blocked_domains": ["https://example.com/path"]}, "invalid_value"),
            ({"blocked_domains": ["*.example.com"]}, "invalid_value"),
        ]
        for filters, code in cases:
            with pytest.raises(BadRequestError) as exc_info:
                client.responses.create(
                    model="sdk-conversation-tool-stream",
                    input="DOMAIN-FILTER-REJECT-1768",
                    tools=[{"type": "web_search", "filters": filters}],
                    store=False,
                    extra_headers={"x-user-brave-key": "controlled-test-only"},
                )
            assert exc_info.value.status_code == 400, (
                f"preflight should reject {filters} with 400"
            )
            assert exc_info.value.body["code"] == code, (
                f"preflight should reject {filters} with {code}: {exc_info.value.body}"
            )
        assert BraveSearchHandler.request_count == 0, "preflight must precede any callout"
        assert forwarded == [], "preflight must precede any inference round"

    @pytest.mark.parametrize(
        ("filters", "code"),
        [
            pytest.param({"allowed_domains": "example.com"}, "invalid_value", id="string-list"),
            pytest.param({"blocked_domains": [1]}, "invalid_value", id="non-string-entry"),
            pytest.param(
                {"search_domain_filter": ["example.com"]}, "unsupported_parameter", id="unknown-key"
            ),
        ],
    )
    def test_hosted_web_search_rejects_malformed_filters_on_dropped_tool(
        self, witness_tool_client, filters, code,
    ):
        """A dropped web-search tool's ``filters`` must be well formed, as on OpenAI (#2142)."""
        client, forwarded = witness_tool_client
        BraveSearchHandler.reset()
        with pytest.raises(BadRequestError) as exc_info:
            client.responses.create(
                model="sdk-conversation-tool-stream",
                input="DOMAIN-FILTER-DROPPED-2142",
                tools=[
                    {"type": "web_search", "filters": filters},
                    WEB_SEARCH_PREVIEW_DE,
                ],
                store=False,
                extra_headers={"x-user-brave-key": "controlled-test-only"},
            )
        assert exc_info.value.status_code == 400
        assert exc_info.value.body["code"] == code, exc_info.value.body
        assert BraveSearchHandler.request_count == 0, "preflight must precede any callout"
        assert forwarded == [], "preflight must precede any inference round"

    @pytest.mark.parametrize(
        ("tools", "tool_choice", "expected_country"),
        [
            pytest.param([{"type": "web_search"}], None, "US", id="omitted"),
            pytest.param(
                [{"type": "web_search", "user_location": None}], None, "US", id="null"
            ),
            pytest.param(
                [{"type": "web_search", "user_location": {"type": "approximate"}}],
                None,
                None,
                id="countryless",
            ),
            pytest.param([WEB_SEARCH_FR], None, "FR", id="explicit"),
            pytest.param(
                [{"type": "web_search", "user_location": None}, WEB_SEARCH_PREVIEW_FR],
                None,
                "FR",
                id="null-then-fr",
            ),
            pytest.param(
                [WEB_SEARCH_FR, {"type": "web_search_preview", "user_location": None}],
                None,
                "US",
                id="fr-then-null",
            ),
            pytest.param(
                [
                    {
                        "type": "web_search",
                        "user_location": {"type": "approximate", "country": None},
                    },
                    WEB_SEARCH_PREVIEW_FR,
                ],
                None,
                "FR",
                id="null-country-then-fr",
            ),
            pytest.param(
                [WEB_SEARCH_FR, WEB_SEARCH_PREVIEW_DE], None, "DE", id="fr-then-de"
            ),
            pytest.param(
                [WEB_SEARCH_PREVIEW_DE, WEB_SEARCH_FR],
                {"type": "web_search_preview"},
                "FR",
                id="tool-choice-names-earlier-type",
            ),
        ],
    )
    def test_hosted_web_search_forwards_last_tool_country(
        self, witness_tool_client, tools, tool_choice, expected_country,
    ):
        """Dispatch forwards the last web-search tool's country, as OpenAI does (#2142).

        An omitted or null ``user_location`` means US; a location without a
        country sends none. Earlier web-search tools and ``tool_choice`` do not
        affect the selection. Chat Completions translation rejects more than one
        web-search tool, so this covers the native Responses full-flow path.
        """
        client, forwarded = witness_tool_client
        BraveSearchHandler.reset()
        ResponsesWitnessHandler.tool_round_count = 0
        extra = {} if tool_choice is None else {"tool_choice": tool_choice}
        try:
            response = client.responses.create(
                model="sdk-conversation-tool-stream",
                input="COUNTRY-PICK-2142",
                tools=tools,
                max_tool_calls=1,
                store=False,
                extra_headers={"x-user-brave-key": "controlled-test-only"},
                **extra,
            )
            assert response.status == "completed", (
                f"country pick should complete: {getattr(response, 'error', None)}"
            )
            assert BraveSearchHandler.request_count == 1, (
                "the dispatcher should issue exactly one provider request"
            )
            assert BraveSearchHandler.request_headers[-1].get("x-loc-country") == expected_country, (
                f"expected X-Loc-Country={expected_country!r}; "
                f"headers={BraveSearchHandler.request_headers[-1]!r}"
            )
            assert len(forwarded) == 2, "one tool dispatch should produce one re-entry"
        finally:
            BraveSearchHandler.reset()

    @qualification_profile("supporting")
    @pytest.mark.parametrize("replay_limited", [False, True], ids=["default", "replay-limit"])
    def test_failed_irr_stream_does_not_append_completed_upstream_snapshot(
        self, request, replay_limited
    ):
        """An IRR error must not hydrate a model snapshot hidden from the client."""
        fixture = (
            "witness_replay_limited_tool_client" if replay_limited else "witness_tool_client"
        )
        client, forwarded = request.getfixturevalue(fixture)
        conversation = client.conversations.create()
        searches_before = BraveSearchHandler.request_count
        try:
            events = list(
                client.responses.create(
                    model="sdk-conversation-stream",
                    input="STREAM-WEB-LIMIT-410",
                    conversation=conversation.id,
                    stream=True,
                    store=True,
                    tools=[{"type": "web_search"}],
                    extra_headers={"x-user-brave-key": "controlled-test-only"},
                )
            )
            assert any(event.type == "error" for event in events)
            assert not any(event.type == "response.completed" for event in events)
            assert BraveSearchHandler.request_count == searches_before
            assert len(forwarded) == 1
            assert client.conversations.items.list(conversation.id).data == []
            with pytest.raises(NotFoundError):
                client.responses.retrieve(events[0].response.id)

            follow_up = client.responses.create(
                model="sdk-conversation-stream",
                input="STREAM-WEB-LIMIT-FOLLOW-UP-410",
                conversation=conversation.id,
                store=True,
            )
            assert follow_up.status == "completed"
            replay = json.dumps(forwarded[-1]["input"])
            assert "STREAM-WEB-LIMIT-410" not in replay
            assert "STREAM-WEB-LIMIT-FOLLOW-UP-410" in replay
            assert "web_search_call" not in replay
        finally:
            client.conversations.delete(conversation.id)

    @pytest.mark.parametrize("client_close_pause", [0.75, 1.5])
    def test_streamed_client_close_can_commit_completed_turn(
        self, witness_backend_client, client_close_pause
    ):
        """An unobserved close may commit a terminal the SDK never consumed."""
        client, forwarded = witness_backend_client
        conversation = client.conversations.create()
        gate = threading.Event()
        ResponsesWitnessHandler.terminal_gate = gate
        try:
            stream = client.responses.create(
                model="sdk-conversation-stream",
                input="STREAM-DISCONNECT-410",
                conversation=conversation.id,
                stream=True,
                store=True,
            )
            first = next(iter(stream))
            assert first.type == "response.created"
            stream.close()
            time.sleep(client_close_pause)
            gate.set()

            deadline = time.monotonic() + 5
            while True:
                items = client.conversations.items.list(conversation.id, order="asc")
                if len(items.data) == 2 or time.monotonic() >= deadline:
                    break
                time.sleep(0.1)
            assert [item.role for item in items.data] == ["user", "assistant"]
            assert client.responses.retrieve(first.response.id).status == "completed"
            follow_up = client.responses.create(
                model="sdk-conversation-stream",
                input="STREAM-DISCONNECT-FOLLOW-UP-410",
                conversation=conversation.id,
                store=True,
            )
            assert follow_up.status == "completed"
            replay = json.dumps(forwarded[-1]["input"])
            assert "STREAM-DISCONNECT-410" in replay
            assert "SDK streamed turn" in replay
        finally:
            gate.set()
            ResponsesWitnessHandler.terminal_gate = None
            client.conversations.delete(conversation.id)

    def test_streamed_append_failure_withholds_committed_terminal(
        self, witness_backend_client
    ):
        """An append failure after early SSE delivery must abort before completion."""
        client, _ = witness_backend_client
        conversation = client.conversations.create()
        gate = threading.Event()
        ResponsesWitnessHandler.terminal_gate = gate
        stream = None
        try:
            stream = client.responses.create(
                model="sdk-conversation-stream",
                input="STREAM-DELETE-410",
                conversation=conversation.id,
                stream=True,
                store=True,
            )
            first = next(iter(stream))
            assert first.type == "response.created"
            client.conversations.delete(conversation.id)
            gate.set()

            observed = []
            try:
                for event in stream:
                    observed.append(event)
            except (APIConnectionError, httpx.RemoteProtocolError, httpx.ReadError):
                pass
            assert not any(event.type == "response.completed" for event in observed)
            assert client.responses.retrieve(first.response.id).status == "completed"
        finally:
            gate.set()
            ResponsesWitnessHandler.terminal_gate = None
            if stream is not None:
                stream.close()

    def test_streamed_local_completion_append_failure_withholds_terminal(
        self, witness_backend_tool_client
    ):
        """A request-side tool-limit completion must append before its SSE terminal."""
        client, _ = witness_backend_tool_client
        conversation = client.conversations.create()
        gate = threading.Event()
        ResponsesWitnessHandler.terminal_gate = gate
        stream = None
        try:
            stream = client.responses.create(
                model="sdk-conversation-stream",
                input="STREAM-LOCAL-DELETE-410",
                conversation=conversation.id,
                stream=True,
                store=True,
                tools=[{"type": "web_search"}],
                max_tool_calls=0,
                extra_headers={"x-user-brave-key": "controlled-test-only"},
            )
            first = next(iter(stream))
            assert first.type == "response.created"
            client.conversations.delete(conversation.id)
            gate.set()

            observed = []
            try:
                for event in stream:
                    observed.append(event)
            except (APIConnectionError, httpx.RemoteProtocolError, httpx.ReadError):
                pass
            assert not any(event.type == "response.completed" for event in observed)
            assert client.responses.retrieve(first.response.id).status == "completed"
        finally:
            gate.set()
            ResponsesWitnessHandler.terminal_gate = None
            if stream is not None:
                stream.close()

    @pytest.mark.parametrize("continuation", [
        "Continue after provider compaction.",
        'Continue: café 東京 🦀 \n\t "quoted" \\ path',
    ])
    def test_sdk_replays_provider_compaction_on_previous_response_id(
        self, provider_compaction_client, continuation
    ):
        """Native provider compaction survives SDK-driven local rehydration."""
        client, forwarded = provider_compaction_client
        first = client.responses.create(
            model=VLLM_MODEL,
            input="Start the provider-compaction conversation.",
            store=True,
        )
        second = client.responses.create(
            model=VLLM_MODEL,
            input=continuation,
            previous_response_id=first.id,
            store=True,
        )

        assert second.status == "completed"
        assert len(forwarded) == 2, forwarded
        replayed = forwarded[1]
        assert any(
            item.get("content") == continuation
            or any(
                part.get("text") == continuation
                for part in item.get("content", [])
                if isinstance(part, dict)
            )
            for item in replayed.get("input", [])
        ), replayed
        assert replayed.get("previous_response_id") is None, replayed
        assert any(
            item.get("type") == "compaction"
            and item.get("id") == "cmp_provider_sdk"
            and item.get("encrypted_content") == "provider-opaque-state"
            for item in replayed.get("input", [])
        ), replayed

    def test_truncation_forwarded_to_backend_through_rehydration(
        self, witness_backend_client
    ):
        """Issue #532: the caller's ``truncation`` must reach the native backend
        on both a fresh turn and a rehydrated continuation.

        The unit test only proves ``truncation`` survives into ``ResponsesState``
        before the proxy rewrites the outbound body. This drives the full native
        pipeline against a recording shim in front of vLLM to prove the backend
        actually *receives* the value on both turns:

        * turn 1 sends ``truncation="auto"`` — forwarded verbatim (no rewrite);
        * turn 2 rehydrates via ``previous_response_id`` and sends
          ``truncation="disabled"`` — the proxy replays history into ``input``
          and strips ``previous_response_id``, but must still forward the
          caller's ``truncation``.

        Guarding both spec values through the rewrite path is exactly what #532
        requires: process conversation history without dropping client-supplied
        request settings.
        """
        client, forwarded = witness_backend_client

        before_first = len(forwarded)
        first = client.responses.create(
            model=VLLM_MODEL,
            input="Remember this nonce: TRUNCATE-4821. Acknowledge it. /no_think",
            temperature=0,
            truncation="auto",
            store=True,
            max_output_tokens=128,
        )
        assert first.status == "completed"

        first_seen = forwarded[before_first:]
        assert first_seen, "backend received no request on the first turn"
        first_backend = first_seen[-1]
        assert first_backend.get("truncation") == "auto", first_backend

        before_second = len(forwarded)
        second = client.responses.create(
            model=VLLM_MODEL,
            input="What nonce did I tell you? Repeat it exactly. /no_think",
            temperature=0,
            previous_response_id=first.id,
            truncation="disabled",
            store=True,
            max_output_tokens=128,
        )
        assert second.status == "completed"

        second_seen = forwarded[before_second:]
        assert second_seen, "backend received no request on the rehydrated turn"
        second_backend = second_seen[-1]
        # The caller's truncation survives the outbound-body rewrite...
        assert second_backend.get("truncation") == "disabled", second_backend
        # ...while previous_response_id is stripped and history is replayed
        # into `input` instead.
        assert second_backend.get("previous_response_id") is None, second_backend
        assert isinstance(second_backend.get("input"), list), second_backend

    def test_complete_conversation_history_replayed_after_delete_and_append(
        self, witness_backend_client
    ):
        """#532: native replay includes every surviving item, not one API page."""
        client, forwarded = witness_backend_client
        conversation = client.conversations.create()
        try:
            # PostgreSQL SDK lanes share tables, and deleting a conversation
            # deliberately retains its item rows. Scope IDs to this conversation.
            expected = []
            for batch in range(6):
                items = [
                    {
                        "id": f"item_replay_{conversation.id}_{batch}_{index}",
                        "type": "message",
                        "role": "user",
                        "content": f"HISTORY-{batch}-{index}",
                    }
                    for index in range(20)
                ]
                client.conversations.items.create(conversation.id, items=items)
                expected.extend(items)
            for item in [expected[0], expected[19], expected[-1]]:
                client.conversations.items.delete(
                    item["id"], conversation_id=conversation.id
                )
                expected.remove(item)
            appended = {
                "id": f"item_replay_{conversation.id}_appended",
                "type": "message",
                "role": "user",
                "content": "HISTORY-APPENDED",
            }
            client.conversations.items.create(conversation.id, items=[appended])
            expected.append(appended)

            before = len(forwarded)
            # The replayed prompt is ~1.2k tokens. The CI inference simulator
            # runs in echo mode and rejects max_output_tokens below the prompt
            # length, so a small budget fails before the replay is observable.
            # A real backend stops at the end of the reply regardless.
            current_input = 'Reply OK. café "quoted". /no_think'
            response = client.responses.create(
                model=VLLM_MODEL,
                conversation=conversation.id,
                input=current_input,
                store=True,
                max_output_tokens=2048,
            )
            assert response.status == "completed"
            requests = forwarded[before:]
            assert len(requests) == 1, requests
            replay = requests[0]["input"]
            texts = []
            for item in replay:
                content = item.get("content", [])
                if isinstance(content, str):
                    texts.append(content)
                else:
                    texts.extend(
                        part["text"]
                        for part in content
                        if part.get("type") in {"input_text", "output_text"}
                    )
            assert texts == [item["content"] for item in expected] + [current_input], (
                "replay must preserve history order and include current input exactly once"
            )

            before = len(forwarded)
            next_input = "Reply OK again. /no_think"
            continuation = client.responses.create(
                model=VLLM_MODEL,
                conversation=conversation.id,
                input=next_input,
                store=True,
                # Echo mode also replays the first response on this turn.
                max_output_tokens=4096 if VLLM_TEST_BACKEND == "simulator" else 2048,
            )
            assert continuation.status == "completed"
            requests = forwarded[before:]
            assert len(requests) == 1, requests
            user_texts = []
            for item in requests[0]["input"]:
                if item.get("role") != "user":
                    continue
                content = item.get("content", [])
                if isinstance(content, str):
                    user_texts.append(content)
                else:
                    user_texts.extend(
                        part["text"]
                        for part in content
                        if part.get("type") == "input_text"
                    )
            assert user_texts == [item["content"] for item in expected] + [
                current_input, next_input
            ], "selected-upstream replay must not duplicate history or current input"
        finally:
            client.conversations.delete(conversation.id)

    @pytest.mark.critical_vllm
    @requires_vllm_compat
    @pytest.mark.parametrize("truncation", ["auto", "disabled"])
    def test_over_context_conversation_history_truncation(
        self, witness_backend_client, truncation
    ):
        """#532: native vLLM, not Praxis, applies the requested context policy."""
        client, forwarded = witness_backend_client
        # vLLM publishes the actual configured limit, which may differ from the
        # model's advertised maximum or the GPU runner's launch defaults.
        with httpx.Client(timeout=10) as backend:
            models = backend.get(f"{VLLM_BASE_URL.rstrip('/')}/v1/models")
            models.raise_for_status()
        model = next(
            item for item in models.json()["data"] if item["id"] == VLLM_MODEL
        )
        context_limit = model.get("max_model_len")
        assert isinstance(context_limit, int) and context_limit > 0, model
        oversized_history = "obsolete " * (context_limit * 2)
        conversation = client.conversations.create(
            items=[
                {"type": "message", "role": "user", "content": oversized_history},
                {"type": "message", "role": "user", "content": "Reply OK. /no_think"},
            ]
        )
        try:
            before = len(forwarded)
            options = {
                "model": VLLM_MODEL,
                "conversation": conversation.id,
                "input": "Reply OK. /no_think",
                "truncation": truncation,
                "max_output_tokens": 32,
                "store": True,
            }
            if truncation == "disabled":
                with pytest.raises(BadRequestError) as error:
                    client.responses.create(**options)
                assert error.value.status_code == 400
                message = str(error.value).lower()
                assert "context" in message or "token" in message, message
            else:
                # vLLM — not Praxis — owns the context policy here. With `auto`
                # it truncates the forwarded over-context history to fit the
                # window; the full ~context-length prefill runs on CPU and can
                # take minutes on a slow runner. Give the client a timeout that
                # outlasts every backend deadline (the witness shim's upstream
                # read, and the IRR step/total budgets) so it always receives an
                # HTTP verdict instead of raising an uncatchable client-side
                # timeout. The small CPU model's native truncation lands right on
                # the context boundary (it does not reserve room for
                # max_output_tokens), so it nondeterministically either completes
                # or rejects the already-forwarded prompt: a clean 400 when it
                # validates up front, a bare 502 when it raises post-prefill and
                # drops the connection, or a 504 when the prefill outruns an IRR
                # deadline. Since vLLM 0.32 the truncated prompt can also leave
                # room for a single output token, so the turn ends `incomplete`
                # on max_output_tokens with no output items. All are legitimate
                # backend outcomes; #532 only requires Praxis to forward the
                # complete history, which the assertions below verify
                # regardless of the backend's verdict.
                try:
                    response = client.with_options(timeout=720).responses.create(
                        **options
                    )
                    assert response.status in {"completed", "incomplete"}
                    output_budget_exhausted = (
                        response.status == "incomplete"
                        and response.incomplete_details is not None
                        and response.incomplete_details.reason == "max_output_tokens"
                    )
                    assert response.output or output_budget_exhausted, response
                    if response.status == "completed":
                        # A successful managed turn must append only its new
                        # input/output items. Existing over-context history is
                        # admitted during rehydration and not recharged during
                        # this append-back.
                        items = client.conversations.items.list(
                            conversation.id, order="asc"
                        ).data
                        assert len(items) > 2, items
                        assert any(
                            item.type == "message" and item.role == "assistant"
                            for item in items[2:]
                        ), items
                except APIStatusError as exc:
                    assert exc.status_code in {400, 502, 504}, exc

            requests = forwarded[before:]
            assert len(requests) == 1, requests
            request = requests[0]
            assert request["truncation"] == truncation
            content = request["input"][0]["content"]
            history_text = content if isinstance(content, str) else content[0]["text"]
            assert history_text == oversized_history, (
                "the gateway must forward complete history even beyond the backend context limit"
            )
            assert len(request["input"]) == 3
        finally:
            client.conversations.delete(conversation.id)

    @requires_real_inference
    def test_conversation_context_and_append_back(self, openai_client):
        conversation = openai_client.conversations.create(
            metadata={"suite": "responses-vllm"},
            items=[
                {
                    "type": "message",
                    "role": "user",
                    "content": "Remember the nonce COPPER-8462.",
                }
            ],
        )

        try:
            response = openai_client.responses.create(
                model=VLLM_MODEL,
                input=("Repeat the nonce from this conversation exactly. /no_think"),
                temperature=0,
                conversation=conversation.id,
                store=True,
                max_output_tokens=128,
            )

            assert response.status == "completed"
            assert "COPPER-8462" in response.output_text

            items = openai_client.conversations.items.list(
                conversation.id,
                order="asc",
            )
            roles = [item.role for item in items.data if item.type == "message"]
            assert roles == ["user", "user", "assistant"], roles
            payload = json.dumps(
                [item.model_dump() for item in items.data],
                default=str,
            )
            assert "COPPER-8462" in payload
            assistant_items = [
                item
                for item in items.data
                if item.type == "message" and item.role == "assistant"
            ]
            assert len(assistant_items) == 1
            assert "COPPER-8462" in assistant_items[0].content[0].text
        finally:
            openai_client.conversations.delete(conversation.id)

    @requires_real_inference
    def test_conversation_multi_turn_append_back(self, openai_client):
        conversation = openai_client.conversations.create()
        try:
            first = openai_client.responses.create(
                model=VLLM_MODEL,
                input="Remember the color ultramarine. /no_think",
                conversation={"id": conversation.id},
                store=True,
                temperature=0,
                # Qwen3 is a hybrid thinking model and its /no_think soft switch
                # is not honored through this backend, so it emits a reasoning
                # block before answering. Budget enough output tokens for the
                # reasoning plus the short answer so the turn completes instead
                # of truncating to status "incomplete".
                max_output_tokens=2048,
            )
            # Ask the model to echo the earlier color rather than recall it in
            # free form: the small CI model reliably repeats an exact token from
            # loaded context but may paraphrase a "which color" question. This
            # still proves the first turn's context was appended back and
            # reloaded for the second turn.
            second = openai_client.responses.create(
                model=VLLM_MODEL,
                input="Repeat the exact color name I told you to remember. /no_think",
                conversation=conversation.id,
                store=True,
                temperature=0,
                max_output_tokens=2048,
            )

            assert first.status == "completed"
            assert second.status == "completed"
            assert "ultramarine" in second.output_text.lower()

            items = openai_client.conversations.items.list(
                conversation.id,
                order="asc",
            )
            # Append-back also persists reasoning items, so assert on the
            # message turns rather than the total item count.
            message_roles = [
                item.role for item in items.data if item.type == "message"
            ]
            assert message_roles == [
                "user",
                "assistant",
                "user",
                "assistant",
            ], message_roles
        finally:
            openai_client.conversations.delete(conversation.id)

    def test_streaming_conversation_append_back_with_store_false(self, openai_client):
        """The SDK observes a completed SSE turn and its local Conversation items."""
        conversation = openai_client.conversations.create()
        try:
            events = _collect_stream(
                openai_client.responses.create(
                    model=VLLM_MODEL,
                    input=[{"role": "user", "content": "Reply with a short greeting. /no_think"}],
                    conversation=conversation.id,
                    stream=True,
                    store=False,
                    temperature=0,
                    max_output_tokens=2048,
                )
            )
            completed = [
                event.response
                for event in events
                if event.type == "response.completed"
            ]
            assert len(completed) == 1, [event.type for event in events]
            assert completed[0].status == "completed"
            assert completed[0].output_text

            items = openai_client.conversations.items.list(conversation.id, order="asc")
            messages = [item for item in items.data if item.type == "message"]
            assert [item.role for item in messages] == ["user", "assistant"]
            assert "short greeting" in messages[0].content[0].text
            assert messages[1].content[0].text == completed[0].output_text, (
                "the appended assistant item must match the streamed terminal output"
            )
        finally:
            openai_client.conversations.delete(conversation.id)

    def test_nonexistent_conversation_is_rejected(self, openai_client):
        with pytest.raises(BadRequestError) as exc_info:
            openai_client.responses.create(
                model=VLLM_MODEL,
                input="This request must not reach vLLM.",
                conversation="conv_00000000000000000000000000000000",
                store=True,
            )
        assert exc_info.value.status_code == 400, "unknown conversation must return 400"
        assert "conv_00000000000000000000000000000000" in str(exc_info.value), "error must name the missing conversation id"

    def test_streaming_rehydrated_response_echoes_previous_response_id(
        self, openai_client
    ):
        """Issue #932 (streaming half): a rehydrated ``stream=True`` turn must
        echo the caller's previous_response_id back inside the SSE lifecycle
        frames.

        Streaming sibling of
        ``test_rehydrated_response_echoes_previous_response_id``. Same contract,
        same full-flow pipeline (store -> stream_events -> rehydrate), but
        stream=True: the proxy replays prior turns via the ``input`` array and
        strips previous_response_id from the upstream request, so the backend
        streams ``previous_response_id: null`` in every response-lifecycle
        frame. The rehydrate filter restores the caller's id into each lifecycle
        frame as it streams -- without buffering the stream -- so the client's
        terminal ``response.completed`` event carries the id it sent.

        The assertions are metadata-only and independent of model output, so
        they stay deterministic with either the simulator or a real backend.

        Manifest linkage: this is the SDK regression counterpart of the
        committed synthetic inference fixture -- coverage feature
        ``responses.native.continuation``, scenario
        ``responses/native-continuation-stream`` (see
        tests/integration/fixtures/inference/). No live recording is committed
        for that feature -- it stays ``synthetic_only`` because a live recording
        requires explicit authorization -- so this SDK test provides the
        gateway-level confidence for the streaming path.
        """
        first = openai_client.responses.create(
            model=VLLM_MODEL,
            input="Say exactly: STREAM-ECHO-BASE /no_think",
            store=True,
            max_output_tokens=128,
        )

        assert first.status == "completed"
        assert first.id

        stream = openai_client.responses.create(
            model=VLLM_MODEL,
            input="Say exactly: STREAM-ECHO-NEXT /no_think",
            previous_response_id=first.id,
            store=True,
            stream=True,
            max_output_tokens=128,
        )

        event_types = []
        lifecycle_previous_ids = []
        final_response = None

        for event in stream:
            event_types.append(event.type)
            # Only response-lifecycle events (created, in_progress, completed)
            # carry a full response resource; delta/item events do not.
            response_obj = getattr(event, "response", None)
            if response_obj is not None:
                lifecycle_previous_ids.append(
                    getattr(response_obj, "previous_response_id", None)
                )
            if event.type == "response.completed":
                final_response = event.response

        assert event_types[0] == "response.created", event_types
        assert event_types[-1] == "response.completed", event_types
        assert final_response is not None, (
            "stream must terminate with a response.completed event; "
            f"got: {event_types}"
        )
        assert final_response.status == "completed", final_response.status

        # Core #932 streaming contract: the terminal event the client observes
        # carries the caller's previous_response_id, not the backend's null.
        assert final_response.previous_response_id == first.id, (
            "the streamed terminal response must echo the caller's "
            "previous_response_id even though the proxy strips it from the "
            "rehydrated upstream request; got: "
            f"{final_response.previous_response_id!r}"
        )

        # The restore rewrites every response-lifecycle frame incrementally, so
        # no streamed frame may still echo the backend's null id.
        assert lifecycle_previous_ids, (
            "the stream must contain at least one response-lifecycle frame; "
            f"got event types: {event_types}"
        )
        assert all(pid == first.id for pid in lifecycle_previous_ids), (
            "every streamed lifecycle frame must carry the restored "
            f"previous_response_id; got: {lifecycle_previous_ids}"
        )

        # Issue #1150: the persisted record (served by GET) must agree with the
        # terminal frame the client observed. The streaming persistence source is
        # an independent ResponsesState.response_object that the incremental wire
        # rewrite never touches, so before the fix the stored response echoed the
        # backend's null even though the streamed terminal carried first.id.
        retrieved = _retrieve_with_retry(openai_client, final_response.id)
        assert retrieved.model == final_response.model
        assert retrieved.previous_response_id == first.id, (
            "the stored streaming response must persist the caller's "
            "previous_response_id, matching the terminal frame the client saw; "
            f"got: {retrieved.previous_response_id!r}"
        )

    def test_streaming_replay_returns_stored_events_in_order(self, openai_client):
        """Local Responses SSE replay: ``GET /v1/responses/{id}?stream=true`` on a
        completed response created with ``stream=true`` replays the exact stored
        event log -- the same normalized events, in original sequence order,
        terminating in the same terminal event -- without reconstructing deltas.

        Metadata-only and provider-neutral: asserts the ``(type,
        sequence_number)`` sequence and terminal identity, not model text, so it
        stays deterministic on the simulator or a real backend.
        """
        live_events = _collect_stream(
            openai_client.responses.create(
                model=VLLM_MODEL,
                input="Say exactly: REPLAY-OK /no_think",
                store=True,
                stream=True,
                max_output_tokens=128,
            )
        )
        terminal = _assert_stream_contract(live_events, require_usage=False)
        response_id = terminal.id
        live_seq = [(event.type, event.sequence_number) for event in live_events]

        # The record and its event log persist as the proxy finishes the body.
        _retrieve_with_retry(openai_client, response_id)

        replay_events = _collect_replay_with_retry(openai_client, response_id)
        replay_seq = [(event.type, event.sequence_number) for event in replay_events]

        # Replay serves the identical normalized events the client observed live,
        # in the same order -- not a reconstruction.
        assert replay_seq == live_seq, (replay_seq, live_seq)
        assert replay_events[0].type == "response.created", replay_seq
        assert replay_events[-1].type in TERMINAL_RESPONSE_EVENTS, replay_seq
        assert replay_events[-1].response.id == response_id
        numbers = [event.sequence_number for event in replay_events]
        assert numbers == sorted(numbers), numbers

    def test_streaming_replay_starting_after_skips_earlier_events(
        self, openai_client
    ):
        """``starting_after=N`` replays only events whose ``sequence_number > N``,
        while still delivering the terminal event."""
        live_events = _collect_stream(
            openai_client.responses.create(
                model=VLLM_MODEL,
                input="Say exactly: REPLAY-CURSOR /no_think",
                store=True,
                stream=True,
                max_output_tokens=128,
            )
        )
        response_id = _assert_stream_contract(live_events, require_usage=False).id
        _retrieve_with_retry(openai_client, response_id)

        full = _collect_replay_with_retry(openai_client, response_id)
        assert len(full) >= 2, [event.type for event in full]

        cursor = full[0].sequence_number
        after = _collect_replay_with_retry(
            openai_client, response_id, starting_after=cursor
        )

        assert after, "replay after the first event must still return events"
        assert all(event.sequence_number > cursor for event in after), [
            event.sequence_number for event in after
        ]
        assert [event.sequence_number for event in after] == [
            event.sequence_number for event in full if event.sequence_number > cursor
        ]
        # The terminal event always survives the cursor so a resumed reader still
        # observes completion.
        assert after[-1].type in TERMINAL_RESPONSE_EVENTS, [
            event.type for event in after
        ]

    def test_streaming_replay_requires_a_stored_event_log(self, openai_client):
        """A response created without ``stream=true`` has no replay log; replaying
        it returns a 400 ``invalid_request_error`` -- never a 404 and never a
        fabricated stream reconstructed from the stored JSON."""
        buffered = openai_client.responses.create(
            model=VLLM_MODEL,
            input="Say exactly: NO-REPLAY /no_think",
            store=True,
            stream=False,
            max_output_tokens=128,
        )
        _retrieve_with_retry(openai_client, buffered.id)

        with pytest.raises(BadRequestError) as exc_info:
            openai_client.responses.retrieve(buffered.id, stream=True)
        assert exc_info.value.status_code == 400, "replaying a non-streamed response must return 400"
        assert "replayable" in str(exc_info.value).lower(), str(exc_info.value)

    def test_streaming_replay_starting_after_requires_stream(self, openai_client):
        """``starting_after`` without ``stream=true`` is rejected with a 400 rather
        than silently returning the plain JSON record."""
        live_events = _collect_stream(
            openai_client.responses.create(
                model=VLLM_MODEL,
                input="Say exactly: CURSOR-NEEDS-STREAM /no_think",
                store=True,
                stream=True,
                max_output_tokens=128,
            )
        )
        response_id = _assert_stream_contract(live_events, require_usage=False).id
        _retrieve_with_retry(openai_client, response_id)

        with pytest.raises(BadRequestError) as exc_info:
            openai_client.responses.retrieve(response_id, starting_after=0)
        assert exc_info.value.status_code == 400, "starting_after without stream must return 400"

    def test_streaming_replay_is_owner_scoped(
        self, openai_client, other_owner_openai_client
    ):
        """Replay honors ownership: another owner in the same tenant gets a 404,
        never another owner's stored events, while the owner still replays."""
        live_events = _collect_stream(
            openai_client.responses.create(
                model=VLLM_MODEL,
                input="Say exactly: REPLAY-PRIVATE /no_think",
                store=True,
                stream=True,
                max_output_tokens=128,
            )
        )
        response_id = _assert_stream_contract(live_events, require_usage=False).id
        _retrieve_with_retry(openai_client, response_id)

        with pytest.raises(NotFoundError):
            other_owner_openai_client.responses.retrieve(response_id, stream=True)

        owner_events = _collect_replay_with_retry(openai_client, response_id)
        assert owner_events[-1].type in TERMINAL_RESPONSE_EVENTS

    def test_streaming_replay_removed_on_delete(self, openai_client):
        """Deleting a response removes its replay log: a subsequent replay returns
        404, matching the plain JSON record's lifecycle."""
        live_events = _collect_stream(
            openai_client.responses.create(
                model=VLLM_MODEL,
                input="Say exactly: REPLAY-DELETE /no_think",
                store=True,
                stream=True,
                max_output_tokens=128,
            )
        )
        response_id = _assert_stream_contract(live_events, require_usage=False).id
        _retrieve_with_retry(openai_client, response_id)

        assert _collect_replay_with_retry(openai_client, response_id)
        assert openai_client.responses.delete(response_id) is None

        with pytest.raises(NotFoundError):
            openai_client.responses.retrieve(response_id, stream=True)

    @pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streaming"])
    def test_conflicting_history_selectors_error_shape(self, openai_client, stream):
        with pytest.raises(BadRequestError) as exc_info:
            openai_client.responses.create(
                model=VLLM_MODEL,
                input="next",
                previous_response_id="resp_previous",
                conversation="conv_existing",
                stream=stream,
            )

        error = exc_info.value
        assert error.status_code == 400, "conflicting history selectors must return 400"
        assert error.body == {
            "code": "mutually_exclusive_parameters",
            "message": (
                "Mutually exclusive parameters. Ensure you are only providing "
                "one of: 'previous_response_id' or 'conversation'."
            ),
            "param": None,
            "type": "invalid_request_error",
        }, "error envelope must report mutually_exclusive_parameters"

    def test_background_mode_is_rejected_before_inference(self, openai_client):
        with pytest.raises(BadRequestError) as exc_info:
            openai_client.responses.create(
                model=VLLM_MODEL,
                input="Run this later.",
                background=True,
            )

        error = exc_info.value
        assert error.status_code == 400, "background mode must return 400"
        assert error.body == {
            "code": "invalid_request_error",
            "message": "background mode is not supported",
            "param": None,
            "type": "invalid_request_error",
        }, "error envelope must report background mode is unsupported"

    @pytest.mark.parametrize("selection", [{}, {"cyber": "daybreak_blue"}])
    def test_access_programs_native_passthrough(self, witness_backend_client, selection):
        client, forwarded = witness_backend_client
        response = client.responses.create(
            model="gpt-5",
            input="SDK access programs passthrough",
            store=False,
            extra_body={"access_programs": selection},
        )
        assert response.status == "completed"
        assert len(forwarded) == 1
        assert forwarded[0]["access_programs"] == selection

    def test_openai_bound_background_create_and_stream(self, witness_backend_client):
        """The stock full-flow pipeline preserves OpenAI-owned background creates."""
        client, forwarded = witness_backend_client

        queued = client.responses.create(
            model="gpt-5",
            input="SDK finite background passthrough",
            background=True,
            store=True,
        )
        assert queued.status == "queued"
        assert queued.background is True

        stream = client.responses.create(
            model="gpt-5",
            input="SDK streaming background passthrough",
            background=True,
            store=True,
            stream=True,
        )
        events = list(stream)
        assert [event.type for event in events] == [
            "response.created",
            "response.completed",
        ]
        streamed = events[-1].response
        assert streamed.status == "completed"
        assert streamed.background is True

        background_creates = [
            body
            for body in forwarded
            if body.get("background") is True and body.get("model") == "gpt-5"
        ]
        assert len(background_creates) == 2
        assert [body.get("input") for body in background_creates] == [
            "SDK finite background passthrough",
            "SDK streaming background passthrough",
        ]
        assert all(body.get("store") is True for body in background_creates)
        assert {body.get("stream", False) for body in background_creates} == {
            False,
            True,
        }

    def test_prompt_template_policy_follows_provider_binding(
        self, witness_backend_client
    ):
        """Managed routes reject prompt templates; OpenAI-owned routes preserve them."""
        client, forwarded = witness_backend_client
        prompt = {
            "id": "pmpt_sdk_provider_policy",
            "version": "2",
            "variables": {"name": "Ada"},
        }

        with pytest.raises(BadRequestError) as exc_info:
            client.responses.create(
                model=VLLM_MODEL,
                input="This managed request must not reach inference.",
                prompt=prompt,
                store=False,
            )

        error = exc_info.value
        assert error.status_code == 400
        assert error.body == {
            "code": "invalid_request_error",
            "message": (
                "prompt templates are supported only for OpenAI-owned upstreams; send prompt content via input (OpenAI deprecated reusable prompts)"
            ),
            "param": None,
            "type": "invalid_request_error",
        }

        response = client.responses.create(
            model="gpt-5",
            input="Use the OpenAI-owned prompt template.",
            prompt=prompt,
            store=False,
        )
        assert response.status == "completed"

        stream = client.responses.create(
            model="gpt-5",
            input="Stream the OpenAI-owned prompt template.",
            prompt=prompt,
            store=False,
            stream=True,
        )
        events = list(stream)
        assert [event.type for event in events] == [
            "response.created",
            "response.completed",
        ]
        assert events[-1].response.status == "completed"

        prompt_creates = [
            body for body in forwarded if body.get("prompt") is not None
        ]
        assert len(prompt_creates) == 2
        assert {body.get("stream", False) for body in prompt_creates} == {
            False,
            True,
        }
        assert all(body["model"] == "gpt-5" for body in prompt_creates)
        assert all(body["prompt"] == prompt for body in prompt_creates)

    def test_previous_input_messages_policy_follows_provider_binding(
        self, witness_backend_client
    ):
        """Managed routes own inference history (#2078).

        A non-empty vLLM ``previous_input_messages`` would put caller-supplied
        history in front of the history Praxis rehydrates, so managed routes
        reject it before inference on first turns and continuations in both
        store modes. Absent, null, and empty values pass. OpenAI-owned routes
        forward the extension unchanged.
        """
        client, forwarded = witness_backend_client
        injected = [{"role": "user", "content": "INJECTED-NEVER-PERSISTED"}]

        stored = client.responses.create(
            model="sdk-conversation-stream",
            input="PRAXIS-PERSISTED-TURN",
            store=True,
        )
        assert stored.status == "completed"

        forwarded.clear()
        for stream in (False, True):
            for store in (True, False):
                for previous_response_id in (None, stored.id):
                    kwargs = {"previous_response_id": previous_response_id} if previous_response_id else {}
                    with pytest.raises(BadRequestError) as exc_info:
                        client.responses.create(
                            model="sdk-conversation-stream",
                            input="follow up",
                            store=store,
                            stream=stream,
                            extra_body={"previous_input_messages": injected},
                            **kwargs,
                        )
                    error = exc_info.value
                    assert error.status_code == 400
                    assert error.body["type"] == "invalid_request_error"
                    assert error.body["code"] == "unsupported_parameter"
                    assert error.body["param"] == "previous_input_messages"
                    assert error.body["message"] == (
                        "previous_input_messages is not supported on gateway-managed routes; "
                        "include earlier messages in input, or resume stored history with "
                        "previous_response_id or conversation."
                    )
        assert forwarded == [], "rejected requests must not reach inference"

        for value in (None, []):
            response = client.responses.create(
                model="sdk-conversation-stream",
                input="follow up",
                previous_response_id=stored.id,
                extra_body={"previous_input_messages": value},
            )
            assert response.status == "completed"
        continuation = client.responses.create(
            model="sdk-conversation-stream",
            input="follow up",
            previous_response_id=stored.id,
        )
        assert continuation.status == "completed"
        assert len(forwarded) == 3
        assert all(not body.get("previous_input_messages") for body in forwarded)
        assert all(
            "INJECTED-NEVER-PERSISTED" not in json.dumps(body) for body in forwarded
        )
        for body in forwarded:
            items = body["input"]
            assert isinstance(items, list), "continuations must carry rehydrated history"
            serialized = [json.dumps(item) for item in items]
            seeded = [i for i, item in enumerate(serialized) if "PRAXIS-PERSISTED-TURN" in item]
            follow_up = [i for i, item in enumerate(serialized) if "follow up" in item]
            assert seeded, "the stored turn must reach inference"
            assert follow_up, "the new turn must reach inference"
            assert seeded[0] < follow_up[-1], "stored history must precede the new turn"

        forwarded.clear()
        for stream in (False, True):
            response = client.responses.create(
                model="gpt-5",
                input="OpenAI-owned history extension.",
                store=False,
                stream=stream,
                extra_body={"previous_input_messages": injected},
            )
            if stream:
                events = list(response)
                assert events[-1].type == "response.completed"
            else:
                assert response.status == "completed"
        assert len(forwarded) == 2
        assert all(body["model"] == "gpt-5" for body in forwarded)
        assert all(body["previous_input_messages"] == injected for body in forwarded)

    @pytest.mark.critical_vllm
    @requires_real_inference
    def test_doc_extract_inline_file_to(self, openai_client):
        """Issue #397: inline file_data is extracted to input_text and
        consumed by vLLM inference.

        Sends an input_file with base64-encoded text through the full
        pipeline (file_resolve → doc_extract → responses_proxy → vLLM).
        The doc_extract filter converts the input_file to input_text
        before forwarding. Asserts a unique marker from the document
        appears in the model output, proving vLLM consumed the
        extracted text.
        """
        marker = "PRAXIS-DOC-9271"
        file_content = f"The secret marker is: {marker}"
        file_data = (
            "data:text/plain;base64," + base64.b64encode(file_content.encode()).decode()
        )

        response = openai_client.responses.create(
            model=VLLM_MODEL,
            input=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_file",
                            "filename": "document.txt",
                            "file_data": file_data,
                        },
                        {
                            "type": "input_text",
                            "text": (
                                "What marker appears in the document? "
                                "Repeat it exactly. /no_think"
                            ),
                        },
                    ],
                }
            ],
            temperature=0,
            store=False,
            max_output_tokens=256,
        )

        assert response.status == "completed"
        assert marker in response.output_text, (
            f"vLLM should produce output containing the document "
            f"marker '{marker}'; got: {response.output_text}"
        )

    @pytest.mark.critical_vllm
    @requires_real_inference
    def test_file_id_resolution(self, openai_client):
        """End-to-end: upload to OGX via Praxis, reference by file_id,
        verify vLLM output contains the file content.

        Pipeline: file_resolve (OGX) -> doc_extract -> responses_proxy -> vLLM
        """
        marker = "PRAXIS-OGX-FILE-4829"
        file_content = f"The secret marker is: {marker}"

        uploaded = openai_client.files.create(
            file=("marker-document.txt", io.BytesIO(file_content.encode())),
            purpose="user_data",
        )
        file_id = uploaded.id

        try:
            response = openai_client.responses.create(
                model=VLLM_MODEL,
                input=[
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {
                                "type": "input_file",
                                "file_id": file_id,
                            },
                            {
                                "type": "input_text",
                                "text": (
                                    "What marker appears in the document? "
                                    "Repeat it exactly. /no_think"
                                ),
                            },
                        ],
                    }
                ],
                temperature=0,
                store=False,
                max_output_tokens=128,
            )

            assert response.status == "completed"
            assert marker in response.output_text, (
                f"vLLM should produce output containing the file marker "
                f"'{marker}'; got: {response.output_text}"
            )
        finally:
            try:
                openai_client.files.delete(file_id)
            except Exception:
                pass

    def test_client_function_call_returns(self, openai_client):
        """Client-side function tools are returned without auto-execution.

        The unified agentic pipeline's openai_agentic_loop only auto-executes
        hosted tools (file_search, web_search, MCP); a bare client-side
        function_call has no hosted dispatcher, so the loop terminates
        (action=done) and passes the function_call through to the client.
        Validates that vLLM produces a well-formed function_call through the
        proxy.
        """
        response = openai_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the get_weather function for Paris. "
                "Do not answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                }
            ],
            temperature=0,
            store=False,
            max_output_tokens=256,
        )

        assert response.status == "completed"

        function_calls = [
            item for item in response.output if item.type == "function_call"
        ]
        assert len(function_calls) >= 1, (
            "vLLM should return at least one function_call; "
            f"got output types: {[i.type for i in response.output]}"
        )
        fc = function_calls[0]
        assert fc.name == "get_weather"
        args = json.loads(fc.arguments)
        assert "city" in args, f"function arguments should contain city: {args}"

    @pytest.mark.critical_vllm
    @requires_real_inference
    def test_client_function_call_output_resumes_inference(
        self,
        openai_client,
    ):
        first = openai_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call get_weather for Paris and wait for its result. /no_think"
            ),
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get the current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                        "additionalProperties": False,
                    },
                    "strict": True,
                }
            ],
            tool_choice={"type": "function", "name": "get_weather"},
            store=True,
            max_output_tokens=256,
        )
        function_calls = [item for item in first.output if item.type == "function_call"]
        assert len(function_calls) == 1, first.output

        second = openai_client.responses.create(
            model=VLLM_MODEL,
            previous_response_id=first.id,
            input=[
                {
                    "type": "function_call_output",
                    "call_id": function_calls[0].call_id,
                    "output": "The weather is 72F and sunny.",
                },
                # Give the model an explicit instruction to report the tool
                # result. Without a directive the small CI model may resume with
                # an empty assistant message; this keeps the test focused on the
                # proxy resuming inference from a client-provided function output.
                {
                    "type": "message",
                    "role": "user",
                    "content": "Tell me the weather using the tool result. /no_think",
                },
            ],
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get the current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                        "additionalProperties": False,
                    },
                    "strict": True,
                }
            ],
            tool_choice="none",
            store=True,
            temperature=0,
            max_output_tokens=256,
        )

        assert second.status == "completed"
        assert "72" in second.output_text or "sunny" in second.output_text.lower()

    @requires_vllm_compat
    def test_generation_parameters_are_reflected(self, openai_client):
        response = openai_client.responses.create(
            model=VLLM_MODEL,
            input="Say exactly: PARAMS-OK /no_think",
            temperature=0,
            top_p=1,
            parallel_tool_calls=False,
            truncation="disabled",
            store=False,
            max_output_tokens=128,
        )

        assert response.status == "completed"
        assert "PARAMS-OK" in response.output_text
        assert response.temperature == 0
        assert response.top_p == 1
        assert response.parallel_tool_calls is False
        assert response.truncation == "disabled"

    @requires_vllm_compat
    def test_max_output_tokens_reports_incomplete(self, openai_client):
        response = openai_client.responses.create(
            model=VLLM_MODEL,
            input="Write a long explanation of network proxies. /no_think",
            store=False,
            max_output_tokens=1,
        )

        assert response.status == "incomplete"
        assert response.error is None
        assert response.incomplete_details is not None
        assert response.incomplete_details.reason == "max_output_tokens"

    def test_streaming_through_irr(self, openai_client):
        """Stream a Responses request through a terminal IRR step."""
        stream = openai_client.responses.create(
            model=VLLM_MODEL,
            input="Say exactly: STREAM-OK /no_think",
            temperature=0,
            store=False,
            stream=True,
            max_output_tokens=128,
        )

        events = _collect_stream(stream)
        terminal = _assert_stream_contract(
            events,
            expected_text="STREAM-OK",
        )
        assert terminal.status == "completed"


class TestResponsesReasoningVLLM:
    """Reasoning-dialect translation exercised through the OpenAI SDK."""

    @pytest.mark.parametrize("preferred_field", [True, False], ids=["preferred", "legacy"])
    def test_streaming_reasoning_sdk_events_and_stored_continuation(
        self, reasoning_capture_client, preferred_field,
    ):
        """The SDK consumes raw reasoning events and persisted reasoning-only output."""
        client, forwarded = reasoning_capture_client
        ChatCaptureHandler.stream_deltas = [
            {
                "reasoning": "I picked " if preferred_field else "",
                "reasoning_content": "ignored" if preferred_field else "I picked ",
            },
            {"reasoning_content": "42."},
        ]
        with client.responses.stream(model=CHAT_TRANSLATION_MODEL, input="Pick a number.", store=True) as stream:
            events = list(stream)
            final = stream.get_final_response()
        deltas = [event for event in events if event.type == "response.reasoning_text.delta"]
        assert "".join(event.delta for event in deltas) == "I picked 42."
        assert all(event.content_index == 0 and event.output_index == 0 for event in deltas)
        assert final.status == "completed"
        assert len(final.output) == 1
        item = final.output[0]
        assert item.type == "reasoning" and item.summary == []
        assert item.content[0].type == "reasoning_text"
        assert item.content[0].text == "I picked 42."
        assert all(event.item_id == item.id for event in deltas)
        done = next(event for event in events if event.type == "response.reasoning_text.done")
        assert done.text == item.content[0].text
        stored = client.responses.retrieve(final.id)
        assert stored.output[0].model_dump() == item.model_dump()
        client.responses.create(model=CHAT_TRANSLATION_MODEL, previous_response_id=final.id, input="Which number?", store=False)
        assert forwarded[-1]["messages"][1] == {
            "role": "assistant", "content": None, "reasoning": "I picked 42.",
        }

    @pytest.mark.parametrize("with_tool_call", [False, True], ids=["answer", "answer-then-tool"])
    def test_late_reasoning_stays_with_its_stored_assistant_turn(
        self, reasoning_capture_client, with_tool_call,
    ):
        client, forwarded = reasoning_capture_client
        ChatCaptureHandler.stream_deltas = [{"content": "Earlier answer."}]
        with client.responses.stream(model=CHAT_TRANSLATION_MODEL, input="First turn.", store=True) as stream:
            list(stream)
            first = stream.get_final_response()
        ChatCaptureHandler.stream_deltas = [{"content": "Done."}, {"reasoning": "I picked 42."}]
        if with_tool_call:
            ChatCaptureHandler.stream_deltas.append({"tool_calls": [{
                "index": 0, "id": "call_lookup", "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }]})
        with client.responses.stream(
            model=CHAT_TRANSLATION_MODEL, previous_response_id=first.id, input="Pick a number.", store=True,
        ) as stream:
            list(stream)
            second = stream.get_final_response()
        expected_types = ["message", "reasoning"] + (["function_call"] if with_tool_call else [])
        assert [item.type for item in second.output] == expected_types
        stored = client.responses.retrieve(second.id)
        # The stream helper adds SDK-only `parsed=None` to text content.
        assert [item.model_dump(exclude_none=True) for item in stored.output] == [
            item.model_dump(exclude_none=True) for item in second.output
        ]
        continuation = [{"role": "user", "content": "Which number?"}]
        if with_tool_call:
            continuation.insert(0, {"type": "function_call_output", "call_id": "call_lookup", "output": "42"})
        client.responses.create(
            model=CHAT_TRANSLATION_MODEL, previous_response_id=second.id, input=continuation, store=False,
        )
        messages = forwarded[-1]["messages"]
        assert messages[1] == {"role": "assistant", "content": "Earlier answer."}
        assert messages[3] == {"role": "assistant", "content": "Done.", "reasoning": "I picked 42."}
        if with_tool_call:
            assert messages[4]["tool_calls"][0]["id"] == "call_lookup"
            assert "reasoning" not in messages[4]
            assert messages[5]["role"] == "tool"
        assert messages[-1] == {"role": "user", "content": "Which number?"}
        # Rehydrating the reordered history must preserve the service's stored
        # client-facing output, including its original streamed item order.
        assert client.responses.retrieve(second.id).output == stored.output

    @pytest.mark.parametrize("bad_delta", [
        {"reasoning": {"invalid": "provider-private-data"}},
        {"reasoning": "x" * 65536},
    ], ids=["malformed", "over-budget"])
    def test_streaming_reasoning_failure_has_no_completed_items(self, reasoning_capture_client, bad_delta):
        client, _ = reasoning_capture_client
        ChatCaptureHandler.stream_deltas = [{"reasoning": "valid prefix"}, bad_delta]
        events = list(client.responses.create(
            model=CHAT_TRANSLATION_MODEL, input="Think.", stream=True, store=False,
        ))
        assert events[-1].type == "response.failed"
        assert events[-1].response.output == []
        assert not any(event.type == "response.output_item.done" for event in events)
        assert not any(event.type == "response.reasoning_text.done" for event in events)
        assert "provider-private-data" not in events[-1].model_dump_json()
        deltas = [event.delta for event in events if event.type == "response.reasoning_text.delta"]
        assert deltas == ["valid prefix"]

    @requires_real_inference
    def test_live_streaming_reasoning_translation(self, reasoning_client):
        """Exercise the dialect against the configured live vLLM endpoint."""
        with reasoning_client.responses.stream(
            model=CHAT_TRANSLATION_MODEL, input="What is 17 times 23? Think before answering.",
            max_output_tokens=1024, store=True,
        ) as stream:
            events = list(stream)
        terminal_event = events[-1]
        assert terminal_event.type in {"response.completed", "response.incomplete"}, terminal_event.type
        final = terminal_event.response
        assert final.status in {"completed", "incomplete"}
        deltas = [event for event in events if event.type == "response.reasoning_text.delta"]
        assert deltas, "the configured reasoning model must emit raw reasoning"
        item = next(item for item in final.output if item.type == "reasoning")
        assert item.summary == []
        assert item.content[0].text == "".join(event.delta for event in deltas)
        assert all(event.item_id == item.id for event in deltas)
        stored = reasoning_client.responses.retrieve(final.id)
        assert stored.output[0].model_dump() == final.output[0].model_dump()

    @pytest.mark.parametrize("streaming", [False, True])
    def test_reasoning_summary_auto_is_best_effort(self, reasoning_client, streaming):
        """`auto` asks for a summary if one is cheap; vLLM answers without one.

        Codex 0.166.0 sends `reasoning.summary: "auto"` on every request, so
        rejecting it broke a real client rather than surfacing a capability gap.
        The request must reach the backend and come back with no summary items.
        """
        response = reasoning_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="What is 2+2? Think briefly, then answer.",
            reasoning={"summary": "auto"},
            temperature=0,
            stream=streaming,
            store=False,
            max_output_tokens=1024,
        )
        if streaming:
            terminals = [
                event for event in response
                if event.type in ("response.completed", "response.incomplete")
            ]
            assert terminals, "a best-effort summary request must complete rather than fail closed"
            output = terminals[-1].response.output
        else:
            # The contract under test is "not rejected"; a reasoning model may
            # still stop at the token cap, which is not a summary failure.
            assert response.status in ("completed", "incomplete"), response.status
            output = response.output
        for item in output:
            if item.type == "reasoning":
                assert item.summary == [], "a best-effort summary must stay empty"

    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("summary", ["concise", "detailed"])
    def test_explicit_reasoning_summary_request_is_rejected(self, reasoning_client, streaming, summary):
        """vLLM has no safe-summary contract, so an explicit request is a 400."""
        with pytest.raises(BadRequestError) as exc_info:
            reasoning_client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input="What is 2+2?",
                reasoning={"summary": summary},
                stream=streaming,
                store=False,
                max_output_tokens=64,
            )
        assert exc_info.value.status_code == 400, "explicit reasoning summary request must return 400"

    def test_non_object_reasoning_is_rejected(self, reasoning_client):
        """A proxy-owned `reasoning` field that is neither object nor null is a 400."""
        response = httpx.post(
            f"{str(reasoning_client.base_url).rstrip('/')}/responses",
            headers={"Authorization": "Bearer test", **TRUSTED_OWNER_HEADERS},
            json={
                "model": CHAT_TRANSLATION_MODEL,
                "input": "What is 2+2?",
                "reasoning": True,
                "store": False,
            },
            timeout=30,
        )
        assert response.status_code == 400, "non-object reasoning must return 400"
        error = response.json()["error"]
        assert error["type"] == "invalid_request_error", "error envelope type must be invalid_request_error"

    def test_reasoning_dialect_promotes_raw_reasoning_to_an_item(
        self, reasoning_client,
    ):
        """A thinking response yields a reasoning item, never a leaked summary."""
        response = reasoning_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="What is 2+2? Think briefly, then answer.",
            reasoning={"effort": "low"},
            temperature=0,
            store=True,
            # The continuation contract accepts only completed stored
            # responses. Leave enough room for Qwen3's reasoning block and
            # terminal answer instead of treating a token-capped response as a
            # valid continuation parent.
            max_output_tokens=1024,
        )

        assert response.status == "completed", response.status
        output_types = [item.type for item in response.output]
        assert output_types, "response must carry at least one output item"

        for item in response.output:
            if item.type != "reasoning":
                continue
            # Raw chain-of-thought lives only in the reasoning item content and
            # must never leak into the summary array.
            assert item.summary == [], item.summary
            assert item.content, "reasoning item must carry content"
            assert item.content[0].type == "reasoning_text"
            assert item.content[0].text

        continuation = reasoning_client.responses.create(
            model=CHAT_TRANSLATION_MODEL, previous_response_id=response.id,
            input="Now give the answer briefly.",
            temperature=0, store=False, max_output_tokens=128,
        )
        assert continuation.status in ("completed", "incomplete"), continuation.status
        assert continuation.output, "stored reasoning continuation must produce output"

    def test_replayed_reasoning_item_uses_the_assistant_reasoning_field(
        self, reasoning_capture_client,
    ):
        """A rehydrated reasoning item is folded back into its assistant turn."""
        client, forwarded = reasoning_capture_client

        before = len(forwarded)
        response = client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input=[
                {"role": "user", "content": "Pick a number and remember it."},
                {
                    "type": "reasoning",
                    "content": [
                        {"type": "reasoning_text", "text": "I picked 42."}
                    ],
                },
                {"role": "assistant", "content": "Done."},
                {"role": "user", "content": "What number did you pick? /no_think"},
            ],
            reasoning={"effort": "low"},
            tools=[{"type": "function", "name": "lookup", "parameters": {
                "type": "object", "properties": {},
            }}],
            tool_choice="auto",
            temperature=0,
            store=False,
            max_output_tokens=64,
        )
        assert response.status in ("completed", "incomplete"), response.status

        assert response.reasoning.effort == "low"
        assert response.tools[0].type == "function"
        assert response.tools[0].name == "lookup"
        assert response.tool_choice == "auto"

        seen = forwarded[before:]
        assert seen, "backend received no request"
        assert seen[-1]["reasoning_effort"] == "low"
        assert seen[-1]["tools"][0]["function"]["name"] == "lookup"
        assert seen[-1]["tool_choice"] == "auto"
        messages = seen[-1].get("messages")
        assert isinstance(messages, list), seen[-1]
        assistant = next(
            (m for m in messages if m.get("role") == "assistant"), None
        )
        assert assistant is not None, messages
        assert assistant.get("content") == "Done.", assistant
        assert assistant.get("reasoning") == "I picked 42.", assistant

    @pytest.mark.parametrize("streaming", [False, True])
    def test_reasoning_summary_auto_is_best_effort_against_a_capture(
        self, reasoning_capture_client, streaming,
    ):
        """`auto` is forwarded with no summary and answered with no summary.

        The mock Chat backend emits reasoning, so the summary assertion does not
        depend on live model output: whatever reasoning comes back, its summary
        must stay empty.
        """
        client, forwarded = reasoning_capture_client
        before = len(forwarded)
        response = client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="What is 2+2?",
            reasoning={"summary": "auto"},
            stream=streaming,
            store=False,
            max_output_tokens=64,
        )
        if streaming:
            terminals = [
                event for event in response if event.type == "response.completed"
            ]
            assert terminals, "a best-effort summary request must complete rather than fail closed"
            resource = terminals[-1].response
        else:
            assert response.status in ("completed", "incomplete"), response.status
            resource = response
        output = resource.output

        assert resource.reasoning.summary == "auto", resource.reasoning

        seen = forwarded[before:]
        assert len(seen) == 1, seen
        assert "summary" not in seen[0], seen[0]
        assert "generate_summary" not in seen[0], seen[0]

        for item in output:
            if item.type == "reasoning":
                assert item.summary == [], "a best-effort summary must stay empty"

    @pytest.mark.parametrize("summary", ["concise", "detailed"])
    @pytest.mark.parametrize("field", ["summary", "generate_summary"])
    def test_explicit_reasoning_summary_is_rejected_against_a_capture(
        self, reasoning_capture_client, summary, field,
    ):
        """An explicit summary value still fails closed before the backend."""
        client, forwarded = reasoning_capture_client
        before = len(forwarded)
        with pytest.raises(BadRequestError) as exc_info:
            client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input="What is 2+2?",
                reasoning={field: summary},
                store=False,
                max_output_tokens=64,
            )
        assert exc_info.value.status_code == 400
        assert f"`reasoning.{field}`" in exc_info.value.response.json()["error"]["message"]
        assert forwarded[before:] == [], "a rejected summary must not reach the backend"

    @pytest.mark.parametrize("mode", ["pro", "future"])
    def test_explicit_reasoning_mode_is_rejected_before_inference(
        self, reasoning_capture_client, mode,
    ):
        client, forwarded = reasoning_capture_client
        with pytest.raises(BadRequestError) as exc_info:
            client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input="What is 2+2?",
                extra_body={"reasoning": {"mode": mode}},
                store=False,
                stream=False,
            )
        assert exc_info.value.status_code == 400
        message = exc_info.value.response.json()["error"]["message"]
        assert f'`reasoning.mode` "{mode}"' in message
        assert forwarded == [], "an unsupported execution mode must fail before inference"

    @pytest.mark.parametrize("streaming", [False, True], ids=["finite", "streaming"])
    def test_standard_reasoning_mode_uses_backend_default(self, reasoning_capture_client, streaming):
        client, forwarded = reasoning_capture_client
        result = client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="What is 2+2?",
            extra_body={"reasoning": {"mode": "standard"}},
            store=False,
            stream=streaming,
        )
        resource = result
        if streaming:
            resource = next(
                event.response for event in _collect_stream(result)
                if event.type == "response.completed"
            )
        assert resource.status == "completed"
        assert "mode" not in resource.reasoning.model_dump(exclude_unset=True)
        assert len(forwarded) == 1
        assert "reasoning" not in forwarded[0]

    @pytest.mark.parametrize("streaming", [False, True], ids=["finite", "streaming"])
    @pytest.mark.parametrize(
        "reasoning_capture_client",
        [{"dialect": "vllm", "allow_lossy_features": ["reasoning_mode"]}],
        indirect=True,
    )
    def test_reasoning_mode_can_be_discarded_only_with_operator_opt_in(
        self, reasoning_capture_client, streaming,
    ):
        client, forwarded = reasoning_capture_client
        result = client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="What is 2+2?",
            extra_body={"reasoning": {"mode": "pro"}},
            store=False,
            stream=streaming,
        )
        resource = result
        if streaming:
            resource = next(
                event.response for event in _collect_stream(result)
                if event.type == "response.completed"
            )
        assert resource.status == "completed"
        assert "mode" not in resource.reasoning.model_dump(exclude_unset=True)
        assert len(forwarded) == 1
        assert "reasoning" not in forwarded[0]

    def test_all_turns_context_is_supported_by_enabled_dialect(self, reasoning_capture_client):
        client, forwarded = reasoning_capture_client
        response = client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="What is 2+2?",
            extra_body={"reasoning": {"context": "all_turns"}},
            store=False,
            stream=False,
        )
        assert response.status == "completed"
        assert response.reasoning.context == "all_turns"
        assert len(forwarded) == 1
        assert "reasoning" not in forwarded[0]

    def test_current_turn_continuation_is_rejected_before_old_reasoning_replay(
        self, reasoning_capture_client,
    ):
        client, forwarded = reasoning_capture_client
        first = client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="Pick a number.",
            store=True,
            stream=False,
        )
        assert any(item.type == "reasoning" for item in first.output)

        with pytest.raises(BadRequestError) as exc_info:
            client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                previous_response_id=first.id,
                input="Now answer.",
                extra_body={"reasoning": {"context": "current_turn"}},
                store=False,
                stream=False,
            )
        assert exc_info.value.status_code == 400
        assert "cannot honor the requested" in exc_info.value.response.json()["error"]["message"]
        assert len(forwarded) == 1, "the continuation with an unsupported policy must not reach inference"

    @pytest.mark.parametrize("context", ["current_turn", "all_turns"])
    @pytest.mark.parametrize("reasoning_capture_client", ["none"], indirect=True)
    def test_context_policy_without_reasoning_dialect_is_rejected(
        self, reasoning_capture_client, context,
    ):
        client, forwarded = reasoning_capture_client
        with pytest.raises(BadRequestError) as exc_info:
            client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input="What is 2+2?",
                extra_body={"reasoning": {"context": context}},
                store=False,
                stream=False,
            )
        assert exc_info.value.status_code == 400
        assert "cannot honor the requested" in exc_info.value.response.json()["error"]["message"]
        assert forwarded == [], "an unsupported replay policy must fail before inference"

    @pytest.mark.parametrize(
        "reasoning_capture_client",
        [{"dialect": "none", "allow_lossy_features": ["reasoning_context"]}],
        indirect=True,
    )
    def test_ignored_all_turns_context_is_not_echoed(self, reasoning_capture_client):
        client, forwarded = reasoning_capture_client
        ChatCaptureHandler.finite_choices = [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "42"},
        }]
        result = client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="Answer with a number.",
            extra_body={"reasoning": {"context": "all_turns"}},
            store=False,
        )
        assert result.status == "completed"
        assert "context" not in result.reasoning.model_dump(exclude_unset=True)
        assert len(forwarded) == 1
        assert "reasoning" not in forwarded[0]

    @pytest.mark.parametrize("streaming", [False, True], ids=["finite", "streaming"])
    @pytest.mark.parametrize(
        "reasoning_capture_client",
        [{"dialect": "vllm", "allow_lossy_features": ["reasoning_context"]}],
        indirect=True,
    )
    def test_current_turn_opt_in_still_replays_stored_reasoning(
        self, reasoning_capture_client, streaming,
    ):
        client, forwarded = reasoning_capture_client
        first = client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="Pick a number.",
            store=True,
            stream=False,
        )
        result = client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            previous_response_id=first.id,
            input="Now answer.",
            extra_body={"reasoning": {"context": "current_turn"}},
            store=False,
            stream=streaming,
        )
        if streaming:
            events = _collect_stream(result)
            for name in ("response.created", "response.in_progress", "response.completed"):
                assert next(event.response for event in events if event.type == name).reasoning.context == "all_turns"
        else:
            assert result.status == "completed"
            assert result.reasoning.context == "all_turns"
        assert len(forwarded) == 2
        prior_reasoning = [
            message.get("reasoning")
            for message in forwarded[1]["messages"]
            if message.get("role") == "assistant"
        ]
        assert "I picked 42." in prior_reasoning

    def test_reasoning_only_stored_continuation(self, reasoning_capture_client):
        client, forwarded = reasoning_capture_client
        first = client.responses.create(
            model=CHAT_TRANSLATION_MODEL, input="Pick a number.", store=True, stream=False,
        )
        assert len(first.output) == 1
        assert first.output[0].type == "reasoning"
        client.responses.create(
            model=CHAT_TRANSLATION_MODEL, previous_response_id=first.id,
            input="Now answer.", store=False, stream=False,
        )
        assert len(forwarded) == 2
        assert forwarded[1]["messages"] == [
            {"role": "user", "content": "Pick a number."},
            {"role": "assistant", "content": None, "reasoning": "I picked 42."},
            {"role": "user", "content": "Now answer."},
        ]

    @pytest.mark.parametrize("reasoning_capture_client", ["agentic"], indirect=True)
    @pytest.mark.parametrize("late", [False, True], ids=["reasoning-first", "reasoning-late"])
    def test_agentic_stored_reasoning_is_replayed_once(self, reasoning_capture_client, late):
        client, forwarded = reasoning_capture_client
        thought = "x" * 40_000
        deltas = [{"reasoning": thought}, {"content": "Answer"}]
        ChatCaptureHandler.stream_deltas = list(reversed(deltas)) if late else deltas
        with client.responses.stream(model=CHAT_TRANSLATION_MODEL, input="Question", store=True) as stream:
            list(stream)
            first = stream.get_final_response()
        assert first.status == "completed"
        # The client-facing output keeps its announced order.
        stored = client.responses.retrieve(first.id)
        assert [item.type for item in stored.output] == (
            ["message", "reasoning"] if late else ["reasoning", "message"]
        )
        client.responses.create(
            model=CHAT_TRANSLATION_MODEL, previous_response_id=first.id, input="Continue", store=False,
        )
        # The forwarded history carries the reasoning exactly once, attached to its answer.
        assistants = [item for item in forwarded[-1]["messages"] if item["role"] == "assistant"]
        assert assistants == [{"role": "assistant", "content": "Answer", "reasoning": thought}]

    @pytest.mark.parametrize("item", [
        {"type": "reasoning", "encrypted_content": "opaque", "summary": []},
        {"type": "reasoning", "summary": []},
        {"type": "reasoning", "content": "invalid"},
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": None}]},
    ])
    def test_unreplayable_reasoning_rejected(self, reasoning_capture_client, item):
        client, forwarded = reasoning_capture_client
        with pytest.raises(BadRequestError, match="reasoning input item"):
            client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input=[item, {"role": "user", "content": "Continue."}],
                store=False, stream=False,
            )
        assert not forwarded, "unreplayable reasoning must fail before forwarding"

    @pytest.mark.parametrize("reasoning_capture_client", ["none"], indirect=True)
    @pytest.mark.parametrize("following", [
        [],
        [{"role": "assistant", "content": "Done."}],
        [{"type": "function_call", "call_id": "call_1",
          "name": "lookup", "arguments": "{}"}],
    ])
    def test_reasoning_requires_dialect(self, reasoning_capture_client, following):
        client, forwarded = reasoning_capture_client
        with pytest.raises(BadRequestError, match="a reasoning dialect must be configured"):
            client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input=[{
                    "type": "reasoning",
                    "content": [{"type": "reasoning_text", "text": "I picked 42."}],
                }, *following],
                store=False, stream=False,
            )
        assert not forwarded, "disabled reasoning replay must fail before forwarding"


class TestResponsesCompactionVLLM:
    """Live coverage for automatic context-management compaction."""

    def test_prompt_template_is_rejected_by_combined_request_filter(
        self, compact_client
    ):
        with pytest.raises(BadRequestError) as exc_info:
            compact_client.responses.create(
                model=VLLM_MODEL,
                input="This prompt reference must not reach inference.",
                prompt={"id": "pmpt_compact_rejected"},
                store=False,
            )

        error = exc_info.value
        assert error.status_code == 400
        assert error.type == "invalid_request_error"
        assert error.body["message"] == (
            "prompt templates are supported only for OpenAI-owned upstreams; send prompt content via input (OpenAI deprecated reusable prompts)"
        )

    def test_invalid_compaction_threshold_is_rejected(self, compact_client):
        with pytest.raises(BadRequestError) as exc_info:
            compact_client.responses.create(
                model=VLLM_MODEL,
                input="This request must not reach vLLM.",
                context_management=[
                    {
                        "type": "compaction",
                        "compact_threshold": 999,
                    }
                ],
                store=False,
            )
        assert exc_info.value.status_code == 400, "invalid compaction threshold must return 400"
        assert "compact_threshold" in str(exc_info.value), "error must name the compact_threshold field"

    def test_explicit_compact_rejects_malformed_input_content(self, compact_client):
        """Issue #1403: a message item whose ``content`` is wrong-typed must fail
        with 400 before any summarization callout, not be silently formatted into
        empty text and compacted/stored anyway.

        ``extra_body`` injects the malformed field verbatim so the request body
        carries ``content: 123``, which the typed ``input`` parameter would not
        let a caller express.
        """
        before = len(CompactionHandler.requests)
        with pytest.raises(BadRequestError) as exc_info:
            compact_client.responses.compact(
                model=VLLM_MODEL,
                extra_body={"input": [{"role": "user", "content": 123}]},
            )

        error = exc_info.value
        assert error.status_code == 400, "malformed content must return 400"
        assert error.type == "invalid_request_error"
        assert "content" in str(error), "error must name the offending field"
        assert len(CompactionHandler.requests) == before, (
            "a rejected malformed-content request must never reach the summarizer"
        )

    def test_explicit_compact_rejects_non_text_input_before_callout(self, compact_client):
        """Issue #1252: compaction must not silently discard image content."""
        before = len(CompactionHandler.requests)
        with pytest.raises(BadRequestError) as exc_info:
            compact_client.responses.compact(
                model=VLLM_MODEL,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_image",
                                "image_url": "data:image/png;base64,iVBORw0KGgo=",
                                "detail": "auto",
                            }
                        ],
                    }
                ],
            )

        error = exc_info.value
        assert error.status_code == 400, "non-text compaction source must return 400"
        assert error.type == "invalid_request_error", (
            "non-text rejection must use invalid_request_error"
        )
        assert "non-text" in str(error), "error must explain the non-text rejection"
        assert "input_image" in str(error), "error must name the offending input_image part"
        assert len(CompactionHandler.requests) == before, (
            "rejected non-text content must never reach the summarizer"
        )

    def test_explicit_compact_rejects_unrenderable_compaction_before_callout(
        self, compact_client
    ):
        """Compaction must not discard opaque prior compaction state."""
        before = len(CompactionHandler.requests)
        with pytest.raises(BadRequestError) as exc_info:
            compact_client.responses.compact(
                model=VLLM_MODEL,
                extra_body={
                    "input": [
                        {
                            "type": "compaction",
                            "encrypted_content": "provider-opaque-state",
                        }
                    ]
                },
            )

        error = exc_info.value
        assert error.status_code == 400, "unrenderable compaction state must return 400"
        assert error.type == "invalid_request_error", (
            "unrenderable compaction rejection must use invalid_request_error"
        )
        assert "compaction" in str(error), "error must name the offending compaction item"
        assert "cannot be represented" in str(error), (
            "error must explain why the compaction item cannot be replaced"
        )
        assert len(CompactionHandler.requests) == before, (
            "rejected opaque compaction state must never reach the summarizer"
        )

    def test_explicit_compact_summarizes_cited_text(self, compact_client):
        text = "TCP provides reliable delivery."
        url = "https://example.test/tcp"
        before = len(CompactionHandler.requests)
        result = compact_client.responses.compact(
            model=VLLM_MODEL,
            extra_body={
                "input": [{
                    "type": "message",
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": text,
                        "annotations": [{
                            "type": "url_citation",
                            "start_index": 0,
                            "end_index": len(text),
                            "url": url,
                            "title": "TCP reference",
                        }],
                    }],
                }],
            },
        )

        assert result.object == "response.compaction"
        assert len(CompactionHandler.requests) == before + 1
        conversation = CompactionHandler.requests[-1]["messages"][1]["content"]
        assert conversation.count(text) == 1
        assert url not in conversation

    def test_explicit_compact_preserves_reasoning_summary_without_raw_content(
        self, compact_client
    ):
        """The SDK compacts a reasoning item using only its safe summary."""
        safe_summary = "safe reasoning summary for compaction"
        raw_reasoning = "PRIVATE-RAW-REASONING-DO-NOT-SEND"
        before = len(CompactionHandler.requests)
        result = compact_client.responses.compact(
            model=VLLM_MODEL,
            extra_body={
                "input": [
                    {"role": "user", "content": "Explain TCP vs UDP."},
                    {
                        "type": "reasoning",
                        "id": "rs_sdk_compact",
                        "status": "completed",
                        "summary": [{"type": "summary_text", "text": safe_summary}],
                        "content": [{"type": "reasoning_text", "text": raw_reasoning}],
                    },
                    {"role": "assistant", "content": "TCP is reliable; UDP is not."},
                ]
            },
        )

        assert result.id, "a successful compact returns an identified compaction"
        assert result.object == "response.compaction"
        assert len(CompactionHandler.requests) == before + 1, (
            "a valid explicit compact must make exactly one summarization callout"
        )
        assert CompactionHandler.transports[-1] == ("/summary", "compact", None)
        conversation = CompactionHandler.requests[-1]["messages"][1]["content"]
        assert safe_summary in conversation, "the reasoning summary must reach the summarizer"
        assert raw_reasoning not in conversation, (
            "raw reasoning text must stay out of the summarizer request"
        )

    def test_explicit_compact_model_only_returns_noop_without_callout(self, compact_client):
        """Issue #1139: ``model`` is the only required field, so a model-only
        compact is schema-valid. It must not be rejected; with nothing to
        summarize there is no callout, and the empty conversation is persisted
        as a no-op compaction (empty ``output``, zero usage).
        """
        before = len(CompactionHandler.requests)
        result = compact_client.responses.compact(model=VLLM_MODEL)

        assert result.id, "a no-op compact still returns an identified compaction"
        assert result.object == "response.compaction"
        assert result.status == "completed", "a no-op compaction is completed"
        assert result.output == [], "a no-op compaction emits no compaction item"
        assert result.usage.input_tokens == 0, "an empty conversation has no input tokens"
        assert result.usage.output_tokens == 0, "no summary was produced"
        assert len(CompactionHandler.requests) == before, (
            "a model-only compact must not reach the summarizer"
        )

        # `input: null` is an equally schema-valid way to carry no conversation.
        result = compact_client.responses.compact(
            model=VLLM_MODEL,
            extra_body={"input": None},
        )
        assert result.object == "response.compaction"
        assert result.output == [], "a null-input compact is also a no-op"
        assert len(CompactionHandler.requests) == before, (
            "a null-input compact must not reach the summarizer"
        )

    def test_below_threshold_skips_compaction(self, compact_client):
        first = compact_client.responses.create(
            model=VLLM_MODEL,
            input="Remember the marker BELOW-THRESHOLD-2468. /no_think",
            temperature=0,
            store=True,
            # Qwen3 emits a reasoning block (its /no_think soft switch is not
            # honored through this backend), so budget enough tokens for the
            # reasoning plus the short ack; otherwise the turn truncates to
            # "incomplete" and the continuation rejects the incomplete
            # predecessor.
            max_output_tokens=2048,
        )
        request_count = len(CompactionHandler.requests)

        second = compact_client.responses.create(
            model=VLLM_MODEL,
            input="Repeat the marker I gave you. /no_think",
            temperature=0,
            previous_response_id=first.id,
            context_management=[
                {
                    "type": "compaction",
                    # Comfortably above the reasoning-inflated first-turn history
                    # so this "below threshold" case reliably skips compaction.
                    "compact_threshold": 8000,
                }
            ],
            store=False,
            max_output_tokens=2048,
        )

        assert second.status == "completed"
        assert second.output_text
        assert len(CompactionHandler.requests) == request_count

    @requires_real_inference
    def test_over_threshold_compacts_rehydrated_history(
        self,
        compact_client,
    ):
        first = compact_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "The persistent marker is COMPACT-KEEP-7412. "
                + "context-padding " * 1200
                + "Say exactly: ACK. /no_think"
            ),
            temperature=0,
            store=True,
            max_output_tokens=128,
        )
        assert first.status == "completed"
        request_count = len(CompactionHandler.requests)

        second = compact_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "Repeat the persistent marker from the compacted context "
                "exactly. /no_think"
            ),
            temperature=0,
            previous_response_id=first.id,
            context_management=[
                {
                    "type": "compaction",
                    "compact_threshold": 1000,
                }
            ],
            store=True,
            max_output_tokens=128,
        )

        assert second.status == "completed"
        assert "COMPACT-KEEP-7412" in second.output_text
        assert len(CompactionHandler.requests) == request_count + 1
        compaction_request = CompactionHandler.requests[-1]
        assert compaction_request["model"] == VLLM_MODEL
        conversation = compaction_request["messages"][1]["content"]
        assert "COMPACT-KEEP-7412" in conversation
        assert "Repeat the persistent marker" in conversation


class _Chat404BackendHandler(BaseHTTPRequestHandler):
    """Chat Completions backend stub that always returns 404.

    Replaces the pre-convergence ``test_backend_error_is_sdk_compatible``, which
    relied on live vLLM 404ing an unknown model — a path the full-flow binding
    router no longer reaches (an unknown model routes to the native Responses
    backend, not the Chat backend). Sending ``CHAT_TRANSLATION_MODEL`` at this
    stub instead proves a Chat backend error still surfaces to the SDK.
    """

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
        body = json.dumps(
            {"error": {"code": "model_not_found", "message": "fixture model unavailable", "type": "invalid_request_error"}}
        ).encode()
        self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass


@pytest.fixture()
def backend_error_client(tmp_path_factory, request):
    """Full-flow proxy whose Chat Completions backend always returns 404."""
    backend_port = _free_port()
    server = HTTPServer(("127.0.0.1", backend_port), _Chat404BackendHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    port = _free_port()
    db_dir = tmp_path_factory.mktemp("responses-backend-error")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=f"127.0.0.1:{backend_port}",
    )
    binary = _find_binary()
    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False
    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield _make_openai_client(port, default_headers=TRUSTED_OWNER_HEADERS)
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        server.shutdown()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Backend-error Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


class TestResponsesToChatCompletionsVLLM:
    """SDK coverage for Responses-to-Chat Completions translation."""

    # The external OpenResponses conformance runner is intentionally parked.
    # When it is added, its target must be this Responses-to-Chat-Completions
    # pipeline, not native Responses passthrough, so it measures the contract
    # owned by the translation filter.

    @requires_simulator
    def test_openai_sdk_receives_chat_url_citations(self, chat_streaming_client):
        response = chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="SDK-CITATION-FIXTURE",
            store=False,
        )

        annotations = response.model_dump()["output"][0]["content"][0]["annotations"]
        assert annotations == [
            {
                "type": "url_citation",
                "url": "https://example.com/source",
                "start_index": 0,
                "end_index": 6,
                "title": "Example source",
                "provider_metadata": {"source_id": "search-1"},
            }
        ]

    @requires_simulator
    def test_openai_sdk_accepts_null_chat_annotations(self, chat_streaming_client):
        response = chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="SDK-NULL-ANNOTATIONS-FIXTURE",
            store=False,
        )

        annotations = response.model_dump()["output"][0]["content"][0]["annotations"]
        assert annotations == []

    def test_openai_sdk_receives_streamed_chat_citation_batch(self, reasoning_capture_client):
        client, _ = reasoning_capture_client
        ChatCaptureHandler.stream_deltas = [
            {"content": "Two sources"},
            {"annotations": [
                {
                    "type": "url_citation",
                    "url_citation": {
                        "start_index": 0, "end_index": 11, "title": source, "url": url,
                    },
                }
                for source, url in [
                    ("First", "https://example.com/first"),
                    ("Second", "https://example.com/second"),
                ]
            ]},
        ]
        events = _collect_stream(client.responses.create(
            model=CHAT_TRANSLATION_MODEL, input="Find two sources", stream=True, store=False,
        ))
        assert events[-1].type == "response.completed"
        annotations = [
            event for event in events if event.type == "response.output_text.annotation.added"
        ]
        assert [event.annotation_index for event in annotations] == [0, 1]
        terminal = events[-1].response.model_dump()["output"][0]["content"][0]["annotations"]
        assert [event.model_dump()["annotation"] for event in annotations] == terminal
        assert [annotation["title"] for annotation in terminal] == ["First", "Second"]

    def test_openai_sdk_omits_chat_citations_on_multipart_content(self, reasoning_capture_client):
        client, _ = reasoning_capture_client
        ChatCaptureHandler.finite_choices = [{
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "First"}, {"type": "text", "text": "Second"}],
                "annotations": [{
                    "type": "url_citation",
                    "url_citation": {
                        "start_index": 0, "end_index": 4,
                        "title": "Source", "url": "https://example.com/source",
                    },
                }],
            },
        }]
        response = client.responses.create(model=CHAT_TRANSLATION_MODEL, input="Find sources", store=False)
        parts = response.model_dump()["output"][0]["content"]
        assert [(part["text"], part["annotations"]) for part in parts] == [("First", []), ("Second", [])]

    @pytest.mark.parametrize("streaming", [False, True], ids=["finite", "streaming"])
    def test_include_logprobs_enables_chat_logprobs_without_top_logprobs(
        self, reasoning_capture_client, streaming
    ):
        """The Responses include flag requests chosen-token probabilities from Chat."""
        first = {"token": "H", "logprob": -0.1, "bytes": [72], "top_logprobs": []}
        trailing = {"token": "i", "logprob": -0.2, "bytes": [105], "top_logprobs": []}
        logprobs = [first, trailing]
        ChatCaptureHandler.finite_choices = [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hi"},
                "logprobs": {"content": logprobs},
            }
        ]
        if streaming:
            chunks = [
                {
                    "id": "chatcmpl_include_logprobs",
                    "object": "chat.completion.chunk",
                    "model": VLLM_MODEL,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "logprobs": {"content": [first]},
                        }
                    ],
                },
                {
                    "id": "chatcmpl_include_logprobs",
                    "object": "chat.completion.chunk",
                    "model": VLLM_MODEL,
                    "choices": [{"index": 0, "delta": {"content": "Hi"}}],
                },
                {
                    "id": "chatcmpl_include_logprobs",
                    "object": "chat.completion.chunk",
                    "model": VLLM_MODEL,
                    "choices": [{
                        "index": 0, "delta": {}, "finish_reason": "stop",
                        "logprobs": {"content": [trailing]},
                    }],
                },
            ]
            ChatCaptureHandler.raw_stream = b"".join(
                f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks
            ) + b"data: [DONE]\n\n"

        client, captured = reasoning_capture_client
        result = client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="Say Hi.",
            include=["message.output_text.logprobs"],
            stream=streaming,
            store=False,
        )
        if streaming:
            events = _collect_stream(result)
            completed = next(event for event in events if event.type == "response.completed")
            response_message = next(item for item in completed.response.output if item.type == "message")
            text_done = next(event for event in events if event.type == "response.output_text.done")
            assert [entry.token for entry in text_done.logprobs] == ["H", "i"]
        else:
            response_message = next(item for item in result.output if item.type == "message")

        assert [entry.token for entry in response_message.content[0].logprobs] == ["H", "i"]
        assert captured[-1]["logprobs"] is True, "include must enable Chat chosen-token probabilities"
        assert "top_logprobs" not in captured[-1], "include must not invent an alternatives count"

    @pytest.mark.parametrize("reasoning_capture_client", ["none", "vllm"], indirect=True)
    def test_streamed_reasoning_logprobs_do_not_reach_output_text(self, reasoning_capture_client):
        def chunk(delta, token, finish_reason=None):
            return {
                "id": "chatcmpl_reasoning_logprobs",
                "object": "chat.completion.chunk",
                "model": VLLM_MODEL,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "logprobs": {"content": [{
                        "token": token, "bytes": list(token.encode()), "logprob": -0.1,
                        "top_logprobs": [],
                    }]},
                    "finish_reason": finish_reason,
                }],
            }

        chunks = [
            chunk({}, "<think>"),
            chunk({"reasoning_content": "Think."}, "Think."),
            chunk({}, "</think>"),
            chunk({"reasoning": "Decide.", "content": "H"}, "Decide."),
            chunk({"content": "i"}, "i", "stop"),
        ]
        ChatCaptureHandler.raw_stream = b"".join(
            f"data: {json.dumps(frame)}\n\n".encode() for frame in chunks
        ) + b"data: [DONE]\n\n"
        client, _ = reasoning_capture_client
        events = _collect_stream(client.responses.create(
            model=CHAT_TRANSLATION_MODEL, input="Say Hi.", stream=True, store=False,
            include=["message.output_text.logprobs"],
        ))
        deltas = [event for event in events if event.type == "response.output_text.delta"]
        assert "".join(event.delta for event in deltas) == "Hi"
        assert [entry.token for event in deltas for entry in event.logprobs] == ["i"]
        done = next(event for event in events if event.type == "response.output_text.done")
        assert [entry.token for entry in done.logprobs] == ["i"]
        assert events[-1].type == "response.completed"
        message = next(item for item in events[-1].response.output if item.type == "message")
        assert [entry.token for entry in message.content[0].logprobs] == ["i"]

    @pytest.mark.parametrize("reasoning_capture_client", ["none", "vllm"], indirect=True)
    def test_finite_reasoning_logprobs_do_not_reach_output_text(self, reasoning_capture_client):
        client, forwarded = reasoning_capture_client
        ChatCaptureHandler.finite_choices = [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "reasoning_content": "Think.", "content": "Hi"},
            "logprobs": {"content": [
                {"token": token, "bytes": list(token.encode()), "logprob": -0.1, "top_logprobs": []}
                for token in ["Think.", "</think>", "Hi"]
            ]},
        }]
        response = client.responses.create(
            model=CHAT_TRANSLATION_MODEL, input="Say Hi.", store=False,
            include=["message.output_text.logprobs"],
        )
        assert forwarded[-1]["logprobs"] is True
        assert response.status == "completed"
        message = next(item for item in response.output if item.type == "message")
        assert message.content[0].text == "Hi"
        assert message.content[0].logprobs == []

    def test_openai_sdk_derives_missing_total_and_preserves_usage_details(
        self, reasoning_capture_client
    ):
        """The SDK sees a derived total and unchanged usage breakdowns."""
        ChatCaptureHandler.finite_usage = {
            "prompt_tokens": 10,
            "completion_tokens": 8,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 3},
        }
        client, _ = reasoning_capture_client

        response = client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="hello",
            store=False,
        )

        assert response.status == "completed"
        assert response.usage is not None
        assert response.usage.input_tokens == 10
        assert response.usage.output_tokens == 8
        assert response.usage.total_tokens == 18
        assert response.usage.input_tokens_details.cached_tokens == 4
        assert response.usage.output_tokens_details.reasoning_tokens == 3

    @pytest.mark.parametrize(
        "selection",
        [
            {},
            {"cyber": "standard"},
            {"cyber": "daybreak_blue"},
            {"cyber": "daybreak_red"},
            None,
        ],
    )
    @pytest.mark.parametrize("stream", [False, True])
    def test_access_programs_is_rejected_before_chat_backend(
        self, reasoning_capture_client, selection, stream
    ):
        client, forwarded = reasoning_capture_client
        with pytest.raises(BadRequestError) as exc_info:
            client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input="hello",
                store=False,
                stream=stream,
                extra_body={"access_programs": selection},
            )
        assert exc_info.value.status_code == 400
        assert exc_info.value.body["type"] == "invalid_request_error"
        assert exc_info.value.body["code"] == "invalid_request_error"
        assert "access_programs" in exc_info.value.body["message"]
        assert not forwarded

    def test_shared_controls_reach_chat_backend(self, reasoning_capture_client):
        """The SDK request's provider controls survive the checked-in pipeline."""
        client, forwarded = reasoning_capture_client

        raw_response = client.responses.with_raw_response.create(
            model=CHAT_TRANSLATION_MODEL,
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "hello",
                            "prompt_cache_breakpoint": {"mode": "explicit"},
                        },
                        {"type": "input_text", "text": "world"},
                    ],
                }
            ],
            store=False,
            extra_body={
                "safety_identifier": "tenant-user",
                "user": "legacy-user",
                "prompt_cache_key": "cache-key",
                "prompt_cache_retention": "24h",
                "prompt_cache_options": {"ttl": "30m", "mode": "explicit"},
                "text": {"format": {"type": "text"}, "verbosity": "high"},
            },
        )

        assert json.loads(raw_response.text).get("access_programs", "missing") is None
        response = raw_response.parse()
        assert response.status == "completed"
        assert response.access_programs is None
        assert (
            response.safety_identifier == "tenant-user"
        ), "safety_identifier echoed back"
        assert response.prompt_cache_key == "cache-key", "prompt_cache_key echoed back"
        assert response.text.verbosity == "high", "text.verbosity echoed back"
        assert len(forwarded) == 1, forwarded
        chat = forwarded[0]
        assert chat["messages"][0]["content"] == [
            {
                "type": "text",
                "text": "hello",
                "prompt_cache_breakpoint": {"mode": "explicit"},
            },
            {"type": "text", "text": "world"},
        ], "explicit cache breakpoint must survive content conversion"
        assert (
            chat["safety_identifier"] == "tenant-user"
        ), "safety_identifier must reach the Chat backend"
        assert chat["user"] == "legacy-user", "user must reach the Chat backend"
        assert (
            chat["prompt_cache_key"] == "cache-key"
        ), "prompt_cache_key must reach the Chat backend"
        assert (
            chat["prompt_cache_retention"] == "24h"
        ), "prompt_cache_retention must reach the Chat backend"
        assert chat["prompt_cache_options"] == {
            "ttl": "30m",
            "mode": "explicit",
        }, "prompt_cache_options must reach the Chat backend"
        assert chat["verbosity"] == "high", "text.verbosity must map to Chat verbosity"

    @pytest.mark.parametrize("stream", [False, True], ids=["finite", "streaming"])
    @pytest.mark.parametrize(
        "options, expected_text",
        [
            pytest.param({}, {"format": {"type": "text"}}, id="omitted"),
            pytest.param({"text": None}, {"format": {"type": "text"}}, id="null-text"),
            pytest.param({"text": {}}, {"format": {"type": "text"}}, id="empty-text"),
            *[
                pytest.param(
                    {"text": {"verbosity": verbosity}},
                    {"format": {"type": "text"}, "verbosity": verbosity},
                    id=f"verbosity-{verbosity}",
                )
                for verbosity in ("low", "medium", "high")
            ],
            pytest.param(
                {"text": {"format": None, "verbosity": "low"}},
                {"format": {"type": "text"}, "verbosity": "low"},
                id="null-format",
            ),
            *[
                pytest.param(
                    {"text": {"format": text_format, "verbosity": "low"}},
                    {"format": text_format, "verbosity": "low"},
                    id=text_format["type"],
                )
                for text_format in (
                    {"type": "text"},
                    {"type": "json_object"},
                    {
                        "type": "json_schema",
                        "name": "answer",
                        "description": "An answer",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {"answer": {"type": "string"}},
                            "required": ["answer"],
                            "additionalProperties": False,
                        },
                    },
                )
            ],
        ],
    )
    def test_text_format_defaults_through_sdk(
        self, reasoning_capture_client, options, expected_text, stream
    ):
        client, forwarded = reasoning_capture_client
        answer = '{"answer":"fixture-answer"}'
        ChatCaptureHandler.finite_choices = [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": answer},
        }]
        ChatCaptureHandler.stream_deltas = [{"role": "assistant", "content": answer}]
        if stream:
            with client.responses.stream(
                model=CHAT_TRANSLATION_MODEL, input="hello", store=True, extra_body=options
            ) as response_stream:
                events = list(response_stream)
                response = response_stream.get_final_response()
            snapshots = [event.response for event in events if hasattr(event, "response")]
            assert snapshots, "the SDK must receive response lifecycle snapshots"
            for snapshot in snapshots:
                assert snapshot.text.model_dump(by_alias=True, exclude_none=True) == expected_text
        else:
            response = client.responses.create(
                model=CHAT_TRANSLATION_MODEL, input="hello", store=True, extra_body=options
            )
        assert response.status == "completed"
        assert response.output_text == answer
        assert response.text.model_dump(by_alias=True, exclude_none=True) == expected_text
        assert len(forwarded) == 1, forwarded
        assert forwarded[0].get("verbosity") == expected_text.get("verbosity")
        expected_format = expected_text["format"]
        if expected_format["type"] == "text":
            assert "response_format" not in forwarded[0]
        elif expected_format["type"] == "json_object":
            assert forwarded[0]["response_format"] == expected_format
        else:
            assert forwarded[0]["response_format"] == {
                "type": "json_schema",
                "json_schema": {
                    key: value for key, value in expected_format.items() if key != "type"
                },
            }
        stored = _retrieve_with_retry(client, response.id)
        assert stored.text.model_dump(by_alias=True, exclude_none=True) == expected_text
        assert stored.output_text == answer
        assert len(forwarded) == 1, "retrieval must not trigger inference"

    def test_multiple_choice_finite_response_fails_closed(self, reasoning_capture_client):
        """Issue #1141: a finite multi-choice Chat completion must fail closed.

        A Responses resource has no faithful representation for independent
        Chat alternatives, so a completion carrying two valid choices must be
        withheld rather than translated into a ``completed`` response that
        silently drops every choice after the first.
        """
        client, forwarded = reasoning_capture_client
        ChatCaptureHandler.finite_choices = [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "first alternative"},
            },
            {
                "index": 1,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "second alternative"},
            },
        ]

        # An `APIError` means the proxy withheld the translated body. A
        # successful create would mean only the first choice survived.
        with pytest.raises(openai.APIError):
            client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input="Pick an alternative.",
                store=False,
            )

        assert len(forwarded) == 1, forwarded
        # The status code is asserted over raw HTTP because the failure fires
        # after response headers; Pingora may reset the connection rather
        # than emit a status once bytes are committed.
        base_url = str(client.base_url).rstrip("/")
        try:
            raw = httpx.post(
                f"{base_url}/responses",
                json={
                    "model": CHAT_TRANSLATION_MODEL,
                    "input": "Pick an alternative.",
                    "store": False,
                },
                headers=TRUSTED_OWNER_HEADERS,
                timeout=10.0,
            )
        except httpx.HTTPError:
            pass  # A reset connection is the committed-bytes form of fail-closed.
        else:
            assert raw.status_code >= 500, (
                "a multi-choice completion must not be released as a success: "
                f"got {raw.status_code} with body {raw.text!r}"
            )

    def test_moderation_is_rejected_before_chat_backend(self, reasoning_capture_client):
        client, forwarded = reasoning_capture_client

        with pytest.raises(BadRequestError) as exc_info:
            client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input="hello",
                store=False,
                extra_body={"moderation": {"model": "omni-moderation-latest"}},
            )

        assert (
            exc_info.value.status_code == 400
        ), "moderation must be rejected with 400"
        assert "`moderation` has no Chat Completions representation" in str(
            exc_info.value
        ), "rejection must explain moderation is unrepresentable"
        assert (
            not forwarded
        ), "rejected moderation request must not reach the Chat backend"

    def test_streaming_moderation_is_rejected(self, chat_streaming_client):
        with pytest.raises(BadRequestError) as exc_info:
            chat_streaming_client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input="hello",
                stream=True,
                store=False,
                extra_body={"moderation": {"model": "omni-moderation-latest"}},
            )

        assert (
            exc_info.value.status_code == 400
        ), "streaming moderation must be rejected with 400"
        assert "`moderation` has no Chat Completions representation" in str(
            exc_info.value
        ), "rejection must explain moderation is unrepresentable"

    def test_function_call_output_text_reaches_chat_backend(
        self, reasoning_capture_client
    ):
        """The SDK path lowers text parts to tool text in a real Chat request."""
        client, forwarded = reasoning_capture_client
        for output, expected in [
            ("plain result", "plain result"),
            ([], ""),
            ([{"type": "input_text", "text": "result", "prompt_cache_breakpoint": None}], "result"),
            (
                [
                    {"type": "input_text", "text": "first "},
                    {"type": "input_text", "text": "result"},
                ],
                "first result",
            ),
        ]:
            response = client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input=[
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "lookup",
                        "arguments": "{}",
                    },
                    {
                        "type": "function_call_output",
                        "call_id": "call_1",
                        "output": output,
                    },
                ],
                store=False,
            )
            assert response.status == "completed"
            assert forwarded[-1]["messages"][1] == {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": expected,
            }

        assert len(forwarded) == 4

    @pytest.mark.parametrize("large_output", [False, True], ids=["small", "1mib"])
    @pytest.mark.parametrize("stream", [False, True], ids=["finite", "streaming"])
    @pytest.mark.parametrize("call_id", ["call_1", None, "missing"])
    @pytest.mark.parametrize("marked_parts", [(0,), (1,), (0, 1)])
    def test_function_call_output_cache_breakpoints_survive_stored_continuation(
        self, cache_breakpoint_capture_client, stream, call_id, marked_parts, large_output
    ):
        """Issue #2180: preserve the exact boundary through translation and rehydrate."""
        client, forwarded = cache_breakpoint_capture_client
        parts = [
            {"type": "input_text", "text": "x" * (512 * 1024) if large_output else "first "},
            {"type": "input_text", "text": "y" * (512 * 1024) if large_output else "result"},
        ]
        for index in marked_parts:
            parts[index]["prompt_cache_breakpoint"] = {
                "mode": "explicit", "ttl": "30m" if index == 0 else "12h",
            }
        output = {"type": "function_call_output", "output": parts}
        history = []
        if call_id != "missing":
            output["call_id"] = call_id
        if call_id == "call_1":
            history.append({
                "type": "function_call", "call_id": call_id,
                "name": "lookup", "arguments": "{}",
            })
        history.append(output)
        options = {"mode": "explicit", "ttl": "30m"}
        fields = dict(
            model=CHAT_TRANSLATION_MODEL, input=history, store=True,
            extra_body={"prompt_cache_options": options},
        )
        if stream:
            with client.responses.stream(**fields) as events:
                list(events)
                response = events.get_final_response()
        else:
            response = client.responses.create(**fields)
        assert response.status == "completed"
        continued = client.responses.create(
            model=CHAT_TRANSLATION_MODEL, previous_response_id=response.id,
            input="Continue.", store=False,
            extra_body={"prompt_cache_options": options},
        )
        assert continued.status == "completed"
        assert len(forwarded) == 2, "both inference rounds must reach the Chat backend"
        expected = {
            "role": "tool" if call_id == "call_1" else "user",
            "content": [dict(part, type="text") for part in parts],
        }
        if call_id == "call_1":
            expected["tool_call_id"] = call_id
        for chat in forwarded:
            assert chat["prompt_cache_options"] == options
            assert expected in chat["messages"], (
                "marked function results must retain each part and TTL, including stored history"
            )

    def test_function_call_output_unsupported_shapes_stop_before_backend(
        self, reasoning_capture_client
    ):
        """Valid multimodal and invalid scalar outputs cannot become tool text."""
        client, forwarded = reasoning_capture_client
        for output, reason in [
            (
                [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}],
                "input_image",
            ),
            # Inline file_data skips openai_file_resolve (which would 401 on
            # full-flow without the ogx_files credential) and still reaches the
            # translator's input_file rejection, so the scalar cases below run.
            (
                [{"type": "input_file", "file_data": "data:application/pdf;base64,JVBERi0="}],
                "input_file",
            ),
            (42, "must be a string or array of input_text parts"),
            ({"result": 42}, "must be a string or array of input_text parts"),
            (True, "must be a string or array of input_text parts"),
            (None, "must be a string or array of input_text parts"),
            (
                [{"type": "input_text", "text": 42,
                  "prompt_cache_breakpoint": {"mode": "explicit"}}],
                "input_text requires a string `text` field",
            ),
            (
                [{"type": "input_text", "text": "marked prefix",
                  "prompt_cache_breakpoint": {"mode": "explicit"}},
                 {"type": "input_image", "image_url": "data:image/png;base64,AA=="}],
                "input_image",
            ),
        ]:
            with pytest.raises(BadRequestError) as exc_info:
                client.responses.create(
                    model=CHAT_TRANSLATION_MODEL,
                    input=[
                        {
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "lookup",
                            "arguments": "{}",
                        },
                        {
                            "type": "function_call_output",
                            "call_id": "call_1",
                            "output": output,
                        },
                    ],
                    store=False,
                )
            assert exc_info.value.status_code == 400, "unsupported output must return 400"
            assert reason in str(exc_info.value), "error message must name the unsupported field"
            if isinstance(output, list):
                message = exc_info.value.response.json()["error"]["message"]
                assert "Send `output` as a string or an array of `input_text` parts." in message
            assert not forwarded, "unsupported output must not reach the Chat backend"

    def test_malformed_tools_stop_before_chat_backend(self, reasoning_capture_client):
        client, forwarded = reasoning_capture_client
        for tools in ([42], "not-an-array"):
            with pytest.raises(BadRequestError) as exc_info:
                client.responses.create(
                    model=CHAT_TRANSLATION_MODEL,
                    input="hello",
                    tools=tools,
                    store=False,
                )
            assert exc_info.value.status_code == 400
            assert not forwarded, "malformed tools must not reach the Chat backend"

    def test_finite_response_round_trip(self, chat_streaming_client):
        response = chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="Say exactly: CHAT-FINITE-OK /no_think",
            temperature=0,
            store=True,
            max_output_tokens=128,
        )

        assert response.status == "completed"
        assert "CHAT-FINITE-OK" in response.output_text
        assert response.object == "response"
        assert response.error is None
        assert response.incomplete_details is None
        _assert_usage(response.usage)

        retrieved = chat_streaming_client.responses.retrieve(response.id)
        assert retrieved.id == response.id
        assert retrieved.output_text == response.output_text

    def test_input_items_pagination_and_delete(self, chat_streaming_client):
        response = chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input=[
                {
                    "type": "message",
                    "role": "user",
                    "content": "The marker is CHAT-INPUT-3579.",
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": "Repeat the marker exactly. /no_think",
                },
            ],
            store=True,
            max_output_tokens=128,
        )

        first = chat_streaming_client.responses.input_items.list(
            response.id,
            limit=1,
            order="asc",
        )
        assert len(first.data) == 1
        assert first.has_more is True
        second = chat_streaming_client.responses.input_items.list(
            response.id,
            after=first.last_id,
            limit=1,
            order="asc",
        )
        assert len(second.data) == 1
        assert second.has_more is False

        assert chat_streaming_client.responses.delete(response.id) is None
        with pytest.raises(NotFoundError):
            chat_streaming_client.responses.retrieve(response.id)

    def test_generation_parameters_round_trip(self, chat_streaming_client):
        response = chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="Say exactly: CHAT-PARAMS-OK /no_think",
            temperature=0,
            top_p=1,
            parallel_tool_calls=False,
            prompt_cache_key="praxis-chat-parameter-test",
            truncation="disabled",
            store=False,
            max_output_tokens=128,
        )

        assert response.status == "completed"
        assert "CHAT-PARAMS-OK" in response.output_text
        assert response.temperature == 0
        assert response.top_p == 1
        assert response.parallel_tool_calls is False
        assert response.prompt_cache_key == "praxis-chat-parameter-test"
        assert response.truncation == "disabled"

    @pytest.mark.critical_vllm
    @requires_vllm_compat
    def test_structured_output_round_trip(self, chat_streaming_client):
        response = chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="Return the marker CHAT-JSON-1357. /no_think",
            temperature=0,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "marker_result",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "marker": {"type": "string"},
                        },
                        "required": ["marker"],
                        "additionalProperties": False,
                    },
                },
            },
            store=False,
            max_output_tokens=128,
        )

        assert response.status == "completed"
        assert json.loads(response.output_text) == {
            "marker": "CHAT-JSON-1357",
        }

    @pytest.mark.critical_vllm
    @requires_vllm_compat
    def test_structured_output_preserved_with_tools_round_trip(
        self,
        chat_streaming_client,
    ):
        # Regression for issue #1248: the Responses-to-Chat translator used to
        # drop `response_format` whenever tools were translated, silently
        # weakening the structured-output contract. Chat Completions supports
        # both together, so a request pairing `text.format` with a declared tool
        # must still return schema-valid JSON. The tool flows through the
        # translator's tool builder (the exact path that previously deleted the
        # constraint); `tool_choice="none"` keeps the answer direct and
        # deterministic while still exercising that path.
        tool = {
            "type": "function",
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
            "strict": True,
        }
        response = chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="Return the marker CHAT-JSON-TOOLS-2468. /no_think",
            temperature=0,
            tools=[tool],
            tool_choice="none",
            text={
                "format": {
                    "type": "json_schema",
                    "name": "marker_result",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "marker": {"type": "string"},
                        },
                        "required": ["marker"],
                        "additionalProperties": False,
                    },
                },
            },
            store=False,
            max_output_tokens=128,
        )

        assert response.status == "completed"
        assert json.loads(response.output_text) == {
            "marker": "CHAT-JSON-TOOLS-2468",
        }

    def test_function_call_and_output_round_trip(
        self,
        chat_streaming_client,
    ):
        tool = {
            "type": "function",
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
            "strict": True,
        }
        first = chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="Call get_weather for Paris. /no_think",
            temperature=0,
            tools=[tool],
            tool_choice={"type": "function", "name": "get_weather"},
            store=True,
            max_output_tokens=256,
        )
        calls = [item for item in first.output if item.type == "function_call"]
        assert len(calls) == 1, first.output
        assert calls[0].name == "get_weather"
        assert json.loads(calls[0].arguments)["city"]

        second = chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            previous_response_id=first.id,
            input=[
                {
                    "type": "function_call_output",
                    "call_id": calls[0].call_id,
                    "output": "The weather is 68F and clear.",
                }
            ],
            temperature=0,
            tools=[tool],
            tool_choice="none",
            store=True,
            max_output_tokens=512,
        )
        # Experiment, not a proven fix: the 128-token second-turn budget flaked
        # once in CI (SQLite job) while PostgreSQL passed the same commit. The
        # root cause is not yet established -- this turn is free-text
        # (tool_choice="none", no schema) so it is NOT grammar-bounded, and a
        # rehydration/storage-path difference between the backends is not ruled
        # out. Widen only this budget as a controlled experiment and attach
        # diagnostics so the next failure is analyzable: was it a
        # max_output_tokens overrun (incomplete_details.reason / usage), did the
        # model emit a reasoning item (output_types), or was the output empty?
        detail = (
            f"status={second.status!r} "
            f"incomplete_details={getattr(second, 'incomplete_details', None)!r} "
            f"usage={getattr(second, 'usage', None)!r} "
            f"output_types={[item.type for item in second.output]} "
            f"output_text_len={len(second.output_text)}"
        )
        assert second.status == "completed", detail
        assert (
            "68" in second.output_text or "clear" in second.output_text.lower()
        ), detail

    def test_streaming_response_round_trip(self, chat_streaming_client):
        stream = chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="Say exactly: CHAT-STREAM-OK /no_think",
            temperature=0,
            store=True,
            stream=True,
            max_output_tokens=128,
        )

        events = _collect_stream(stream)
        event_types = [event.type for event in events]
        terminal = _assert_stream_contract(
            events,
            expected_text="CHAT-STREAM-OK",
        )
        assert "response.in_progress" in event_types, event_types
        assert terminal.status == "completed"
        response_id = terminal.id

        retrieved = chat_streaming_client.responses.retrieve(response_id)
        assert retrieved.id == response_id, (
            f"retrieved response ID {retrieved.id!r} should match "
            f"streamed ID {response_id!r}"
        )
        assert retrieved.status == "completed", (
            f"retrieved response should be completed; got {retrieved.status!r}"
        )
        assert "CHAT-STREAM-OK" in retrieved.output_text, (
            "retrieved response should contain the streamed marker; "
            f"got {retrieved.output_text!r}"
        )

    @pytest.mark.critical_vllm
    @requires_vllm_compat
    def test_responses_client_can_close_stream_and_continue(self, chat_streaming_client):
        with chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="List the numbers 1 through 20, one per line. /no_think",
            max_output_tokens=64,
            store=False,
            stream=True,
        ) as stream:
            first_delta = next(
                event for event in stream if event.type == "response.output_text.delta"
            )
            assert first_delta.delta

        follow_up = chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="Reply with OK. /no_think",
            max_output_tokens=32,
            store=False,
        )
        assert follow_up.status == "completed"
        assert follow_up.output_text

    @pytest.mark.critical_vllm
    @requires_vllm_compat
    def test_streaming_incomplete_round_trip(self, chat_streaming_client):
        stream = chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="Write a long explanation of network proxies. /no_think",
            store=False,
            stream=True,
            max_output_tokens=1,
        )

        events = _collect_stream(stream)
        terminal = _assert_stream_contract(events, require_usage=False)
        assert events[-1].type == "response.incomplete"
        assert terminal.status == "incomplete"
        assert terminal.incomplete_details.reason == "max_output_tokens"

    @pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
    def test_backend_error_is_sdk_compatible(self, backend_error_client, stream):
        """A finite Chat error remains one parseable Responses error in either mode."""
        with pytest.raises(NotFoundError) as exc_info:
            backend_error_client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input="This request must fail.",
                store=False,
                stream=stream,
            )
        error = exc_info.value
        assert error.status_code == 404
        assert error.code == "invalid_prompt"
        assert error.response.json()["error"]["message"] == "fixture model unavailable"

    @requires_vllm_compat
    def test_web_search_streams_terminal_round_as_one_logical_response(
        self, web_search_chat_streaming_client, web_search_chat_streaming_proxy,
    ):
        """Streaming web search resumes through the agentic loop (#986).

        A streaming Responses request is translated to Chat Completions,
        the returned private ``web_search`` tool call is restored to a
        canonical ``web_search_call``, ``openai_web_search_dispatch`` dispatches the
        query, and inference resumes — all exposed to the client as ONE
        logical Responses SSE lifecycle. The terminal event carries the
        completed web-search item and the final assistant message.
        """
        BraveSearchHandler.reset()

        stream = web_search_chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input=(
                "You MUST call the web_search tool to look up the latest "
                "Praxis Proxy release, then answer. Do not answer directly. "
                "/no_think"
            ),
            tools=[{"type": "web_search"}],
            tool_choice={"type": "web_search"},
            max_tool_calls=1,
            store=False,
            stream=True,
            max_output_tokens=512,
            # full-flow binds the Brave provider secret from this per-user header
            # via callout_credentials; the mock search server ignores its value.
            extra_headers={"x-user-brave-key": "controlled-test-only"},
        )

        event_types = []
        text_parts = []
        final_response = None

        for event in stream:
            event_types.append(event.type)
            if event.type == "response.output_text.delta":
                text_parts.append(event.delta)
            if event.type == "response.completed":
                final_response = event.response

        # AC: one coherent lifecycle framing — created first, completed last,
        # with no intermediate terminal exposed for the internal search round.
        assert event_types[0] == "response.created", event_types
        assert event_types[-1] == "response.completed", event_types
        assert event_types.count("response.created") == 1, event_types
        assert event_types.count("response.completed") == 1, event_types
        assert final_response is not None, (
            "stream must terminate with a response.completed event; "
            f"got: {event_types}"
        )
        assert final_response.status in ("completed", "incomplete"), (
            f"expected completed or incomplete (token limit); got: {final_response.status}"
        )

        # AC: the configured web-search provider is dispatched exactly once.
        assert BraveSearchHandler.request_count == 1, (
            "web search must be dispatched exactly once through the agentic "
            f"loop; got {BraveSearchHandler.request_count} dispatches"
        )

        # AC: the terminal output carries the completed web-search item plus a
        # resumed assistant message — the search round and the final round both
        # surface in the single logical stream.
        output_types = [item.type for item in final_response.output]
        assert "web_search_call" in output_types, (
            "streamed terminal output should contain the completed "
            f"web_search_call; got: {output_types}"
        )
        search_calls = [
            item for item in final_response.output if item.type == "web_search_call"
        ]
        assert all(item.status == "completed" for item in search_calls), (
            f"web_search_call items should be completed; got: {search_calls}"
        )
        assert "message" in output_types, (
            "streamed terminal output should contain the final assistant "
            f"message; got: {output_types}"
        )

    def test_web_search_unsupported_user_location_is_rejected(
        self, web_search_chat_streaming_client,
    ):
        """Unsupported ``user_location`` fields fail closed, never silently dropped (#1548).

        The Brave-backed provider accepts only an ISO ``country``; a ``city`` it
        cannot honor must be rejected with a 400 at round 0, before any inference
        round or provider callout. The canonical web-search state preserves the
        full ``user_location``, so dropping unsupported fields would change
        location-sensitive search semantics without telling the caller. No
        ``@requires_vllm_compat`` marker: the preflight short-circuits before the
        model, so this contract holds in both live and simulator modes.
        """
        BraveSearchHandler.reset()

        with pytest.raises(BadRequestError) as exc_info:
            web_search_chat_streaming_client.responses.create(
                model=VLLM_MODEL,
                input="Find a good cafe near me.",
                tools=[
                    {
                        "type": "web_search",
                        "user_location": {"type": "approximate", "city": "Paris"},
                    }
                ],
                store=False,
            )

        error = exc_info.value
        assert error.status_code == 400, "unsupported user_location must fail closed with 400"
        assert error.type == "invalid_request_error"
        assert error.body["code"] == "unsupported_parameter"
        assert "city" in error.body["message"], (
            f"rejection must name the unsupported field; got: {error.body['message']}"
        )
        # The request is rejected before the provider is ever contacted.
        assert BraveSearchHandler.request_count == 0, (
            "preflight must reject before any provider callout; "
            f"got {BraveSearchHandler.request_count} dispatches"
        )

    def test_web_search_reachable_via_allowed_tools_is_rejected(
        self, web_search_chat_streaming_client,
    ):
        """A web-search tool excluded by ``allowed_tools`` but reachable via another
        continuation tool is still preflighted (#1548).

        ``allowed_tools`` names only ``file_search``, so web search is not callable
        on round 0. But a file-search continuation resets ``tool_choice`` to
        ``"auto"`` while retaining the declared web-search tool, making it reachable
        on a later round — after the round-0 preflight would normally be skipped.
        The preflight must therefore reject the unsupported ``city`` up front rather
        than let it be silently dropped once web search runs. No
        ``@requires_vllm_compat`` marker: the rejection is at round 0.
        """
        BraveSearchHandler.reset()

        with pytest.raises(BadRequestError) as exc_info:
            web_search_chat_streaming_client.responses.create(
                model=VLLM_MODEL,
                input="Find a good cafe near me.",
                tools=[
                    {
                        "type": "web_search",
                        "user_location": {"type": "approximate", "city": "Paris"},
                    }
                ],
                tool_choice={
                    "type": "allowed_tools",
                    "mode": "auto",
                    "tools": [{"type": "file_search"}],
                },
                store=False,
            )

        error = exc_info.value
        assert error.status_code == 400, "a reachable unsupported location must fail closed with 400"
        assert error.type == "invalid_request_error"
        assert error.body["code"] == "unsupported_parameter"
        assert "city" in error.body["message"], (
            f"rejection must name the unsupported field; got: {error.body['message']}"
        )
        assert BraveSearchHandler.request_count == 0, (
            "preflight must reject before any provider callout; "
            f"got {BraveSearchHandler.request_count} dispatches"
        )

    def test_web_search_unrepresentable_country_is_rejected(
        self, web_search_chat_streaming_client,
    ):
        """A supported ``country`` the provider cannot encode fails closed (#1548).

        Brave carries the country in the ``X-Loc-Country`` request header. A value
        with a control character passes the field-support check but cannot be
        encoded as a header, so it would be silently dropped at dispatch. The
        preflight rejects it with a 400 ``invalid_value`` instead, before any
        provider callout. No ``@requires_vllm_compat`` marker: the rejection is at
        round 0.
        """
        BraveSearchHandler.reset()

        with pytest.raises(BadRequestError) as exc_info:
            web_search_chat_streaming_client.responses.create(
                model=VLLM_MODEL,
                input="Find a good cafe near me.",
                tools=[
                    {
                        "type": "web_search",
                        "user_location": {"type": "approximate", "country": "FR\n"},
                    }
                ],
                store=False,
            )

        error = exc_info.value
        assert error.status_code == 400, "an unrepresentable country must fail closed with 400"
        assert error.type == "invalid_request_error"
        assert error.body["code"] == "invalid_value"
        assert "country" in error.body["message"], (
            f"rejection must name the offending field; got: {error.body['message']}"
        )
        assert BraveSearchHandler.request_count == 0, (
            "preflight must reject before any provider callout; "
            f"got {BraveSearchHandler.request_count} dispatches"
        )

    def test_web_search_reachable_via_server_tool_search_is_rejected(
        self, web_search_chat_streaming_client,
    ):
        """A web-search tool reachable via a server-executed ``tool_search``
        continuation is still preflighted (#1548).

        ``tools`` declares a server-executed ``tool_search`` (hosted MCP connector
        discovery); ``allowed_tools`` names it with a bare ``{"type":"tool_search"}``
        selector that carries no ``execution``. The declaration is authoritative: that
        hosted discovery continuation resets ``tool_choice`` to ``"auto"`` while
        retaining the declared web-search tool, making it reachable on a later round —
        after the round-0 preflight would normally be skipped. The preflight must
        therefore reject the unsupported ``city`` up front. A client-executed
        ``tool_search`` (the default) returns to the API client instead and never
        makes web search reachable; that negative case is covered by the Rust unit
        tests, which assert ``Continue`` without a model round. No
        ``@requires_vllm_compat`` marker: the rejection is at round 0.
        """
        BraveSearchHandler.reset()

        with pytest.raises(BadRequestError) as exc_info:
            web_search_chat_streaming_client.responses.create(
                model=VLLM_MODEL,
                input="Find a good cafe near me.",
                tools=[
                    {
                        "type": "web_search",
                        "user_location": {"type": "approximate", "city": "Paris"},
                    },
                    {"type": "tool_search", "execution": "server"},
                ],
                tool_choice={
                    "type": "allowed_tools",
                    "mode": "auto",
                    "tools": [{"type": "tool_search"}],
                },
                store=False,
            )

        error = exc_info.value
        assert error.status_code == 400, "a reachable unsupported location must fail closed with 400"
        assert error.type == "invalid_request_error"
        assert error.body["code"] == "unsupported_parameter"
        assert "city" in error.body["message"], (
            f"rejection must name the unsupported field; got: {error.body['message']}"
        )
        assert BraveSearchHandler.request_count == 0, (
            "preflight must reject before any provider callout; "
            f"got {BraveSearchHandler.request_count} dispatches"
        )


# ---------------------------------------------------------------------------
# Agentic Loop Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def weather_server():
    """Start the real weather MCP server for the test session."""
    server = McpSdkServer("weather")
    yield server
    server.stop()


@pytest.fixture(scope="session")
def clock_server():
    """Start the real clock MCP server for the test session."""
    server = McpSdkServer("clock")
    yield server
    server.stop()


@pytest.fixture(scope="session")
def search_server():
    """Start an in-process mock Brave search server for the test session."""
    port = _free_port()
    server = HTTPServer(("127.0.0.1", port), BraveSearchHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield port
    server.shutdown()


@pytest.fixture(scope="session")
def nemo_guardrails_server():
    """Start a deterministic passing NeMo mock for guarded SDK tool tests."""
    NemoGuardrailsHandler.reset()
    port = _free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), NemoGuardrailsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield port
    server.shutdown()


@pytest.fixture(scope="session")
def agentic_proxy(
    tmp_path_factory,
    request,
    weather_server,
    clock_server,
    search_server,
    nemo_guardrails_server,
    compaction_server,
):
    """Start a Praxis proxy with the native Responses agentic loop."""
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("agentic-responses")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=_vllm_endpoint(),
        mcp_endpoint=weather_server.url,
        clock_mcp_endpoint=clock_server.url,
        nemo_port=nemo_guardrails_server,
        # Route the openai_responses_compact summarization callout at the
        # deterministic mock so the budgeted explicit-compact test is stable.
        compact_inference_port=compaction_server,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False

    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Agentic Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def agentic_client(agentic_proxy):
    """Return an OpenAI client pointed at the agentic Praxis proxy."""
    proxy_port = agentic_proxy
    return _make_openai_client(
        proxy_port,
        default_headers={**TRUSTED_OWNER_HEADERS, **TRUSTED_MCP_HEADERS},
    )


# Operator metadata-admission policy injected under the resolver (#1724):
# protected mode with per-connector tool policies.
_PROTECTED_ADMISSION_BLOCK = (
    "        tool_admission:\n"
    "          mode: protected\n"
)


@pytest.fixture(scope="session")
def admission_proxy(
    tmp_path_factory, request, nemo_guardrails_server
):
    """Start a Praxis proxy with protected MCP metadata admission (#1724)."""
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("admission-responses")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=_vllm_endpoint(),
        nemo_port=nemo_guardrails_server,
        tool_admission=_PROTECTED_ADMISSION_BLOCK,
        require_connector=False,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False

    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Admission Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def admission_client(admission_proxy):
    """Return an OpenAI client pointed at the protected-admission proxy."""
    proxy_port = admission_proxy
    return _make_openai_client(proxy_port, default_headers=TRUSTED_OWNER_HEADERS)


@pytest.fixture(scope="session")
def mcp_approval_floor_proxy(
    tmp_path_factory, request, weather_server, clock_server, search_server, nemo_guardrails_server
):
    """Agentic proxy with the operator approval floor (minimum_approval: always).

    Same pipeline as ``agentic_proxy`` with ``openai_mcp_connector.minimum_approval``
    set to ``always`` so every MCP call requires approval regardless of the
    client's per-tool ``require_approval`` (issue #1723).
    """
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("mcp-approval-floor")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=_vllm_endpoint(),
        mcp_endpoint=weather_server.url,
        clock_mcp_endpoint=clock_server.url,
        nemo_port=nemo_guardrails_server,
        mcp_minimum_approval="always",
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False

    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== MCP approval-floor Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def mcp_approval_floor_client(mcp_approval_floor_proxy):
    """Return an OpenAI client pointed at the approval-floor Praxis proxy."""
    proxy_port = mcp_approval_floor_proxy
    return _make_openai_client(
        proxy_port,
        default_headers={**TRUSTED_OWNER_HEADERS, **TRUSTED_MCP_HEADERS},
    )


@pytest.fixture(scope="session")
def translated_agentic_proxy(
    tmp_path_factory,
    request,
    weather_server,
    clock_server,
    search_server,
    backend_endpoint,
    nemo_guardrails_server,
):
    """Start the agentic loop through Responses-to-Chat translation."""
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("translated-agentic-responses")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=backend_endpoint,
        search_port=search_server,
        mcp_endpoint=weather_server.url,
        clock_mcp_endpoint=clock_server.url,
        chat_translation_model=VLLM_MODEL,
        nemo_port=nemo_guardrails_server,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False
    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Translated agentic Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def translated_agentic_client(translated_agentic_proxy):
    """Return an SDK client using translated agentic inference."""
    return _make_openai_client(
        translated_agentic_proxy,
        default_headers={
            **TRUSTED_OWNER_HEADERS,
            **TRUSTED_MCP_HEADERS,
            # full-flow binds the Brave provider secret from this per-user header
            # via callout_credentials; the mock search server ignores its value.
            "x-user-brave-key": "controlled-test-only",
        },
    )


@pytest.fixture()
def oversized_call_id_client(tmp_path_factory, request, weather_server, clock_server, search_server):
    """Run the agentic loop against a backend scripting an oversized MCP id."""
    OversizedCallIdBackendHandler.request_count = 0
    backend_port = _free_port()
    backend = HTTPServer(("127.0.0.1", backend_port), OversizedCallIdBackendHandler)
    thread = threading.Thread(target=backend.serve_forever, daemon=True)
    thread.start()

    port = _free_port()
    db_dir = tmp_path_factory.mktemp("oversized-mcp-call-id")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=f"127.0.0.1:{backend_port}",
        mcp_endpoint=weather_server.url,
        clock_mcp_endpoint=clock_server.url,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False
    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield _make_openai_client(
            port,
            default_headers={**TRUSTED_OWNER_HEADERS, **TRUSTED_MCP_HEADERS},
        )
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        backend.shutdown()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Oversized call id Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def live_tavily_client(
    tmp_path_factory, request, backend_endpoint, nemo_guardrails_server
):
    """Run one credentialed Tavily search through the translated vLLM loop."""
    if VLLM_TEST_BACKEND != "live":
        pytest.skip("credentialed Tavily search requires the live backend")

    if not os.environ.get("TAVILY_API_KEY"):
        message = "TAVILY_API_KEY is required for credentialed live web search"
        if REQUIRE_LIVE_WEB_SEARCH:
            pytest.fail(message)
        pytest.skip(message)

    port = _free_port()
    db_dir = tmp_path_factory.mktemp("live-tavily-responses")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=backend_endpoint,
        chat_translation_model=VLLM_MODEL,
        web_search_provider="tavily",
        nemo_port=nemo_guardrails_server,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False
    client = _make_openai_client(port, default_headers=TRUSTED_OWNER_HEADERS)
    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield client
    finally:
        client.close()
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as handle:
                print(
                    f"\n=== Live Tavily Praxis logs ===\n{handle.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


# ---------------------------------------------------------------------------
# Agentic Loop Tests
# ---------------------------------------------------------------------------


def _assert_multi_round_usage_and_trace(response, *, transport):
    """Assert a terminal agentic response carries a multi-round accumulated
    output trace and an internally consistent, summed usage object.

    Shared by the buffered and streaming #983 tests so both transports assert
    exactly the same shape (criterion e: buffered and streaming expose
    equivalent accumulated terminal output and usage). ``response`` is the
    buffered ``Response`` or the streamed ``response.completed`` event's
    ``response`` -- both expose ``.status``, ``.output``, and ``.usage``.

    Deliberately does NOT assert exact per-round token counts: against a real
    model those are not predictable. The deterministic exact-sum contract is
    covered by the Rust integration test ``two_tool_rounds_accumulate_*``
    (tests/integration/tests/suite/examples/openai_agentic_loop.rs) with a
    StatefulCapturingBackend. Here we assert the accumulation *machinery* end
    to end over a genuine multi-round loop.
    """
    assert response.status in ("completed", "incomplete"), (
        f"[{transport}] expected completed or incomplete (token limit); "
        f"got: {response.status}"
    )

    output_types = [item.type for item in response.output]
    assert "function_call" in output_types, (
        f"[{transport}] accumulated output should contain an auto-executed "
        f"function_call; got: {output_types}"
    )
    assert "mcp_call" in output_types, (
        f"[{transport}] accumulated output should contain an MCP tool result "
        f"(mcp_call); got: {output_types}"
    )
    rounds = sum(
        1 for t in output_types
        if t in ("function_call", "message", "reasoning")
    )
    assert rounds >= 2, (
        f"[{transport}] accumulated output should span at least two inference "
        f"rounds; got: {output_types}"
    )

    # Usage is summed across every inference round into one terminal object.
    # We cannot predict the totals, but the summed object must be present,
    # positive, and internally consistent -- if merge_usage accumulated some
    # fields but not others, total would drift from input + output.
    usage = response.usage
    assert usage is not None, (
        f"[{transport}] terminal response must carry an accumulated usage "
        "object"
    )
    assert usage.input_tokens > 0, (
        f"[{transport}] accumulated input_tokens should be positive; "
        f"got: {usage.input_tokens}"
    )
    assert usage.output_tokens > 0, (
        f"[{transport}] accumulated output_tokens should be positive; "
        f"got: {usage.output_tokens}"
    )
    assert usage.total_tokens == usage.input_tokens + usage.output_tokens, (
        f"[{transport}] accumulated usage must be internally consistent "
        f"(total == input + output); got: {usage.input_tokens} + "
        f"{usage.output_tokens} != {usage.total_tokens}"
    )


class TestClientToolCompatVLLM:
    """Issue #1131: rich Codex client tools round-trip through a function-only
    vLLM Responses backend via ``openai_client_tool_compat``.

    The compat filter lowers ``custom``/``namespace``/``shell``/``tool_search``
    declarations to private ``function`` tools on the request (vLLM only ever
    sees functions) and restores the returned ``function_call`` items to their
    canonical typed items on the buffered response — over ``POST /v1/responses``,
    never ``/v1/chat/completions``, and without executing any client tool inside
    Praxis.
    """

    def test_custom_tool_round_trip_lowers_and_restores(
        self, client_tool_compat_client
    ):
        """A ``custom`` client tool is lowered to a private ``function`` vLLM
        accepts; the returned ``function_call`` is restored to a
        ``custom_tool_call`` with the original ``custom`` tool echoed back."""
        response = client_tool_compat_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the apply_patch tool. Do not answer directly. "
                "/no_think"
            ),
            tools=[
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a unified diff to the workspace.",
                }
            ],
            # Force the call so the small CI model is deterministic; the compat
            # filter lowers this custom selector to a function selector for vLLM.
            tool_choice={"type": "custom", "name": "apply_patch"},
            temperature=0,
            store=False,
            max_output_tokens=256,
        )

        assert response.status == "completed", response
        # Response phase: the function_call is restored to a custom_tool_call.
        custom_calls = [
            item for item in response.output if item.type == "custom_tool_call"
        ]
        assert len(custom_calls) >= 1, (
            "compat filter must restore the function_call to a custom_tool_call; "
            f"got output types: {[i.type for i in response.output]}"
        )
        assert custom_calls[0].name == "apply_patch"
        assert isinstance(custom_calls[0].input, str)
        # No un-restored private function_call may leak to the client.
        assert all(item.type != "function_call" for item in response.output), (
            f"lowered function must not leak: {[i.type for i in response.output]}"
        )
        # Request phase echo: the client sees its original ``custom`` tool back.
        assert any(t.type == "custom" for t in response.tools), response.tools

    @requires_vllm_compat
    def test_apply_patch_grammar_tool_round_trip_constrains_and_restores(
        self, client_tool_compat_client
    ):
        """#1834: a ``custom`` tool declaring the pinned Codex apply_patch Lark
        grammar is lowered to a private ``function`` whose ``input`` carries a
        JSON-Schema pattern; constrained decoding on vLLM emits a grammar-valid
        patch, and the returned call is restored to a ``custom_tool_call`` whose
        ``input`` is that patch. This is the live end-to-end proof that the pattern
        actually constrains generation on the pinned runtime — distinct from the
        ``exec_command`` coding workflow."""
        response = client_tool_compat_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the apply_patch tool to add a file named hello.txt "
                "containing the single line: hello world. Do not answer directly. "
                "/no_think"
            ),
            tools=[
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a unified diff to the workspace.",
                    "format": {
                        "type": "grammar",
                        "syntax": "lark",
                        "definition": APPLY_PATCH_GRAMMAR,
                    },
                }
            ],
            # Force the call so the small CI model is deterministic; the compat
            # filter lowers this custom selector to a function selector for vLLM.
            tool_choice={"type": "custom", "name": "apply_patch"},
            temperature=0,
            store=False,
            max_output_tokens=256,
        )

        assert response.status == "completed", response
        custom_calls = [
            item for item in response.output if item.type == "custom_tool_call"
        ]
        assert len(custom_calls) >= 1, (
            "compat filter must restore the function_call to a custom_tool_call; "
            f"got output types: {[i.type for i in response.output]}"
        )
        call = custom_calls[0]
        assert call.name == "apply_patch"
        assert isinstance(call.input, str)
        # The grammar constrained generation to an actual patch envelope.
        assert call.input.startswith("*** Begin Patch"), (
            f"the pattern must constrain generation to a patch: {call.input!r}"
        )
        assert "*** End Patch" in call.input, (
            f"the restored input must be a complete patch: {call.input!r}"
        )
        # No un-restored private function_call may leak to the client.
        assert all(item.type != "function_call" for item in response.output), (
            f"lowered function must not leak: {[i.type for i in response.output]}"
        )
        # The client sees its original grammar declaration echoed back.
        echoed = [t for t in response.tools if t.type == "custom"]
        assert echoed, f"the original custom grammar tool must be echoed: {response.tools}"

    def test_shell_tool_round_trip_lowers_and_restores(
        self, client_tool_compat_client
    ):
        """A local ``shell`` tool is lowered to a private ``function`` vLLM
        accepts; the returned call is restored to a schema-complete
        ``shell_call`` with its parsed action moved into the result."""
        response = client_tool_compat_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the shell tool with the command: echo ok. "
                "Do not answer directly. /no_think"
            ),
            tools=[{"type": "shell", "environment": {"type": "local"}}],
            tool_choice={"type": "shell"},
            temperature=0,
            store=False,
            max_output_tokens=256,
        )

        assert response.status == "completed", response
        shell_calls = [item for item in response.output if item.type == "shell_call"]
        assert len(shell_calls) >= 1, (
            "compat filter must restore the function_call to a shell_call; "
            f"got output types: {[i.type for i in response.output]}"
        )
        call = shell_calls[0]
        assert call.call_id, call
        assert call.action is not None, call
        assert call.action.commands, (
            "restored shell action must include commands: "
            f"{call.action}"
        )
        assert all(command for command in call.action.commands), (
            "every restored shell command must be non-empty: "
            f"{call.action}"
        )
        assert (
            call.action.timeout_ms is None or call.action.timeout_ms >= 0
        ), call.action
        assert (
            call.action.max_output_length is None
            or call.action.max_output_length >= 0
        ), call.action
        assert call.environment is not None, (
            "restored shell call must include its environment: "
            f"{call}"
        )
        assert call.environment.type == "local", (
            "restored shell call must identify a local environment: "
            f"{call.environment}"
        )
        assert all(item.type != "function_call" for item in response.output), (
            f"lowered function must not leak: {[i.type for i in response.output]}"
        )
        assert any(t.type == "shell" for t in response.tools), response.tools

    def test_tool_search_round_trip_lowers_and_restores(
        self, client_tool_compat_client
    ):
        """A client-executed ``tool_search`` declaration is lowered to a private
        ``function`` and its restored call preserves client ownership and parsed
        arguments through the OpenAI SDK."""
        response = client_tool_compat_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call tool_search for client tools. Do not answer "
                "directly. /no_think"
            ),
            tools=[{"type": "tool_search"}],
            tool_choice="required",
            temperature=0,
            store=False,
            max_output_tokens=256,
        )

        assert response.status == "completed", response
        search_calls = [
            item for item in response.output if item.type == "tool_search_call"
        ]
        assert len(search_calls) >= 1, (
            "compat filter must restore the function_call to a tool_search_call; "
            f"got output types: {[i.type for i in response.output]}"
        )
        call = search_calls[0]
        assert call.call_id, call
        assert call.execution == "client", call
        assert call.arguments is not None, call
        assert all(item.type != "function_call" for item in response.output), (
            f"lowered function must not leak: {[i.type for i in response.output]}"
        )
        assert any(t.type == "tool_search" for t in response.tools), response.tools

    def test_mcp_namespace_group_name_with_delimiter_is_accepted(
        self, client_tool_compat_client
    ):
        """A ``namespace`` group whose name carries the ``__`` flattening
        delimiter lowers rather than failing closed.

        Codex names an MCP tool namespace ``mcp__{server}``, so the ``__`` the
        compat filter uses to delimit its flattened
        ``agentic_ns__{namespace}__{member}`` wire names appears inside the group
        name itself. Reserving the delimiter rejected every Codex session that
        attaches an MCP server with HTTP 400 before any upstream call; the
        ambiguous pair now takes the hashed wire-name branch instead.

        Asserts only filter-guaranteed, model-independent invariants: whether the
        small CI model actually calls the member is model-dependent, so the test
        does not require a live tool call.
        """
        response = client_tool_compat_client.responses.create(
            model=VLLM_MODEL,
            input="Read the hosts file. /no_think",
            tools=[
                {
                    "type": "namespace",
                    "name": "mcp__codex_tui",
                    "description": "Codex MCP tools.",
                    "tools": [
                        {
                            "type": "function",
                            "name": "read_file",
                            "description": "Read a file from the workspace.",
                            "parameters": {
                                "type": "object",
                                "properties": {"path": {"type": "string"}},
                                "required": ["path"],
                                "additionalProperties": False,
                            },
                        }
                    ],
                }
            ],
            temperature=0,
            store=False,
            max_output_tokens=256,
        )

        # Reaching a terminal response at all is the regression guard: pre-fix the
        # compat filter rejected the group name with HTTP 400 (raised by the SDK as
        # BadRequestError) before any upstream call.
        assert response.status == "completed", response
        # No private flattened wire name may leak to the client.
        leaked = [
            name
            for name in (getattr(item, "name", None) for item in response.output)
            if isinstance(name, str) and name.startswith("agentic_ns__")
        ]
        assert not leaked, f"lowered namespace wire name leaked: {leaked}"
        # Request-phase echo: the client sees its original namespace tool back with
        # the group name intact, delimiter and all.
        echoed = [getattr(t, "name", None) for t in response.tools]
        assert "mcp__codex_tui" in echoed, response.tools

    @pytest.mark.parametrize(
        "description",
        ["", "   "],
        ids=["empty", "whitespace"],
    )
    def test_blank_namespace_description_is_accepted(
        self, client_tool_compat_client, description
    ):
        """Pinned ``NamespaceToolParam.description`` is a required string with no
        ``minLength``, so empty and whitespace-only values must round-trip through
        ``openai_client_tool_compat`` rather than failing closed with HTTP 400.

        Asserts only filter-guaranteed, model-independent invariants: reaching a
        completed response (no BadRequestError) and echoing the original namespace
        without leaking a private lowered wire name.
        """
        response = client_tool_compat_client.responses.create(
            model=VLLM_MODEL,
            input="Say hi. /no_think",
            tools=[
                {
                    "type": "namespace",
                    "name": "utils",
                    "description": description,
                    "tools": [
                        {
                            "type": "function",
                            "name": "ping",
                            "description": "Return ok.",
                            "parameters": {
                                "type": "object",
                                "properties": {},
                                "additionalProperties": False,
                            },
                        }
                    ],
                }
            ],
            temperature=0,
            store=False,
            max_output_tokens=2048,
        )

        assert response.status == "completed", (
            "blank namespace descriptions must be accepted; got "
            f"{response.status}: {response}"
        )
        leaked = [
            name
            for name in (getattr(item, "name", None) for item in response.output)
            if isinstance(name, str) and name.startswith("agentic_ns__")
        ]
        assert not leaked, f"lowered namespace wire name leaked: {leaked}"
        echoed = [getattr(t, "name", None) for t in response.tools]
        assert "utils" in echoed, (
            "original utils namespace must be echoed in response.tools; "
            f"got {response.tools}"
        )

    def test_single_round_declared_and_discovered_tools_lower_without_leaking(
        self, client_tool_compat_client
    ):
        """General single-request coverage: a declared rich ``custom`` tool and a
        ``tool_search``-discovered ``custom`` tool coexist on one request, are both
        lowered to private ``function`` selectors for the function-only backend, and
        the canonical echo plus restoration stay leak-free.

        A prior client-executed ``tool_search`` discovered ``apply_patch`` while the
        request also declares the rich ``custom`` ``run_python`` and forces the
        discovered tool via ``tool_choice``. The forced discovered selector is
        accepted (lowered ``custom`` -> ``function``, not rejected), and the response
        echoes the *declared* ``run_python`` back as ``custom`` (its echo is not
        clobbered by the discovered set) while never leaking a private ``function``
        tool or ``function_call`` item to the client.

        This asserts only filter-guaranteed, model-independent invariants: whether
        the small CI simulator actually emits the forced call is model-dependent, so
        the test does not require a live tool call. It exercises a single lowering
        only (the example pipeline transitions straight to ``done``), so it passes on
        both pre- and post-fix code and is deliberately NOT the #1249 IRR re-entry
        regression guard — that failure is unreachable through the live agentic loop
        and is pinned synthetically by the Rust unit test
        ``relowering_with_captured_echo_preserves_canonical_restoration``.
        """
        response = client_tool_compat_client.responses.create(
            model=VLLM_MODEL,
            input=[
                {
                    "type": "message",
                    "role": "user",
                    "content": (
                        "You MUST call the apply_patch tool. Do not answer "
                        "directly. /no_think"
                    ),
                },
                {
                    "type": "tool_search_call",
                    "call_id": "call_ts",
                    "execution": "client",
                    "arguments": {"query": "patch"},
                },
                {
                    "type": "tool_search_output",
                    "call_id": "call_ts",
                    "status": "completed",
                    "tools": [
                        {
                            "type": "custom",
                            "name": "apply_patch",
                            "description": "Apply a unified diff to the workspace.",
                            "format": {"type": "text"},
                        }
                    ],
                },
            ],
            tools=[
                {
                    "type": "custom",
                    "name": "run_python",
                    "description": "Run python code in the workspace.",
                }
            ],
            # Force the discovered custom tool: this exercises the discovered
            # tool_choice lowering path (custom -> function selector) and proves the
            # backend accepts it rather than rejecting an undeclared selector.
            # Whether the small CI simulator then honours the forced call is
            # model-dependent, so the assertions below never require a live call.
            tool_choice={"type": "custom", "name": "apply_patch"},
            temperature=0,
            store=False,
            max_output_tokens=256,
        )

        assert response.status == "completed", response
        # No un-restored private ``function_call`` may leak to the client, and any
        # tool call the model did emit must have been restored to a typed
        # ``custom_tool_call`` naming one of the two known tools (never a raw private
        # function call). This holds whether or not the model honoured the forced
        # choice, so it does not depend on the simulator emitting a call.
        assert all(item.type != "function_call" for item in response.output), (
            f"lowered function must not leak: {[i.type for i in response.output]}"
        )
        custom_calls = [
            item for item in response.output if item.type == "custom_tool_call"
        ]
        assert all(
            call.name in {"run_python", "apply_patch"} for call in custom_calls
        ), f"unexpected restored tool name: {[c.name for c in custom_calls]}"
        # The response echoes the *declared* rich tool back as ``custom`` — the
        # discovered set never overwrites the canonical declaration echo, and no
        # lowered private ``function`` tool leaks into the echoed set.
        assert any(
            t.type == "custom" and t.name == "run_python" for t in response.tools
        ), response.tools
        assert all(t.type != "function" for t in response.tools), response.tools
        # The discovered tool was never declared, so it is not echoed.
        assert all(t.name != "apply_patch" for t in response.tools), response.tools

    def test_streaming_custom_tool_restores_lifecycle(
        self, client_tool_compat_client
    ):
        """Issue #1159 (streaming half): a ``custom`` client tool is lowered to a
        private ``function`` vLLM accepts, and the streamed ``function_call``
        lifecycle is restored LIVE to a ``custom_tool_call`` by the
        ``openai_stream_events`` owner — over ``POST /v1/responses`` as one logical
        SSE lifecycle, with the private lowered name never leaking un-restored."""
        stream = client_tool_compat_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the apply_patch tool. Do not answer directly. "
                "/no_think"
            ),
            tools=[
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a unified diff to the workspace.",
                }
            ],
            # Force the call so the small CI model is deterministic; the compat
            # filter lowers this custom selector to a function selector for vLLM,
            # and openai_stream_events restores the streamed function_call live.
            tool_choice={"type": "custom", "name": "apply_patch"},
            temperature=0,
            store=False,
            stream=True,
            max_output_tokens=256,
        )

        event_types = []
        added_items = []
        final_response = None
        for event in stream:
            event_types.append(event.type)
            if event.type == "response.output_item.added":
                if event.item.type == "custom_tool_call":
                    ResponseCustomToolCall.model_validate(event.item.model_dump())
                added_items.append(event.item)
            if event.type == "response.completed":
                final_response = event.response

        # One coherent SSE lifecycle: created first, completed last.
        assert event_types[0] == "response.created", event_types
        assert event_types[-1] == "response.completed", event_types
        assert final_response is not None, (
            f"stream must terminate with a response.completed event; got: {event_types}"
        )
        assert final_response.status == "completed", final_response

        # The streamed function_call is restored LIVE to a custom_tool_call.
        output_types = [item.type for item in final_response.output]
        custom_calls = [
            item for item in final_response.output if item.type == "custom_tool_call"
        ]
        assert len(custom_calls) >= 1, (
            "openai_stream_events must restore the streamed function_call to a "
            f"custom_tool_call; got output types: {output_types}"
        )
        assert custom_calls[0].name == "apply_patch"
        assert isinstance(custom_calls[0].input, str)
        custom_added_items = [
            item for item in added_items if item.type == "custom_tool_call"
        ]
        assert custom_added_items, (
            "stream must announce the restored call with a custom_tool_call "
            f"output_item.added frame; got: {[item.type for item in added_items]}"
        )
        assert all(item.input == "" for item in custom_added_items), (
            "each restored custom_tool_call added frame must start with an empty "
            f"input: {[item.model_dump() for item in custom_added_items]}"
        )
        # No un-restored private function_call item may leak to the client.
        assert "function_call" not in output_types, (
            f"lowered function must not leak on the stream: {output_types}"
        )
        # Request-phase echo: the client sees its original ``custom`` tool back.
        assert any(t.type == "custom" for t in final_response.tools), (
            final_response.tools
        )

    @requires_real_inference
    def test_custom_tool_history_survives_native_responses_continuation(
        self, client_tool_compat_client
    ):
        """#1764: a stored ``custom_tool_call`` and its re-entered
        ``custom_tool_call_output`` must survive replay on a native function-only
        Responses continuation, lowering to a correlated ``function_call`` /
        ``function_call_output`` pair for the backend without dropping the prior
        client-tool execution context or leaking the private lowered name.

        The turn-1 ``custom_tool_call`` lives only in persisted history, so the
        continuation exercises the stored replay path (not re-entry alone). Before
        the fix the stored call was dropped before adapter lowering, leaving the
        re-entered output orphaned; the continuation must now still complete and
        correlate to the caller's turn.
        """
        first = client_tool_compat_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the apply_patch tool. Do not answer directly. "
                "/no_think"
            ),
            tools=[
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a unified diff to the workspace.",
                }
            ],
            tool_choice={"type": "custom", "name": "apply_patch"},
            temperature=0,
            store=True,
            max_output_tokens=256,
        )

        assert first.status == "completed", first
        custom_calls = [
            item for item in first.output if item.type == "custom_tool_call"
        ]
        assert len(custom_calls) >= 1, (
            f"first turn must produce a custom_tool_call; got: {[i.type for i in first.output]}"
        )
        call_id = custom_calls[0].call_id

        second = client_tool_compat_client.responses.create(
            model=VLLM_MODEL,
            input=[
                {
                    "type": "custom_tool_call_output",
                    "call_id": call_id,
                    "output": "Applied the patch successfully.",
                }
            ],
            tools=[
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a unified diff to the workspace.",
                }
            ],
            previous_response_id=first.id,
            temperature=0,
            store=True,
            max_output_tokens=256,
        )

        assert second.status == "completed", second
        assert second.previous_response_id == first.id, second.previous_response_id
        assert all(
            item.type not in ("function_call", "function_call_output")
            for item in second.output
        ), f"lowered names must not leak on continuation: {[i.type for i in second.output]}"
        assert any(t.type == "custom" for t in second.tools), second.tools

    def test_malformed_apply_patch_call_fails_closed_with_502_naming_the_tool(
        self, client_tool_compat_malformed_client
    ):
        """A backend `function_call` for `apply_patch` whose arguments violate
        the pinned grammar cannot be restored losslessly. The buffered 502
        must name the client's declared tool but never the private lowered
        wire name (`openai_client_tool_compat::reject_lossy_restore`)."""
        with pytest.raises(APIStatusError) as error:
            client_tool_compat_malformed_client.responses.create(
                model=VLLM_MODEL,
                input="You MUST call the apply_patch tool. /no_think",
                tools=[
                    {
                        "type": "custom",
                        "name": "apply_patch",
                        "description": "Apply a unified diff to the workspace.",
                        "format": {
                            "type": "grammar",
                            "syntax": "lark",
                            "definition": APPLY_PATCH_GRAMMAR,
                        },
                    }
                ],
                tool_choice={"type": "custom", "name": "apply_patch"},
                temperature=0,
                store=False,
                max_output_tokens=256,
            )

        assert error.value.status_code == 502, error.value
        message = error.value.response.json()["error"]["message"]
        assert "apply_patch" in message, (
            f"the rejection must name the client's declared tool: {message}"
        )
        # The private lowered wire name is this tool's flat registration, which
        # for a top-level custom tool is its own declared name — so the leak
        # guard here is that no *other* internal shape (the lowered function's
        # raw arguments envelope) surfaces, which the status/message shape above
        # already rules out: a successful custom_tool_call would be a 200.
        assert MalformedApplyPatchBackendHandler.request_count == 1


class TestClientToolCompatChatVLLM:
    """Issue #1206: rich Codex client tools reach a function-only **Chat
    Completions** backend by composing ``openai_client_tool_compat`` with
    ``openai_responses_to_chat_completions`` in one iterative-router step.

    Unlike :class:`TestClientToolCompatVLLM` (native Responses backend), here the
    backend only ever sees ``POST /v1/chat/completions`` with plain ``function``
    tools: compat lowers the rich ``custom``/``namespace``/``shell``/``tool_search``
    declarations into private functions in ``request_body``, r2c translates the
    lowered Responses request into a Chat request, and on the response path r2c
    rebuilds the Responses object first, then compat (buffered) or
    ``openai_stream_events`` (streaming, #1159) restores the private
    ``function_call`` items to their canonical typed items — with no private
    lowered name ever leaking to the client.
    """

    @requires_real_inference
    def test_custom_tool_round_trip_over_chat_backend(
        self, client_tool_compat_chat_client
    ):
        """A ``custom`` client tool is lowered to a private ``function`` the Chat
        backend accepts; the translated ``function_call`` is restored to a
        ``custom_tool_call`` with the original ``custom`` tool echoed back."""
        response = client_tool_compat_chat_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input=(
                "You MUST call the apply_patch tool. Do not answer directly. "
                "/no_think"
            ),
            tools=[
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a unified diff to the workspace.",
                }
            ],
            # Force the call so the small CI model is deterministic; compat lowers
            # this custom selector to a function selector for the Chat backend.
            tool_choice={"type": "custom", "name": "apply_patch"},
            temperature=0,
            store=False,
            max_output_tokens=256,
        )

        assert response.status == "completed", response
        custom_calls = [
            item for item in response.output if item.type == "custom_tool_call"
        ]
        assert len(custom_calls) >= 1, (
            "compat must restore the translated function_call to a custom_tool_call "
            f"over a Chat backend; got output types: {[i.type for i in response.output]}"
        )
        assert custom_calls[0].name == "apply_patch"
        assert isinstance(custom_calls[0].input, str)
        # No un-restored private function_call may leak to the client.
        assert all(item.type != "function_call" for item in response.output), (
            f"lowered function must not leak: {[i.type for i in response.output]}"
        )
        # Request-phase echo: the client sees its original ``custom`` tool back.
        assert any(t.type == "custom" for t in response.tools), response.tools

    @requires_real_inference
    def test_streaming_custom_tool_restores_over_chat_backend(
        self, client_tool_compat_chat_client
    ):
        """The streamed Chat tool-call is translated by r2c into a Responses SSE
        lifecycle and restored LIVE to a ``custom_tool_call`` by
        ``openai_stream_events`` — one coherent SSE lifecycle, no leaked name."""
        stream = client_tool_compat_chat_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input=(
                "You MUST call the apply_patch tool. Do not answer directly. "
                "/no_think"
            ),
            tools=[
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a unified diff to the workspace.",
                }
            ],
            tool_choice={"type": "custom", "name": "apply_patch"},
            temperature=0,
            store=False,
            stream=True,
            max_output_tokens=256,
        )

        event_types = []
        final_response = None
        for event in stream:
            event_types.append(event.type)
            if event.type == "response.completed":
                final_response = event.response

        assert event_types[0] == "response.created", event_types
        assert event_types[-1] == "response.completed", event_types
        assert final_response is not None, (
            f"stream must terminate with a response.completed event; got: {event_types}"
        )
        assert final_response.status == "completed", final_response

        output_types = [item.type for item in final_response.output]
        custom_calls = [
            item for item in final_response.output if item.type == "custom_tool_call"
        ]
        assert len(custom_calls) >= 1, (
            "openai_stream_events must restore the streamed function_call to a "
            f"custom_tool_call over a Chat backend; got output types: {output_types}"
        )
        assert custom_calls[0].name == "apply_patch"
        assert isinstance(custom_calls[0].input, str)
        # A private ``custom_tool_call_input`` lifecycle must be emitted, never the
        # private ``function_call_arguments`` events for the lowered name.
        assert any(
            evt.startswith("response.custom_tool_call_input") for evt in event_types
        ), event_types
        assert "function_call" not in output_types, (
            f"lowered function must not leak on the stream: {output_types}"
        )
        assert any(t.type == "custom" for t in final_response.tools), (
            final_response.tools
        )

    @requires_real_inference
    def test_custom_tool_output_continuation_over_chat_backend(
        self, client_tool_compat_chat_client
    ):
        """A ``custom_tool_call_output`` re-entered on a stored continuation is
        lowered to a ``function_call_output`` history item and translated by r2c
        into a Chat ``role: tool`` message, so the correlated second turn completes
        without leaking the private lowered name."""
        first = client_tool_compat_chat_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input=(
                "You MUST call the apply_patch tool. Do not answer directly. "
                "/no_think"
            ),
            tools=[
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a unified diff to the workspace.",
                }
            ],
            tool_choice={"type": "custom", "name": "apply_patch"},
            temperature=0,
            store=True,
            max_output_tokens=256,
        )

        assert first.status == "completed", first
        custom_calls = [
            item for item in first.output if item.type == "custom_tool_call"
        ]
        assert len(custom_calls) >= 1, (
            f"first turn must produce a custom_tool_call; got: {[i.type for i in first.output]}"
        )
        call_id = custom_calls[0].call_id

        second = client_tool_compat_chat_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input=[
                {
                    "type": "custom_tool_call_output",
                    "call_id": call_id,
                    "output": "Applied the patch successfully.",
                }
            ],
            tools=[
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a unified diff to the workspace.",
                }
            ],
            previous_response_id=first.id,
            temperature=0,
            store=True,
            max_output_tokens=256,
        )

        assert second.status == "completed", second
        # The continuation must correlate to the caller's turn and never surface a
        # private lowered function_call/output to the client.
        assert second.previous_response_id == first.id, second.previous_response_id
        assert all(
            item.type not in ("function_call", "function_call_output")
            for item in second.output
        ), f"lowered names must not leak on continuation: {[i.type for i in second.output]}"
        assert any(t.type == "custom" for t in second.tools), second.tools


@pytest.fixture(scope="session")
def scripted_mcp_backend(request):
    """Start a scripted native Responses backend for MCP tests."""
    port = _free_port()
    handler = getattr(request, "param", McpInvalidArgsBackendHandler)
    server = HTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield port
    server.shutdown()


@pytest.fixture(scope="session")
def scripted_mcp_proxy(
    tmp_path_factory, request, weather_server, clock_server, nemo_guardrails_server, scripted_mcp_backend
):
    """Start the full-flow agentic proxy against a scripted Responses backend."""
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("scripted-mcp-responses")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=f"127.0.0.1:{scripted_mcp_backend}",
        mcp_endpoint=weather_server.url,
        clock_mcp_endpoint=clock_server.url,
        nemo_port=nemo_guardrails_server,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False
    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Scripted MCP Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def scripted_mcp_client(scripted_mcp_proxy):
    """Return an OpenAI client pointed at the deterministic MCP proxy."""
    proxy_port = scripted_mcp_proxy
    return _make_openai_client(
        proxy_port,
        default_headers={**TRUSTED_OWNER_HEADERS, **TRUSTED_MCP_HEADERS},
    )


def _request_paired_mcp_tools(client, *, parallel):
    return client.responses.create(
        model=VLLM_MODEL,
        input=(
            "You MUST call both get_weather and get_time for Paris "
            "in the same turn before answering. Do not omit either "
            "function. /no_think"
        ),
        tools=[
            {
                "type": "mcp",
                "server_label": "utilities",
                "connector_id": "trusted-mcp",
                "allowed_tools": ["weather_get_weather", "clock_get_time"],
                "require_approval": "never",
            }
        ],
        parallel_tool_calls=parallel,
        store=False,
        max_output_tokens=512,
    )


def _assert_mcp_results_paired(response):
    mcp_calls = [item for item in response.output if item.type == "mcp_call"]
    assert len(mcp_calls) == 2, (
        "both calls must execute exactly once; "
        f"got: {[item.type for item in response.output]}"
    )
    outputs = {item.name: item.output or "" for item in mcp_calls}
    assert set(outputs) == {"weather_get_weather", "clock_get_time"}
    assert "72F and sunny" in outputs["weather_get_weather"], (
        "get_weather must carry its own result"
    )
    assert "12:00 PM" in outputs["clock_get_time"], "get_time must carry its own result"


@qualification_profile("supporting")
@pytest.mark.parametrize(
    "scripted_mcp_backend", [McpSequentialBackendHandler], indirect=True, ids=["sequential"]
)
def test_sequential_mcp_tool_results_stay_paired(scripted_mcp_client):
    response = _request_paired_mcp_tools(scripted_mcp_client, parallel=False)
    _assert_mcp_results_paired(response)
    assert any(item.type == "message" for item in response.output)


@qualification_profile("supporting")
def test_mcp_schema_invalid_arguments_rejected_without_outbound_call(
    scripted_mcp_client, weather_server,
):
    """Schema-invalid MCP arguments are rejected at the gateway (issue #1125).

    The backend emits a ``get_weather`` call whose ``city`` argument is a number,
    violating the tool's advertised ``inputSchema``. The gateway must reject it
    with an actionable, value-free tool error, make zero outbound ``tools/call``,
    and let the loop recover to a model message.
    """
    tools = [
        {
            "type": "mcp",
            "server_label": "weather",
            "connector_id": "trusted-mcp",
            "allowed_tools": ["weather_get_weather"],
            "require_approval": "never",
        }
    ]
    calls_before = weather_server.tool_call_count()

    response = scripted_mcp_client.responses.create(
        model=VLLM_MODEL,
        input="What is the weather in Paris?",
        tools=tools,
        store=True,
        max_output_tokens=512,
    )

    # Zero outbound tools/call: the violation is caught before dispatch.
    assert weather_server.tool_call_count() == calls_before, (
        "schema-invalid arguments must not reach the upstream MCP server"
    )

    mcp_calls = [item for item in response.output if item.type == "mcp_call"]
    assert len(mcp_calls) == 1, (
        "the rejected call should surface exactly one mcp_call; got "
        f"{[item.type for item in response.output]}"
    )
    rejected = mcp_calls[0]
    # The gateway returns a structured mcp_call error; the SDK exposes it as an
    # McpToolExecutionError (`.content`). Fall back to str for older SDK lanes.
    error_text = getattr(rejected.error, "content", None)
    if error_text is None:
        error_text = rejected.error if isinstance(rejected.error, str) else str(rejected.error or "")
    assert "tool call arguments do not match the tool input schema" in error_text, (
        f"the mcp_call must carry the actionable schema error: {rejected.error!r}"
    )
    assert not rejected.output, "a rejected call produces no tool output"
    # The offending value is masked out of the client-visible result.
    assert "42" not in error_text, (
        f"the offending value must not be echoed to the client: {rejected.error!r}"
    )
    # The loop re-enters inference and resumes to a model message.
    assert any(item.type == "message" for item in response.output), (
        "the loop should resume to a model message after the rejection; got "
        f"{[item.type for item in response.output]}"
    )


@qualification_profile("supporting")
@pytest.mark.parametrize(
    "scenario",
    ["eager", "cached", "empty-list", "eager-stream", "listing-failure",
     "deferred-listing-failure", "policy-rejection"],
)
def test_mcp_connector_inside_irr(tmp_path, nemo_guardrails_server, weather_server, scenario):
    """Observe MCP exchanges, inference bodies, and the SDK through the real IRR.

    The scenarios that list and call a tool use the real weather server; the
    mock stays for a listing that fails or is empty.
    """
    real_server = scenario in {"eager", "cached", "eager-stream"}
    weather_server.clear()
    deferred = scenario == "deferred-listing-failure"
    listing_fails = deferred or scenario == "listing-failure"
    streaming = listing_fails or scenario == "eager-stream"
    model_requests = []
    exchanges = []

    def mcp_exchanges():
        if not real_server:
            return exchanges
        return [
            (request["message"]["method"], request["headers"].get("x-mcp-egress"))
            for request in weather_server.requests()
            if (request["message"] or {}).get("method") in {"tools/list", "tools/call"}
        ]

    class RecordingMcp(MCPHandler):
        _request_count = 0

        def _json_rpc(self, rid, result, error=None) -> None:
            if result is not None and "tools" in result:
                exchanges.append(("tools/list", self.headers.get("x-mcp-egress")))
                if listing_fails:
                    return super()._json_rpc(
                        rid, None, {"code": -32603, "message": "listing unavailable"},
                    )
                if scenario == "empty-list":
                    result = {"tools": []}
            return super()._json_rpc(rid, result, error)

    class RecordingModel(McpStructuredResultBackendHandler):
        def _output(self, request_body):
            model_requests.append(request_body)
            if scenario == "empty-list":
                return [{
                    "id": "msg_empty_catalog", "type": "message", "status": "completed",
                    "role": "assistant", "content": [{"type": "output_text", "text": "done"}],
                }]
            return super()._output(request_body)

        def do_POST(self):
            if not streaming or scenario == "listing-failure":
                return super().do_POST()
            request_body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if deferred:
                model_requests.append(request_body)
                item = {"id": "tsc_mock", "type": "tool_search_call", "status": "completed"}
            else:
                (item,) = self._output(request_body)
            response = {
                "id": f"resp_mcp_round_{len(model_requests)}", "object": "response",
                "status": "in_progress", "output": [], "model": VLLM_MODEL,
                "created_at": 1700000000, "temperature": 0.25,
            }
            events = [
                ("response.created", {"response": response}),
                ("response.output_item.added", {"output_index": 0, "item": item}),
                ("response.output_item.done", {"output_index": 0, "item": item}),
                ("response.completed", {"response": {
                    **response, "status": "completed", "output": [item],
                }}),
            ]
            payload = "".join(
                f"event: {kind}\ndata: "
                + json.dumps(dict(data, type=kind, sequence_number=seq))
                + "\n\n"
                for seq, (kind, data) in enumerate(events)
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    servers = [
        HTTPServer(("127.0.0.1", 0), handler)
        for handler in (RecordingMcp, RecordingModel)
    ]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()

    try:
        mcp_port, model_port = (server.server_port for server in servers)
        mcp_url = weather_server.url if real_server else f"http://127.0.0.1:{mcp_port}/mcp"
        port = _free_port()
        config = Path(_write_full_flow_config(
            port,
            str(tmp_path / "responses.db"),
            backend_endpoint=f"127.0.0.1:{model_port}",
            mcp_endpoint=mcp_url,
            nemo_port=nemo_guardrails_server,
            require_connector=False if scenario == "cached" else None,
            url_connector=True,
        ))
        try:
            yaml = config.read_text()
            # This test covers MCP listing inside IRR, not the broker (the Rust
            # full-flow tests cover that), so it uses a URL connector whose
            # outbound chain marks every exchange it sends.
            anchor = (
                "                      config_path: examples/configs/openai/responses/mcp-egress.ppe.yaml\n"
                "                      body_access: read_only\n"
            )
            assert yaml.count(anchor) == 1
            yaml = yaml.replace(
                anchor,
                anchor
                + "                    - filter: headers\n"
                "                      request_set:\n"
                "                        - name: x-mcp-egress\n"
                "                          value: connector\n",
            )
            config.write_text(yaml)
            log_path = tmp_path / "praxis.log"
            with log_path.open("w") as log, subprocess.Popen(
                [_find_binary(), "-c", str(config)], stdout=log, stderr=subprocess.STDOUT,
            ) as proc:
                try:
                    _wait_for_proxy(port, proc, str(log_path))
                    with _make_openai_client(
                        port, default_headers={**TRUSTED_OWNER_HEADERS, **TRUSTED_MCP_HEADERS},
                    ) as client:
                        tool = {
                            "type": "mcp",
                            "server_label": "weather",
                            "allowed_tools": ["get_weather"],
                            "require_approval": "never",
                        }
                        if scenario == "policy-rejection":
                            tool["server_url"] = mcp_url
                            with pytest.raises(openai.BadRequestError):
                                client.responses.create(
                                    model=VLLM_MODEL, input="Find the weather.", tools=[tool],
                                    stream=True, store=False,
                                )
                            assert RecordingMcp.request_count() == 0
                            assert model_requests == []
                            return
                        if scenario == "cached":
                            # Only unauthenticated, exact-target direct listings are eligible.
                            tool["server_url"] = mcp_url
                        else:
                            tool["connector_id"] = "trusted-mcp"
                        if deferred:
                            tool["defer_loading"] = True
                        response = client.responses.create(
                            model=VLLM_MODEL,
                            input="What is the weather in Paris?",
                            tools=[{"type": "tool_search"}, tool] if deferred else [tool],
                            stream=streaming,
                            store=listing_fails or scenario == "cached",
                        )
                        if listing_fails:
                            events = list(response)
                            assert mcp_exchanges() == [("tools/list", "connector")]
                            if deferred:
                                assert len(model_requests) == 1
                                sanitized = model_requests[0]["tools"][1]
                                assert sanitized["type"] == "mcp"
                                assert "connector_id" not in sanitized
                                assert "server_url" not in sanitized
                            else:
                                assert model_requests == []
                            types = [event.type for event in events]
                            assert types.count("response.mcp_list_tools.failed") == 1
                            assert types.count("response.created") == 1
                            assert types[-1] == "response.failed"
                            sequences = [event.sequence_number for event in events]
                            assert sequences == sorted(set(sequences))
                            failed = events[-1].response
                            assert failed.id == events[0].response.id
                            assert failed.status == "failed"
                            stored = _retrieve_with_retry(client, failed.id)
                            assert stored.status == "failed"
                            if deferred:
                                for snapshot in (events[0].response, failed, stored):
                                    assert snapshot.created_at == 1700000000
                                    assert snapshot.temperature == 0.25
                            assert stored.output[-1].type == "mcp_list_tools"
                            assert stored.output[-1].id == failed.output[-1].id
                        elif scenario == "eager-stream":
                            events = list(response)
                            kinds = [event.type for event in events]
                            listed = kinds.index("response.mcp_list_tools.completed")
                            message = next(
                                i for i, event in enumerate(events)
                                if event.type == "response.output_item.added"
                                and event.item.type == "message"
                            )
                            assert listed < message
                            assert kinds.count("response.created") == 1
                            assert kinds[-1] == "response.completed"
                            assert mcp_exchanges() == [("tools/list", "connector"), ("tools/call", "connector")]
                            assert len(model_requests) == 2
                        elif scenario == "empty-list":
                            listings = [item for item in response.output if item.type == "mcp_list_tools"]
                            assert len(listings) == 1
                            assert listings[0].server_label == "weather"
                            assert listings[0].tools == []
                            assert response.output_text == "done"
                            assert mcp_exchanges() == [("tools/list", "connector")]
                            assert len(model_requests) == 1
                            assert not model_requests[0].get("tools")
                        else:
                            assert mcp_exchanges() == [("tools/list", "connector"), ("tools/call", "connector")]
                            assert response.status == "completed"
                            assert response.output_text == "done"
                            listings = [item for item in response.output if item.type == "mcp_list_tools"]
                            assert len(listings) == 1
                            assert listings[0].server_label == "weather"
                            calls = [item for item in response.output if item.type == "mcp_call"]
                            assert len(calls) == 1
                            assert "72F and sunny in Paris" in calls[0].output
                            assert calls[0].id == "call_mcp_invalid_1"
                            if scenario == "cached":
                                _retrieve_with_retry(client, response.id)
                                resumed = client.responses.create(
                                    model=VLLM_MODEL,
                                    previous_response_id=response.id,
                                    input="Use the same tool catalogue.",
                                    tools=[tool],
                                    store=False,
                                )
                                assert sum(item.type == "mcp_list_tools" for item in resumed.output) == 1
                                assert mcp_exchanges().count(("tools/list", "connector")) == 1
                finally:
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
        finally:
            config.unlink()
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()

    if scenario in {"eager", "cached", "eager-stream"}:
        if scenario == "cached":
            assert len(model_requests) >= 3
        else:
            assert len(model_requests) == 2
        first, second = model_requests[:2]
        assert len(first["tools"]) == 1
        assert first["tools"][0]["type"] == "function"
        assert first["tools"][0]["name"].endswith("get_weather")
        assert second["tools"] == first["tools"]
        results = [item for item in second["input"] if item["type"] == "function_call_output"]
        assert len(results) == 1
        assert results[0]["call_id"] == "call_mcp_invalid_1"
        assert "72F and sunny in Paris" in results[0]["output"]


@pytest.fixture(scope="session")
def structured_mcp_client(
    tmp_path_factory, request, nemo_guardrails_server, weather_server, clock_server
):
    """Full-flow agentic proxy with a 10 MiB retained budget, a scripted model,
    and the real MCP servers, or the mock MCP handler given as the parameter."""
    servers = []
    mock = getattr(request, "param", None)
    for handler in filter(None, (McpStructuredResultBackendHandler, mock)):
        server = HTTPServer(("127.0.0.1", _free_port()), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
    backend_port = servers[0].server_port
    mcp_endpoints = {
        "mcp_endpoint": weather_server.url, "clock_mcp_endpoint": clock_server.url,
    }
    if mock:
        mcp_endpoints = {"mcp_endpoint": f"http://127.0.0.1:{servers[1].server_port}/mcp"}

    port = _free_port()
    db_dir = tmp_path_factory.mktemp("structured-mcp-responses")
    config_path = _write_full_flow_config(
        port,
        str(db_dir / "responses.db"),
        backend_endpoint=f"127.0.0.1:{backend_port}",
        **mcp_endpoints,
        nemo_port=nemo_guardrails_server,
        max_retained_bytes=10_485_760,
    )
    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False
    proc = subprocess.Popen(
        [_find_binary(), "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield _make_openai_client(
            port,
            default_headers={**TRUSTED_OWNER_HEADERS, **TRUSTED_MCP_HEADERS},
        )
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        for server in servers:
            server.shutdown()
        if not started or request.session.testsfailed > 0:
            print(
                f"\n=== Structured MCP Praxis logs ===\n{_read_log_tail(log_path, 200)}",
                file=sys.stderr,
            )
        os.unlink(config_path)


@qualification_profile("supporting")
def test_retained_budget_admits_structured_mcp_result(structured_mcp_client, weather_server):
    """A structured MCP result fits a 10 MiB retained budget (issue #1847).

    The per-call parse allowance is ~1.5 MB: enough for the MCP result charge
    (~0.4 MB) but not the provider-output charge (~4.9 MB) once applied to MCP
    replies.
    """
    calls_before = weather_server.tool_call_count()
    model_requests_before = McpStructuredResultBackendHandler.request_count

    response = structured_mcp_client.responses.create(
        model=VLLM_MODEL,
        input="What is the weather in Paris?",
        tools=[
            {
                "type": "mcp",
                "server_label": "weather",
                "connector_id": "trusted-mcp",
                "allowed_tools": ["weather_get_report"],
                "require_approval": "never",
            }
        ],
        store=False,
    )

    assert response.status == "completed", response
    mcp_calls = [item for item in response.output if item.type == "mcp_call"]
    assert len(mcp_calls) == 1, [item.type for item in response.output]
    assert mcp_calls[0].error is None, mcp_calls[0].error
    assert "72F and sunny in Paris" in (mcp_calls[0].output or ""), mcp_calls[0]
    assert weather_server.tool_call_count() == calls_before + 1
    assert McpStructuredResultBackendHandler.request_count == model_requests_before + 2
    assert response.output_text == "done"


@qualification_profile("supporting")
@pytest.mark.parametrize(
    ("tool", "expected_output"),
    [
        ("weather_get_temperature", {"content": [], "structuredContent": {"temperature": 22.5}}),
        ("weather_get_report", {
            "content": [{"type": "text", "text": "72F and sunny in Paris"}],
            "structuredContent": WEATHER_REPORT,
        }),
        ("weather_get_summary", {
            "content": [
                {"type": "text", "text": "Weather fetched"},
                {"type": "resource_link", "uri": "file:///weather/map.png", "name": "map"},
            ],
            "structuredContent": {"temperature": 22.5},
        }),
        ("weather_get_weather", "72F and sunny in Paris"),
    ],
    ids=["structured-only", "text-and-structured", "mixed-and-structured", "text-only-control"],
)
@pytest.mark.parametrize("stream", [False, True], ids=["finite", "streaming"])
def test_structured_mcp_result_is_preserved_in_model_and_public_output(
    structured_mcp_client, tool, expected_output, stream
):
    """Issue #1899: the real proxy preserves both MCP result representations."""
    requests_before = len(McpStructuredResultBackendHandler.captured_requests)
    response = structured_mcp_client.responses.create(
        model=VLLM_MODEL,
        input="What is the weather in Paris?",
        tools=[{"type": "mcp", "server_label": "weather", "connector_id": "trusted-mcp",
                "allowed_tools": [tool], "require_approval": "never"}],
        store=False, stream=stream,
    )
    if stream:
        events = list(response)
        completed = [event for event in events if event.type == "response.completed"]
        assert len(completed) == 1, [event.type for event in events]
        assert sum(event.type == "response.created" for event in events) == 1
        assert not any(event.type in {"error", "response.failed"} for event in events)
        response = completed[0].response
    assert response.status == "completed", response
    assert response.output_text == "done", response
    calls = [item for item in response.output if item.type == "mcp_call"]
    assert len(calls) == 1, response.output
    assert calls[0].error is None, calls[0]
    if isinstance(expected_output, str):
        assert calls[0].output == expected_output
    else:
        assert json.loads(calls[0].output) == expected_output
    requests = McpStructuredResultBackendHandler.captured_requests[requests_before:]
    assert len(requests) == 2, requests
    model_outputs = [item for item in requests[1]["input"] if item["type"] == "function_call_output"]
    assert len(model_outputs) == 1, requests[1]
    assert model_outputs[0]["output"] == calls[0].output


@qualification_profile("supporting")
@pytest.mark.parametrize("structured_mcp_client", [OversizedStructuredMCPHandler], indirect=True)
def test_oversized_structured_mcp_result_still_stops_before_model_continuation(structured_mcp_client):
    """Preserving structured content must not bypass existing dispatch limits."""
    requests_before = len(McpStructuredResultBackendHandler.captured_requests)
    with pytest.raises(APIStatusError) as error:
        structured_mcp_client.responses.create(
            model=VLLM_MODEL, input="Weather?", store=False,
            tools=[{"type": "mcp", "server_label": "weather", "connector_id": "trusted-mcp",
                    "allowed_tools": ["weather_get_weather"], "require_approval": "never"}],
        )
    assert error.value.status_code == 502, error.value
    assert "processing limit" in error.value.response.json()["error"]["message"]
    assert len(McpStructuredResultBackendHandler.captured_requests) == requests_before + 1


class TestAgenticLoopVLLM:
    """Agentic-loop integration tests against the selected backend."""

    def test_mcp_connector_only_rejects_direct_url_before_callout(
        self, agentic_client, weather_server,
    ):
        """Issue #1672: raw client URLs cannot bypass operator connectors."""
        weather_server.clear()

        with pytest.raises(BadRequestError) as exc_info:
            agentic_client.responses.create(
                model=VLLM_MODEL,
                input="What is the weather in Paris? /no_think",
                tools=[
                    {
                        "type": "mcp",
                        "server_label": "weather",
                        "server_url": weather_server.url,
                        "allowed_tools": ["get_weather"],
                        "require_approval": "never",
                    }
                ],
                store=False,
                max_output_tokens=128,
            )

        assert exc_info.value.status_code == 400, exc_info.value
        assert exc_info.value.body["message"] == (
            "Direct MCP server URLs are disabled by your administrator. "
            "Use an administrator-configured connector_id instead."
        )
        # An earlier test's session DELETE can still arrive here.
        received = [r for r in weather_server.requests() if r["http_method"] != "DELETE"]
        assert received == [], (
            "connector-only rejection must happen before any MCP request"
        )

    def test_mcp_discovery_lists_both_servers_tools_under_their_prefixes(
        self, agentic_client,
    ):
        """Issue #2516: one connector lists every server behind the broker."""
        response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input="Say hello. Do not call a tool. /no_think",
            tools=[
                {
                    "type": "mcp",
                    "server_label": "utilities",
                    "connector_id": "trusted-mcp",
                    "require_approval": "never",
                }
            ],
            store=False,
            # The simulator echoes the prompt, which carries every tool.
            max_output_tokens=4096,
        )

        (listing,) = [item for item in response.output if item.type == "mcp_list_tools"]
        assert {tool.name for tool in listing.tools} == {
            "weather_get_weather",
            "weather_get_weather_map",
            "weather_get_report",
            "weather_get_temperature",
            "weather_get_summary",
            "clock_get_time",
            "clock_get_timezone",
        }

    @pytest.mark.parametrize(
        ("called", "server_tool", "result"),
        [
            ("weather", "get_weather", "72F and sunny in"),
            ("clock", "get_time", "12:00 PM in"),
        ],
        ids=["weather", "clock"],
    )
    def test_mcp_connector_calls_the_server_that_owns_the_tool(
        self, agentic_client, weather_server, clock_server, called, server_tool, result,
    ):
        """The broker sends the call, under the server's own tool name and with
        the trusted MCP identity (#1672), to one of its two servers (#2516)."""
        servers = {"weather": weather_server, "clock": clock_server}
        for server in servers.values():
            server.clear()

        response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                f"You MUST call the {server_tool} function for Paris. "
                "Do not answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "mcp",
                    "server_label": "utilities",
                    "connector_id": "trusted-mcp",
                    "allowed_tools": [f"{called}_{server_tool}"],
                    "require_approval": "never",
                }
            ],
            store=False,
            max_output_tokens=512,
        )

        assert response.status in ("completed", "incomplete"), response
        calls = [item for item in response.output if item.type == "mcp_call"]
        assert calls, [item.type for item in response.output]
        for call in calls:
            assert call.name == f"{called}_{server_tool}"
            assert call.error is None, call
            assert result in call.output, call

        server = servers.pop(called)
        assert {call["params"]["name"] for call in server.calls("tools/call")} == {server_tool}
        assert set(server.header_values("authorization")) == {
            f"Bearer {TRUSTED_MCP_HEADERS['x-user-mcp-key']}"
        }
        assert set(server.header_values("x-mcp-authorized")) == {
            TRUSTED_MCP_HEADERS["x-mcp-authorized"]
        }
        (other,) = servers.values()
        assert other.tool_call_count() == 0, "only the tool's own server receives the call"

    def test_protected_mode_excludes_untrusted_direct_mcp_tool(
        self, admission_client, weather_server,
    ):
        """Protected metadata admission excludes a client-selected direct MCP
        target before inference (#1724).

        The direct ``server_url`` is untrusted, so in protected mode its tools
        never reach the model and the untrusted server is never dispatched: the
        response carries no ``mcp_call`` and the server records no tool call.
        """
        calls_before = weather_server.tool_call_count()

        response = admission_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "Call get_weather for Paris if a weather tool is available; "
                "otherwise just answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "mcp",
                    "server_label": "weather",
                    "server_url": weather_server.url,
                    "allowed_tools": ["get_weather"],
                    "require_approval": "never",
                }
            ],
            store=False,
            max_output_tokens=256,
        )

        assert response.status in ("completed", "incomplete"), (
            f"request should proceed with the tool excluded; got: {response.status}"
        )
        output_types = [item.type for item in response.output]
        assert "mcp_call" not in output_types, (
            "an untrusted direct target's tool must not execute in protected "
            f"mode; got: {output_types}"
        )
        assert weather_server.tool_call_count() == calls_before, (
            "the untrusted direct target must never be dispatched in protected mode"
        )

    def test_retained_budget_allows_default_store_for_plain_text(self, agentic_client):
        """The default Store path persists a bounded plain text response."""
        response = agentic_client.responses.create(model=VLLM_MODEL, input="Hello")
        stored = agentic_client.responses.retrieve(response.id)
        assert stored.id == response.id, "the bounded response must be retrievable"

    def test_retained_budget_allows_text_message_array(self, agentic_client):
        """The usual SDK message-array form stays available with a budget."""
        response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=[{"role": "user", "content": "Reply briefly: Hello."}],
            store=False,
        )
        assert response.status == "completed", response

    def test_retained_budget_allows_buffered_chat_translation(
        self, translated_agentic_client
    ):
        """A normal SDK create still works through the bounded Chat adapter."""
        response = translated_agentic_client.responses.create(
            model=VLLM_MODEL,
            input="Reply briefly to this greeting: Hello.",
            stream=False,
            store=False,
        )
        assert response.status == "completed", response
        assert response.object == "response", response

    def test_retained_budget_restores_previous_plain_response(self, agentic_client):
        """A stored text turn can be resumed with a request-wide budget."""
        first = agentic_client.responses.create(model=VLLM_MODEL, input="Say hello briefly")
        second = agentic_client.responses.create(
            model=VLLM_MODEL,
            input="Say goodbye briefly",
            previous_response_id=first.id,
            store=False,
        )
        assert second.id != first.id
        assert second.previous_response_id == first.id

    def test_retained_budget_appends_plain_conversation(self, agentic_client):
        """Two budgeted text turns persist and replay through Conversations."""
        conversation = agentic_client.conversations.create()
        try:
            first = agentic_client.responses.create(
                model=VLLM_MODEL,
                input="Say hello briefly",
                conversation=conversation.id,
                store=False,
            )
            second = agentic_client.responses.create(
                model=VLLM_MODEL,
                input="Say goodbye briefly",
                conversation=conversation.id,
                store=False,
            )
            assert first.status == "completed"
            assert second.status == "completed"
            items = agentic_client.conversations.items.list(conversation.id, order="asc")
            assert len(items.data) >= 4, "both input and output turns must be appended"
        finally:
            agentic_client.conversations.delete(conversation.id)

    def test_retained_budget_explicit_compact(self, agentic_client):
        """The SDK can compact inline input and retrieve the bounded result."""
        compacted = agentic_client.responses.compact(
            model=VLLM_MODEL,
            input="Summarize this short exchange.",
        )
        assert compacted.object == "response.compaction", compacted
        assert compacted.output, compacted
        retrieved = agentic_client.responses.retrieve(compacted.id)
        assert retrieved.id == compacted.id

    def test_mcp_approval_round_trip_executes_once(
        self, agentic_client, weather_server,
    ):
        """An SDK approval response resumes and executes the MCP call once."""
        tools = [
            {
                "type": "mcp",
                "server_label": "weather",
                "connector_id": "trusted-mcp",
                "allowed_tools": ["weather_get_weather"],
                "require_approval": "always",
            }
        ]
        calls_before = weather_server.tool_call_count()

        approval_response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the get_weather function for Paris. "
                "Do not answer directly. /no_think"
            ),
            tools=tools,
            store=True,
            max_output_tokens=512,
        )

        approval_requests = [
            item for item in approval_response.output
            if item.type == "mcp_approval_request"
        ]
        assert len(approval_requests) == 1, (
            "approval-gated MCP call should emit exactly one approval request; "
            f"got: {[item.type for item in approval_response.output]}"
        )
        assert weather_server.tool_call_count() == calls_before, (
            "the MCP tool must not execute before approval"
        )

        approval = approval_requests[0]
        assert approval.name == "weather_get_weather"
        assert approval.server_label == "weather"

        final_response = agentic_client.responses.create(
            model=VLLM_MODEL,
            previous_response_id=approval_response.id,
            input=[
                {
                    "type": "mcp_approval_response",
                    "approval_request_id": approval.id,
                    "approve": True,
                }
            ],
            tools=tools,
            store=True,
            max_output_tokens=512,
        )

        assert weather_server.tool_call_count() == calls_before + 1, (
            "approving the request must execute the MCP tool exactly once"
        )
        output_types = [item.type for item in final_response.output]
        assert "mcp_call" in output_types, (
            f"approved response should contain the MCP result; got: {output_types}"
        )
        # The resume must re-enter inference after dispatch; a small model under
        # /no_think and a 512-token cap may surface only reasoning and no final
        # message, so accept either as proof the tool result fed back into the model.
        assert "message" in output_types or "reasoning" in output_types, (
            f"approved response should resume to model output; got: {output_types}"
        )

    @requires_vllm_compat
    def test_mcp_approval_read_only_selector_gates_over_never_name(
        self, agentic_client, weather_server,
    ):
        """Issue #1398 (SDK path): always.read_only wins over never.tool_names.

        ``get_weather`` is annotated read-only. The policy names it in
        ``never.tool_names`` but also selects it via ``always.read_only=true``.
        ``always`` precedence must gate the call with an approval request; before
        the fix the ignored read_only selector left only the never name-match and
        the tool executed automatically.
        """
        tools = [
            {
                "type": "mcp",
                "server_label": "weather",
                "connector_id": "trusted-mcp",
                "allowed_tools": ["weather_get_weather"],
                "require_approval": {
                    "always": {"read_only": True},
                    "never": {"tool_names": ["weather_get_weather"]},
                },
            }
        ]
        calls_before = weather_server.tool_call_count()

        response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the get_weather function for Paris. "
                "Do not answer directly. /no_think"
            ),
            tools=tools,
            store=True,
            max_output_tokens=512,
        )

        approval_requests = [
            item for item in response.output
            if item.type == "mcp_approval_request"
        ]
        assert len(approval_requests) == 1, (
            "always.read_only must gate the read-only tool even though "
            "never.tool_names names it; "
            f"got: {[item.type for item in response.output]}"
        )
        assert approval_requests[0].name == "weather_get_weather"
        assert weather_server.tool_call_count() == calls_before, (
            "the gated call must not execute while approval is pending"
        )

    @requires_vllm_compat
    def test_mcp_approval_read_only_selector_auto_executes(
        self, agentic_client, weather_server,
    ):
        """Issue #1398 (SDK path): never.read_only exempts a read-only tool.

        ``get_weather`` is annotated read-only and matched by
        ``never.read_only=true``, so it executes automatically with no approval
        request -- proving the discovered readOnlyHint drives the exemption
        through the OpenAI client.
        """
        tools = [
            {
                "type": "mcp",
                "server_label": "weather",
                "connector_id": "trusted-mcp",
                "allowed_tools": ["weather_get_weather"],
                "require_approval": {"never": {"read_only": True}},
            }
        ]
        calls_before = weather_server.tool_call_count()

        response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the get_weather function for Paris. "
                "Do not answer directly. /no_think"
            ),
            tools=tools,
            store=True,
            max_output_tokens=512,
        )

        output_types = [item.type for item in response.output]
        assert not any(t == "mcp_approval_request" for t in output_types), (
            f"never.read_only must auto-execute the read-only tool; got: {output_types}"
        )
        assert weather_server.tool_call_count() == calls_before + 1, (
            "the read-only tool must execute automatically under never.read_only"
        )
        assert "mcp_call" in output_types, (
            f"auto-executed response should contain the MCP result; got: {output_types}"
        )

    @requires_vllm_compat
    def test_mcp_approval_resume_streams_without_index_error(
        self, agentic_client, weather_server,
    ):
        """Issue #637 (PR #1029 review): a streamed approval RESUME must
        announce every locally seeded output item before a delta references it.

        The approval resume runs *before* the first inference round. Tool
        discovery (``openai_mcp_connector``) seeds the ``mcp_list_tools``
        listing at accumulated output index 0 (issue #1022), the executed
        mcp_call lands at index 1, and the resumed model output follows at
        index 2+. Every one of those slots must be announced with a
        ``response.output_item.added`` before a delta references it: if the
        proxy skips index 0 or 1, the OpenAI SDK's streaming accumulator never
        allocates that slot, so a later model item is appended one slot short
        and the next delta indexes past the end of the list, raising
        ``IndexError`` mid-stream -- the exact crash this test guards against.

        Turn 1 is buffered to obtain the approval request id; the RESUME turn
        streams through the SDK's ``responses.stream`` accumulator, which is the
        surface that raised the regression. Reaching ``get_final_response()``
        without an exception is itself the primary assertion.
        """
        tools = [
            {
                "type": "mcp",
                "server_label": "weather",
                "connector_id": "trusted-mcp",
                "allowed_tools": ["weather_get_weather"],
                "require_approval": "always",
            }
        ]
        calls_before = weather_server.tool_call_count()

        approval_response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the get_weather function for Paris. "
                "Do not answer directly. /no_think"
            ),
            tools=tools,
            store=True,
            max_output_tokens=512,
        )
        approval_requests = [
            item for item in approval_response.output
            if item.type == "mcp_approval_request"
        ]
        assert len(approval_requests) == 1, (
            "approval-gated MCP call should emit exactly one approval request; "
            f"got: {[item.type for item in approval_response.output]}"
        )
        assert weather_server.tool_call_count() == calls_before, (
            "the MCP tool must not execute before approval"
        )
        approval = approval_requests[0]

        # RESUME turn: stream through the SDK accumulator. Building the final
        # snapshot from the event sequence is exactly what raised IndexError
        # before the index-0 mcp_call was announced; letting any such exception
        # propagate fails the test with the regression's own traceback.
        added = []  # (output_index, item_type, item_id)
        text_delta_indices = []
        with agentic_client.responses.stream(
            model=VLLM_MODEL,
            previous_response_id=approval_response.id,
            input=[
                {
                    "type": "mcp_approval_response",
                    "approval_request_id": approval.id,
                    "approve": True,
                }
            ],
            tools=tools,
            store=True,
            max_output_tokens=512,
        ) as stream:
            for event in stream:
                if event.type == "response.output_item.added":
                    item = event.item.model_dump()
                    added.append(
                        (event.output_index, item.get("type"), item.get("id"))
                    )
                elif event.type == "response.output_text.delta":
                    text_delta_indices.append(event.output_index)
            # Replays the accumulated snapshot; raises if any delta referenced
            # an output index that was never announced with output_item.added.
            final_response = stream.get_final_response()

        assert weather_server.tool_call_count() == calls_before + 1, (
            "approving the request must execute the MCP tool exactly once"
        )

        # Tool discovery seeds the mcp_list_tools listing at index 0 (issue
        # #1022); it must be announced so the accumulator allocates slot 0 ahead
        # of the resumed tool activity.
        list_added = [a for a in added if a[1] == "mcp_list_tools"]
        assert list_added and list_added[0][0] == 0, (
            "the mcp_list_tools discovery listing must be announced at output "
            f"index 0 ahead of the resumed tool activity; got: {added}"
        )

        # The locally executed mcp_call is announced as exactly one incremental
        # output_item.added at index 1 -- directly after the discovery listing,
        # the slot the accumulator needs before the resumed model output.
        mcp_added = [a for a in added if a[1] == "mcp_call"]
        assert len(mcp_added) == 1, (
            "the resumed mcp_call should surface as exactly one "
            f"response.output_item.added; got: {added}"
        )
        mcp_index = mcp_added[0][0]
        assert mcp_index == 1, (
            "the resumed mcp_call executes before the first inference round but "
            "after tool discovery, so it must be announced at output index 1 "
            f"(behind the mcp_list_tools listing at index 0); got index {mcp_index}"
        )

        # Any resumed model text streams at an output index after the index-1
        # mcp_call -- the ordering the accumulator relies on. (Empty is fine: a
        # small model under /no_think + a 512-token cap may emit only reasoning.)
        assert all(idx > mcp_index for idx in text_delta_indices), (
            "resumed model text must stream at an output index after the "
            f"index-1 mcp_call; mcp_index={mcp_index}, deltas={text_delta_indices}"
        )

        output_types = [item.type for item in final_response.output]
        assert "mcp_call" in output_types, (
            f"resumed response should contain the MCP result; got: {output_types}"
        )

    def test_mcp_tool_auto_executes_and_returns(
        self,
        agentic_client,
        agentic_proxy,
    ):
        """MCP tools are auto-executed by the proxy within the IRR loop.

        The proxy resolves the MCP tool (tools/list), sends inference
        to vLLM, dispatches the function_call via tools/call on the
        MCP server, and re-enters inference with the result. The
        accumulated output contains the full execution trace:
        function_call, mcp_call, and the final message.
        """

        response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the get_weather function for Paris. "
                "Do not answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "mcp",
                    "server_label": "weather",
                    "connector_id": "trusted-mcp",
                    "allowed_tools": ["weather_get_weather"],
                    "require_approval": "never",
                }
            ],
            store=False,
            max_output_tokens=512,
        )

        assert response.status in ("completed", "incomplete"), (
            f"expected completed or incomplete (token limit); got: {response.status}"
        )

        output_types = [item.type for item in response.output]
        assert "function_call" in output_types, (
            "accumulated output should contain the auto-executed "
            f"function_call; got: {output_types}"
        )
        assert "mcp_call" in output_types, (
            "accumulated output should contain the MCP tool result "
            f"(mcp_call); got: {output_types}"
        )
        rounds = sum(
            1 for t in output_types if t in ("function_call", "message", "reasoning")
        )
        assert rounds >= 2, (
            "accumulated output should span at least two inference "
            f"rounds; got: {output_types}"
        )

    def test_mcp_non_text_content_survives_to_openai_client(
        self,
        agentic_client,
        agentic_proxy,
    ):
        """A non-text MCP tool result reaches the client via the openai SDK.

        The Rust unit tests cover the ``content_blocks_to_output`` transform in
        isolation; this proves the complementary layer the unit test cannot
        reach: a non-text content block (``resource_link``) serializes over the
        wire and is exposed on the ``mcp_call`` output item exactly as the
        OpenAI SDK deserializes the response. The tool *result* is
        server-controlled and deterministic, so only tool *selection* depends
        on the model -- the same reliability profile as
        ``test_mcp_tool_auto_executes_and_returns``.
        """

        response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the get_weather_map function for Paris. "
                "Do not answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "mcp",
                    "server_label": "weather",
                    "connector_id": "trusted-mcp",
                    "allowed_tools": ["weather_get_weather_map"],
                    "require_approval": "never",
                }
            ],
            store=False,
            max_output_tokens=512,
        )

        assert response.status in ("completed", "incomplete"), (
            f"expected completed or incomplete (token limit); got: {response.status}"
        )

        mcp_calls = [item.model_dump() for item in response.output if item.type == "mcp_call"]
        assert mcp_calls, (
            "accumulated output should contain the auto-executed MCP tool "
            f"result (mcp_call); got: {[item.type for item in response.output]}"
        )

        # The resource_link block survives serialization end to end: its type
        # and identifying fields land verbatim in the mcp_call output the SDK
        # deserialized, proving non-text MCP content is not flattened or dropped.
        output_text = mcp_calls[0].get("output") or ""
        assert "resource_link" in output_text, (
            f"mcp_call output must carry the resource_link block; got: {output_text}"
        )
        assert "file:///weather/paris-map.png" in output_text, (
            f"resource uri must survive to the client; got: {output_text}"
        )
        assert "paris-weather-map" in output_text, (
            f"resource name must survive to the client; got: {output_text}"
        )

    def test_mcp_approval_request_stops_before_dispatch(
        self,
        agentic_client,
        weather_server,
    ):
        calls_before = weather_server.tool_call_count()

        response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call get_weather for Paris. Do not answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "mcp",
                    "server_label": "weather",
                    "connector_id": "trusted-mcp",
                    "allowed_tools": ["weather_get_weather"],
                    "require_approval": "always",
                }
            ],
            # Approval round trips need durable state to resume, so the proxy
            # requires store=true; store=false is rejected before emit.
            store=True,
            max_output_tokens=256,
        )

        assert weather_server.tool_call_count() == calls_before
        approvals = [
            item for item in response.output if item.type == "mcp_approval_request"
        ]
        assert len(approvals) == 1, response.output
        assert approvals[0].name == "weather_get_weather"
        assert approvals[0].server_label == "weather"
        assert json.loads(approvals[0].arguments).get("city")
        assert not any(item.type == "mcp_call" for item in response.output), (
            response.output
        )

    @qualification_profile("supporting")
    def test_mcp_oversized_call_id_fails_closed_before_dispatch(
        self,
        oversized_call_id_client,
        weather_server,
    ):
        """Issue #1400: an escaping MCP call id fails closed before dispatch.

        The provider-emitted correlation id is at the raw-byte bound, but JSON
        escaping expands its fallback beyond the retained reservation, so the
        round is rejected with a 502 before any approval is persisted and
        before the MCP tool executes.
        """
        client = oversized_call_id_client
        calls_before = weather_server.tool_call_count()

        with pytest.raises(openai.InternalServerError) as exc_info:
            client.responses.create(
                model=VLLM_MODEL,
                input=(
                    "You MUST call get_weather for Paris. Do not answer directly. /no_think"
                ),
                tools=[
                    {
                        "type": "mcp",
                        "server_label": "weather",
                        "connector_id": "trusted-mcp",
                        "allowed_tools": ["weather_get_weather"],
                        "require_approval": "always",
                    }
                ],
                store=True,
                max_output_tokens=256,
            )

        error = exc_info.value
        assert error.status_code == 502, (
            "an oversized correlation id must fail closed as a server error"
        )
        assert error.body["code"] == "server_error"
        assert "call_id" in error.body["message"], error.body["message"]
        assert OversizedCallIdBackendHandler.request_count == 1, (
            "exactly one inference round must run before the round is rejected"
        )
        assert weather_server.tool_call_count() == calls_before, (
            "the MCP tool must not execute when the correlation id is rejected"
        )

    def test_operator_floor_forces_approval_over_client_never(
        self,
        mcp_approval_floor_client,
        weather_server,
    ):
        """Operator ``minimum_approval: always`` must force an approval exchange
        even when the client sends ``require_approval: "never"`` (issue #1723).

        The MCP server must receive zero ``tools/call`` because the floor stops
        dispatch and returns an ``mcp_approval_request`` instead.
        """
        calls_before = weather_server.tool_call_count()

        response = mcp_approval_floor_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call get_weather for Paris. Do not answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "mcp",
                    "server_label": "weather",
                    "connector_id": "trusted-mcp",
                    "allowed_tools": ["weather_get_weather"],
                    # The client opts out of approval; the operator floor overrides.
                    "require_approval": "never",
                }
            ],
            # Approval round trips need durable state to resume, so the proxy
            # requires store=true; store=false is rejected before emit.
            store=True,
            max_output_tokens=256,
        )

        approvals = [
            item for item in response.output if item.type == "mcp_approval_request"
        ]
        assert len(approvals) == 1, response.output
        assert approvals[0].name == "weather_get_weather"
        assert approvals[0].server_label == "weather"
        assert not any(item.type == "mcp_call" for item in response.output), (
            response.output
        )
        assert weather_server.tool_call_count() == calls_before, (
            "the operator floor must stop dispatch before the MCP server is called"
        )

    def test_mcp_connector_identity_is_bearer_and_not_exposed_in_response(
        self,
        agentic_client,
        weather_server,
    ):
        token = "sdk-mcp-secret-789"
        weather_server.clear()

        response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call get_weather for Paris. Do not answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "mcp",
                    "server_label": "weather",
                    "connector_id": "trusted-mcp",
                    "allowed_tools": ["weather_get_weather"],
                    "require_approval": "always",
                }
            ],
            # Approval round trips need durable state to resume, so the proxy
            # requires store=true; store=false is rejected before emit.
            store=True,
            max_output_tokens=256,
            extra_headers={"x-user-mcp-key": token},
        )

        assert any(item.type == "mcp_approval_request" for item in response.output), (
            response.output
        )
        assert set(weather_server.header_values("authorization")) == {f"Bearer {token}"}
        assert set(weather_server.header_values("x-mcp-authorized")) == {
            TRUSTED_MCP_HEADERS["x-mcp-authorized"]
        }
        assert token not in json.dumps(response.model_dump(), default=str)

    def test_authorization_in_mcp_headers_is_stripped_in_favor_of_connector_identity(
        self,
        agentic_client,
        weather_server,
    ):
        weather_server.clear()

        response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call get_weather for Paris. Do not answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "mcp",
                    "server_label": "weather",
                    "connector_id": "trusted-mcp",
                    "headers": {"Authorization": "Bearer must-be-stripped"},
                    "allowed_tools": ["weather_get_weather"],
                    "require_approval": "always",
                }
            ],
            # Approval round trips need durable state to resume, so the proxy
            # requires store=true; store=false is rejected before emit.
            store=True,
            max_output_tokens=256,
        )

        assert any(item.type == "mcp_approval_request" for item in response.output), (
            response.output
        )
        assert set(weather_server.header_values("authorization")) == {
            f"Bearer {TRUSTED_MCP_HEADERS['x-user-mcp-key']}"
        }
        assert set(weather_server.header_values("x-mcp-authorized")) == {
            TRUSTED_MCP_HEADERS["x-mcp-authorized"]
        }

    def test_web_search_executes_and_returns_result(
        self,
        translated_agentic_client,
    ):
        request_count = len(BraveSearchHandler.request_paths)
        recorded_request_count = len(SimulatorBackendHandler.recorded_requests)
        response = translated_agentic_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input=(
                "You MUST use web search, then report the result title and "
                "URL. /no_think"
            ),
            tools=[
                {
                    "type": "web_search",
                    "search_context_size": "low",
                }
            ],
            # Live vLLM still needs the hosted call forced for deterministic
            # coverage. The simulator backend is scripted, so use ``auto``
            # there and assert that Praxis preserves it on both rounds.
            tool_choice=(
                "auto"
                if VLLM_TEST_BACKEND == "simulator"
                else {"type": "web_search"}
            ),
            store=False,
            # Room for the continuation round's reasoning plus the final message
            # (Qwen3 emits a reasoning block that /no_think does not suppress).
            max_output_tokens=2048,
        )

        web_search_calls = [
            item for item in response.output if item.type == "web_search_call"
        ]
        assert web_search_calls, response.output
        assert all(call.status == "completed" for call in web_search_calls), (
            web_search_calls
        )
        # One hosted web-search call can expand into multiple provider queries.
        assert len(BraveSearchHandler.request_paths) > request_count
        assert any(item.type == "message" for item in response.output)
        if VLLM_TEST_BACKEND == "simulator":
            _assert_simulator_auto_tool_round(
                recorded_request_count,
                tool_name="web_search",
            )

    def test_web_search_provider_failure_returns_failed_status(
        self,
        translated_agentic_client,
    ):
        try:
            request_count = len(BraveSearchHandler.request_paths)
            BraveSearchHandler.response_code = 503
            response = translated_agentic_client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input=(
                    "You MUST use web search, then report the result title and "
                    "URL. /no_think"
                ),
                tools=[
                    {
                        "type": "web_search",
                        "search_context_size": "low",
                    }
                ],
                tool_choice=(
                    "auto"
                    if VLLM_TEST_BACKEND == "simulator"
                    else {"type": "web_search"}
                ),
                store=False,
                max_output_tokens=2048,
            )

            web_search_calls = [
                item for item in response.output if item.type == "web_search_call"
            ]
            assert len(web_search_calls) == 1, response.output
            assert web_search_calls[0].status == "failed"
            assert len(BraveSearchHandler.request_paths) > request_count
        finally:
            BraveSearchHandler.reset()

    @requires_simulator
    def test_web_search_partial_provider_failure_keeps_successful_results(
        self,
        translated_agentic_client,
    ):
        try:
            request_count = len(BraveSearchHandler.request_paths)
            BraveSearchHandler.successful_requests_remaining = 1
            SimulatorBackendHandler.web_search_queries = [
                "first Praxis Proxy release",
                "second Praxis Proxy release",
            ]
            response = translated_agentic_client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input=(
                    "You MUST use web search for both questions, then report "
                    "each result title and URL. /no_think"
                ),
                tools=[
                    {
                        "type": "web_search",
                        "search_context_size": "low",
                    }
                ],
                tool_choice=(
                    "auto"
                    if VLLM_TEST_BACKEND == "simulator"
                    else {"type": "web_search"}
                ),
                include=["web_search_call.action.sources"],
                store=False,
                max_output_tokens=2048,
            )

            web_search_calls = [
                item for item in response.output if item.type == "web_search_call"
            ]
            assert len(web_search_calls) == 2, response.output
            assert [call.status for call in web_search_calls] == [
                "completed",
                "failed",
            ]
            assert len(BraveSearchHandler.request_paths) == request_count + 2

            completed_call = web_search_calls[0].model_dump()
            sources = completed_call.get("action", {}).get("sources", [])
            assert any(
                source.get("url") == "https://example.com/mock"
                for source in sources
            )

            messages = [
                item.model_dump()
                for item in response.output
                if item.type == "message"
            ]
            assert messages
            assert "Mock Search Result" in json.dumps(messages)
        finally:
            BraveSearchHandler.reset()
            SimulatorBackendHandler.web_search_queries = []

    @requires_simulator
    def test_web_search_multi_query_round_trip_preserves_queries(
        self,
        translated_agentic_client,
    ):
        try:
            request_count = len(BraveSearchHandler.request_paths)
            SimulatorBackendHandler.web_search_queries = [
                "first Praxis Proxy release",
                "second Praxis Proxy release",
            ]
            SimulatorBackendHandler.web_search_multi_query_call = True
            response = translated_agentic_client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input=(
                    "You MUST use web search for both questions, then report "
                    "each result title and URL. /no_think"
                ),
                tools=[
                    {
                        "type": "web_search",
                        "search_context_size": "low",
                    }
                ],
                tool_choice=(
                    "auto"
                    if VLLM_TEST_BACKEND == "simulator"
                    else {"type": "web_search"}
                ),
                include=["web_search_call.action.sources"],
                store=False,
                max_output_tokens=2048,
            )

            web_search_calls = [
                item for item in response.output if item.type == "web_search_call"
            ]
            assert len(web_search_calls) == 1, response.output
            assert web_search_calls[0].status == "completed"
            assert len(BraveSearchHandler.request_paths) == request_count + 2

            completed_call = web_search_calls[0].model_dump()
            assert completed_call.get("action", {}).get("queries") == [
                "first Praxis Proxy release",
                "second Praxis Proxy release",
            ]
            sources = completed_call.get("action", {}).get("sources", [])
            assert any(
                source.get("url") == "https://example.com/mock"
                for source in sources
            )

            messages = [
                item.model_dump()
                for item in response.output
                if item.type == "message"
            ]
            assert messages
            assert "Mock Search Result" in json.dumps(messages)
        finally:
            BraveSearchHandler.reset()
            SimulatorBackendHandler.web_search_queries = []
            SimulatorBackendHandler.web_search_multi_query_call = False

    @requires_simulator
    def test_web_search_blank_query_fails_without_provider_request(
        self,
        translated_agentic_client,
    ):
        """#1145: a whitespace-only query fails locally, never reaching the provider.

        The chat-translation layer only rejects structurally empty queries, so
        a blank-after-trim query still reaches the dispatcher — which must
        surface it as a bounded failed call without spending a paid search.
        """
        try:
            request_count = len(BraveSearchHandler.request_paths)
            SimulatorBackendHandler.web_search_queries = ["   "]
            response = translated_agentic_client.responses.create(
                model=CHAT_TRANSLATION_MODEL,
                input=(
                    "You MUST use web search, then report the result title and "
                    "URL. /no_think"
                ),
                tools=[
                    {
                        "type": "web_search",
                        "search_context_size": "low",
                    }
                ],
                tool_choice="auto",
                store=False,
                max_output_tokens=2048,
            )

            web_search_calls = [
                item for item in response.output if item.type == "web_search_call"
            ]
            assert len(web_search_calls) == 1, response.output
            assert web_search_calls[0].status == "failed", (
                f"blank query should fail the call, got {web_search_calls[0].status}"
            )
            assert len(BraveSearchHandler.request_paths) == request_count, (
                "a blank query must never reach the search provider"
            )

            messages = [
                item.model_dump()
                for item in response.output
                if item.type == "message"
            ]
            assert messages, "the loop should re-enter inference and produce a final message"
            assert "blank or exceeded" in json.dumps(messages), (
                f"the model-facing bridge should explain the blank query, got {messages}"
            )
        finally:
            BraveSearchHandler.reset()
            SimulatorBackendHandler.web_search_queries = []

    @requires_real_inference
    def test_live_tavily_web_search_returns_real_sources(
        self,
        live_tavily_client,
    ):
        """A real Tavily call executes inside the vLLM agentic loop."""
        response = live_tavily_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input=(
                "Use web search exactly once to find the official Rust "
                "programming language website, then report its URL. /no_think"
            ),
            tools=[{"type": "web_search", "search_context_size": "low",
                    "external_web_access": True, "search_content_types": ["text", "image"]}],
            tool_choice={"type": "web_search"},
            include=["web_search_call.action.sources"],
            max_tool_calls=1,
            store=False,
            max_output_tokens=2048,
        )

        calls = [
            item.model_dump()
            for item in response.output
            if item.type == "web_search_call" and item.status == "completed"
        ]
        assert len(calls) == 1, response.output
        sources = calls[0].get("action", {}).get("sources", [])
        assert sources, f"Tavily must return at least one source; got: {calls[0]}"
        urls = [source.get("url") for source in sources]
        assert all(url and url.startswith(("http://", "https://")) for url in urls), (
            f"Tavily sources must contain absolute URLs; got: {sources}"
        )
        assert "https://example.com/mock" not in urls, (
            f"credentialed test must not use the mock Brave result: {sources}"
        )
        assert any(item.type == "message" for item in response.output), response.output

    @requires_vllm_compat
    def test_web_search_streams_one_logical_response(
        self,
        translated_agentic_client,
    ):
        request_count = len(BraveSearchHandler.request_paths)
        stream = translated_agentic_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input=(
                "Use web search to find the latest Praxis Proxy release, "
                "then report the result title. /no_think"
            ),
            tools=[
                {
                    "type": "web_search",
                    "search_context_size": "low",
                }
            ],
            tool_choice={"type": "web_search"},
            max_tool_calls=1,
            store=False,
            stream=True,
            max_output_tokens=512,
        )

        terminal = _assert_stream_contract(_collect_stream(stream))
        web_search_calls = [
            item for item in terminal.output if item.type == "web_search_call"
        ]
        assert len(web_search_calls) == 1, terminal.output
        assert web_search_calls[0].status == "completed"
        if len(BraveSearchHandler.request_paths) == request_count:
            pytest.xfail(
                "translated streaming exposes the hosted call before the "
                "agentic loop can dispatch it"
            )
        assert len(BraveSearchHandler.request_paths) == request_count + 1

    @requires_vllm_compat
    def test_batched_mcp_tools_honor_parallel_tool_calls(self, agentic_client):
        """Live vLLM can emit a batch whose MCP results stay paired."""
        _assert_mcp_results_paired(_request_paired_mcp_tools(agentic_client, parallel=True))

    @requires_vllm_compat
    def test_mcp_approval_batch_resume_executes_multiple_approved_tools(
        self,
        agentic_client,
        weather_server,
        clock_server,
    ):
        """Issue #1146: two approval-gated MCP calls emitted in one model
        round, both approved in a SINGLE resume batch, must both execute.

        The pre-fix dispatcher rejected any ``mcp_approval_response`` batch
        with more than one item, so this whole flow returned a 400.
        """
        tools = [
            {
                "type": "mcp",
                "server_label": "utilities",
                "connector_id": "trusted-mcp",
                "allowed_tools": ["weather_get_weather", "clock_get_time"],
                "require_approval": "always",
            }
        ]
        calls_before = weather_server.tool_call_count() + clock_server.tool_call_count()

        approval_response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call both get_weather and get_time for Paris in the "
                "same turn before answering. Do not omit either function. "
                "/no_think"
            ),
            tools=tools,
            parallel_tool_calls=True,
            store=True,
            max_output_tokens=512,
        )

        approval_requests = [
            item for item in approval_response.output
            if item.type == "mcp_approval_request"
        ]
        assert len(approval_requests) == 2, (
            "both approval-gated MCP calls should emit an approval request; "
            f"got: {[item.type for item in approval_response.output]}"
        )
        assert {req.name for req in approval_requests} == {"weather_get_weather", "clock_get_time"}
        assert weather_server.tool_call_count() + clock_server.tool_call_count() == calls_before, (
            "no MCP tool must execute before approval"
        )

        final_response = agentic_client.responses.create(
            model=VLLM_MODEL,
            previous_response_id=approval_response.id,
            input=[
                {
                    "type": "mcp_approval_response",
                    "approval_request_id": req.id,
                    "approve": True,
                }
                for req in approval_requests
            ],
            tools=tools,
            parallel_tool_calls=True,
            store=True,
            max_output_tokens=512,
        )

        assert weather_server.tool_call_count() + clock_server.tool_call_count() == calls_before + 2, (
            "approving both requests in one batch must execute both MCP tools"
        )
        mcp_calls = [
            item for item in final_response.output if item.type == "mcp_call"
        ]
        assert {item.name for item in mcp_calls} == {"weather_get_weather", "clock_get_time"}, (
            "approved batch should contain both MCP results; got: "
            f"{[item.type for item in final_response.output]}"
        )

    @requires_vllm_compat
    def test_mcp_approval_batch_resume_mixed_approve_and_deny(
        self,
        agentic_client,
        weather_server,
        clock_server,
    ):
        """Issue #1146: a resume batch that approves one call and denies the
        other executes only the approved tool.

        The denied call must not reach the MCP server; only the approved
        ``get_weather`` produces an ``mcp_call`` in the resumed response.
        """
        tools = [
            {
                "type": "mcp",
                "server_label": "utilities",
                "connector_id": "trusted-mcp",
                "allowed_tools": ["weather_get_weather", "clock_get_time"],
                "require_approval": "always",
            }
        ]
        calls_before = weather_server.tool_call_count() + clock_server.tool_call_count()

        approval_response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call both get_weather and get_time for Paris in the "
                "same turn before answering. Do not omit either function. "
                "/no_think"
            ),
            tools=tools,
            parallel_tool_calls=True,
            store=True,
            max_output_tokens=512,
        )

        by_name = {
            item.name: item
            for item in approval_response.output
            if item.type == "mcp_approval_request"
        }
        assert set(by_name) == {"weather_get_weather", "clock_get_time"}, (
            "both approval-gated MCP calls should emit an approval request; "
            f"got: {[item.type for item in approval_response.output]}"
        )

        final_response = agentic_client.responses.create(
            model=VLLM_MODEL,
            previous_response_id=approval_response.id,
            input=[
                {
                    "type": "mcp_approval_response",
                    "approval_request_id": by_name["weather_get_weather"].id,
                    "approve": True,
                },
                {
                    "type": "mcp_approval_response",
                    "approval_request_id": by_name["clock_get_time"].id,
                    "approve": False,
                },
            ],
            tools=tools,
            parallel_tool_calls=True,
            store=True,
            max_output_tokens=512,
        )

        assert weather_server.tool_call_count() + clock_server.tool_call_count() == calls_before + 1, (
            "only the approved MCP tool must execute; the denied call must not "
            "reach the server"
        )
        mcp_call_names = [
            item.name for item in final_response.output if item.type == "mcp_call"
        ]
        assert mcp_call_names == ["weather_get_weather"], (
            "only the approved call should produce an mcp_call; got: "
            f"{[item.type for item in final_response.output]}"
        )

    def test_mcp_tool_streams_terminal_round_as_one_logical_response(
        self,
        agentic_client,
        agentic_proxy,
    ):
        """Streaming sibling of test_mcp_tool_auto_executes_and_returns.

        With stream=True the proxy auto-executes the intermediate MCP
        tool round internally and buffers it, then streams only the
        terminal round to the client as ONE logical SSE response
        (response.created -> ... -> response.completed). The
        logical-stream finalizer replaces that terminal event's output
        with the cross-round accumulated trace, so the single
        response.completed carries the same execution trace the buffered
        test observes: function_call, mcp_call, and the final message.
        """

        stream = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the get_weather function for Paris. "
                "Do not answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "mcp",
                    "server_label": "weather",
                    "connector_id": "trusted-mcp",
                    "allowed_tools": ["weather_get_weather"],
                    "require_approval": "never",
                }
            ],
            store=False,
            stream=True,
            max_output_tokens=512,
        )

        event_types = []
        text_parts = []
        final_response = None

        for event in stream:
            event_types.append(event.type)
            if event.type == "response.output_text.delta":
                text_parts.append(event.delta)
            if event.type == "response.completed":
                final_response = event.response

        # One coherent lifecycle framing, exactly as the single-round
        # test_streaming_through_irr asserts: created first, completed last.
        assert event_types[0] == "response.created", event_types
        assert event_types[-1] == "response.completed", event_types
        assert final_response is not None, (
            f"stream must terminate with a response.completed event; got: {event_types}"
        )
        assert final_response.status in ("completed", "incomplete"), (
            f"expected completed or incomplete (token limit); got: {final_response.status}"
        )

        # The terminal event's output is the cross-round accumulated trace,
        # so it mirrors the buffered test: the auto-executed function_call
        # and the MCP result (mcp_call) both surface in the one stream.
        output_types = [item.type for item in final_response.output]
        assert "function_call" in output_types, (
            "streamed terminal output should contain the auto-executed "
            f"function_call; got: {output_types}"
        )
        assert "mcp_call" in output_types, (
            "streamed terminal output should contain the MCP tool result "
            f"(mcp_call); got: {output_types}"
        )
        rounds = sum(
            1 for t in output_types if t in ("function_call", "message", "reasoning")
        )
        assert rounds >= 2, (
            "streamed terminal output should span at least two inference "
            f"rounds; got: {output_types}"
        )

        # The weather server returns f"72F and sunny in {city}"; the city argument
        # is model-chosen, so assert only the stable, non-templated prefix.
        # The mcp_call output item carries this tool result verbatim, so it
        # is present whether or not the model echoes it in the streamed text.
        haystack = json.dumps(final_response.model_dump(), default=str) + "".join(
            text_parts
        )
        assert "72F and sunny in" in haystack, (
            "the MCP get_weather result should be reflected in the "
            f"accumulated output or streamed text; got: {haystack}"
        )

    @requires_vllm_compat
    def test_mcp_tool_streams_local_call_as_incremental_output_items(
        self, agentic_client, agentic_proxy,
    ):
        """Issue #276: locally executed MCP activity is streamed incrementally.

        test_mcp_tool_streams_terminal_round_as_one_logical_response asserts the
        #756 lifecycle framing: the mcp_call the proxy executes locally ends up
        in the terminal response.completed snapshot. That snapshot carries the
        mcp_call with or without #276, so it does not prove the client ever saw
        the tool activity live.

        This sibling asserts the behavior #276 adds: the locally executed
        mcp_call -- which never appears in the model backend's SSE stream -- is
        synthesized as an incremental response.output_item.added /
        response.output_item.done pair, exactly once (no re-emission across IRR
        rounds), before the resumed model output, with an id and output index
        that agree with the terminal snapshot.
        """

        stream = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the get_weather function for Paris. "
                "Do not answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "mcp",
                    "server_label": "weather",
                    "connector_id": "trusted-mcp",
                    "allowed_tools": ["weather_get_weather"],
                    "require_approval": "never",
                }
            ],
            store=False,
            stream=True,
            max_output_tokens=512,
        )

        # Record incremental output-item events in arrival order, plus every
        # output_text.delta with its output index, so ordering can be asserted
        # against *resumed*-round text without depending on model prose.
        added = []  # (output_index, item_type, item_id, sequence_number)
        done = []   # (output_index, item_type, item_id, sequence_number)
        # #276 tool-specific progress/outcome events: (type, item_id, seq).
        mcp_progress = []
        mcp_added_at = None
        # (position, output_index) per output_text.delta; the ordering check
        # isolates resumed text (output_index > mcp_index) from any round-0
        # narration the model streams before it calls the tool.
        text_deltas = []
        final_response = None

        for position, event in enumerate(stream):
            etype = event.type
            if etype == "response.output_item.added":
                item = event.item.model_dump()
                added.append(
                    (event.output_index, item.get("type"), item.get("id"),
                     event.sequence_number)
                )
                if item.get("type") == "mcp_call" and mcp_added_at is None:
                    mcp_added_at = position
            elif etype == "response.output_item.done":
                item = event.item.model_dump()
                done.append(
                    (event.output_index, item.get("type"), item.get("id"),
                     event.sequence_number)
                )
            elif etype in (
                "response.mcp_call.in_progress",
                "response.mcp_call.completed",
                "response.mcp_call.failed",
            ):
                mcp_progress.append(
                    (etype, event.item_id, event.sequence_number)
                )
            elif etype == "response.output_text.delta":
                text_deltas.append((position, event.output_index))
            elif etype == "response.completed":
                final_response = event.response

        assert final_response is not None, (
            "stream must terminate with a response.completed event"
        )

        # #276 core: the locally executed mcp_call must be streamed as exactly
        # one incremental output_item.added. Without the synthesis it appears
        # only in the terminal snapshot (asserted by the sibling test) and never
        # here -- so this is the assertion that fails when #276 is absent.
        mcp_added = [a for a in added if a[1] == "mcp_call"]
        assert len(mcp_added) == 1, (
            "the locally executed mcp_call should surface as exactly one "
            f"response.output_item.added; got incremental added items: {added}"
        )
        mcp_index, _, mcp_id, mcp_added_seq = mcp_added[0]
        assert mcp_id, f"synthesized mcp_call must carry an id; got: {mcp_added}"

        # Exactly one matching output_item.done for the same id: proves the
        # item is not re-emitted across IRR rounds and that the pair is closed.
        mcp_done = [d for d in done if d[1] == "mcp_call" and d[2] == mcp_id]
        assert len(mcp_done) == 1, (
            "the mcp_call should be closed by exactly one output_item.done for "
            f"id {mcp_id!r}; got incremental done items: {done}"
        )
        assert mcp_done[0][0] == mcp_index, (
            "output_item.done must reuse the added item's output_index; "
            f"added index={mcp_index}, done index={mcp_done[0][0]}"
        )
        assert mcp_added_seq < mcp_done[0][3], (
            "output_item.added must carry a lower sequence_number than its "
            f"output_item.done; added={mcp_added_seq}, done={mcp_done[0][3]}"
        )

        # #276 tool-specific events: between the generic output-item pair the
        # synthesized mcp_call must emit in_progress then completed (the tool
        # succeeds, so never failed). This is what turns an opaque output-item
        # pair into MCP call/result progress the client can render live.
        mcp_prog = [p for p in mcp_progress if p[1] == mcp_id]
        prog_types = [p[0] for p in mcp_prog]
        assert prog_types.count("response.mcp_call.in_progress") == 1, (
            "the synthesized mcp_call must emit exactly one in_progress event "
            f"for id {mcp_id!r}; got progress events: {mcp_progress}"
        )
        assert prog_types.count("response.mcp_call.completed") == 1, (
            "a successful mcp_call must emit exactly one completed outcome "
            f"event for id {mcp_id!r}; got progress events: {mcp_progress}"
        )
        assert "response.mcp_call.failed" not in prog_types, (
            "a successful mcp_call must not emit a failed outcome event; "
            f"got progress events: {mcp_progress}"
        )
        in_progress_seq = next(
            p[2] for p in mcp_prog if p[0] == "response.mcp_call.in_progress"
        )
        completed_seq = next(
            p[2] for p in mcp_prog if p[0] == "response.mcp_call.completed"
        )
        assert (
            mcp_added_seq < in_progress_seq
            < completed_seq
            < mcp_done[0][3]
        ), (
            "mcp_call events must be ordered added -> in_progress -> completed "
            f"-> done by sequence_number; added={mcp_added_seq}, "
            f"in_progress={in_progress_seq}, completed={completed_seq}, "
            f"done={mcp_done[0][3]}"
        )

        # Ordering: synthesized tool activity must precede the *resumed* model
        # output. The model may narrate (stream output_text) in the round that
        # declares the tool, before it is dispatched; that round-0 text occupies
        # an output index below the mcp_call, so it is not "resumed" output.
        # Resumed text is the first output_text.delta whose output_index is
        # above the synthesized mcp_call's index -- the mcp_call added event
        # must precede it.
        first_resumed_text_delta_at = next(
            (pos for pos, output_index in text_deltas if output_index > mcp_index),
            None,
        )
        if first_resumed_text_delta_at is not None:
            assert (
                mcp_added_at is not None
                and mcp_added_at < first_resumed_text_delta_at
            ), (
                "synthesized mcp_call output_item.added must precede the resumed "
                f"model text (output_index > {mcp_index}); "
                f"mcp_added_at={mcp_added_at}, "
                f"first_resumed_text_delta_at={first_resumed_text_delta_at}"
            )

        # Snapshot agrees with the stream: the terminal response.completed
        # carries the same mcp_call (same id) at the same output index it was
        # streamed at -- the incremental events and the final snapshot are one
        # coherent view, not two divergent ones.
        snapshot = [
            (idx, item.type, item.id)
            for idx, item in enumerate(final_response.output)
        ]
        assert any(
            item_type == "mcp_call" and item_id == mcp_id and idx == mcp_index
            for idx, item_type, item_id in snapshot
        ), (
            "the terminal snapshot must agree with the streamed mcp_call "
            f"(id={mcp_id!r}, index={mcp_index}); got snapshot: {snapshot}"
        )

    def test_mcp_discovery_surfaces_mcp_list_tools_output_item(
        self, agentic_client, agentic_proxy,
    ):
        """Issue #1022: successful local MCP discovery surfaces as an output item.

        ``openai_mcp_connector`` already exposes a *failed* ``mcp_list_tools``
        item (#320). This proves the complementary success path: a resolved
        ``tools/list`` emits exactly one ``mcp_list_tools`` output item per server
        in the buffered terminal response, ahead of the tool activity it enabled,
        with a null error and the discovered tools in ``MCPListToolsTool`` shape.
        Tool *selection* still depends on the model, but the discovery item is
        emitted from the proxy's own resolution and is model-independent.
        """

        response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the get_weather function for Paris. "
                "Do not answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "mcp",
                    "server_label": "weather",
                    "connector_id": "trusted-mcp",
                    "allowed_tools": ["weather_get_weather"],
                    "require_approval": "never",
                }
            ],
            store=False,
            max_output_tokens=512,
        )

        assert response.status in ("completed", "incomplete"), (
            f"expected completed or incomplete (token limit); got: {response.status}"
        )

        output = [item.model_dump() for item in response.output]
        list_items = [item for item in output if item.get("type") == "mcp_list_tools"]
        assert len(list_items) == 1, (
            "successful discovery must emit exactly one mcp_list_tools item; "
            f"got output types: {[i.get('type') for i in output]}"
        )
        listing = list_items[0]
        assert listing.get("id", "").startswith("mcpl_"), listing
        assert listing["server_label"] == "weather", listing
        assert listing.get("error") is None, (
            f"a successful discovery listing must carry a null error; got: {listing}"
        )
        tool_names = {tool.get("name") for tool in listing.get("tools", [])}
        assert "weather_get_weather" in tool_names, (
            f"the discovery listing must expose the discovered tool; got: {listing}"
        )
        get_weather = next(
            tool for tool in listing["tools"] if tool.get("name") == "weather_get_weather"
        )
        assert isinstance(get_weather.get("input_schema"), dict), (
            f"each discovered tool must carry an input_schema object; got: {get_weather}"
        )

        # The discovery listing leads the accumulated output, ahead of the tool
        # activity it enabled: its index precedes the first function_call/mcp_call.
        output_types = [item.get("type") for item in output]
        list_index = output_types.index("mcp_list_tools")
        first_tool_index = next(
            (i for i, t in enumerate(output_types) if t in ("function_call", "mcp_call")),
            None,
        )
        assert first_tool_index is not None, (
            f"discovery should precede tool activity; got: {output_types}"
        )
        assert list_index < first_tool_index, (
            "the mcp_list_tools discovery item must precede the tool activity it "
            f"enabled; got: {output_types}"
        )

    def test_mcp_discovery_streams_mcp_list_tools_lifecycle(
        self, agentic_client, agentic_proxy,
    ):
        """Issue #1022: successful discovery streams a full mcp_list_tools lifecycle.

        The buffered sibling above asserts the terminal snapshot carries the
        ``mcp_list_tools`` item; that snapshot alone does not prove the client
        saw discovery live. This asserts the intermediate events #1022 adds: the
        successful listing is synthesized -- ahead of any model output -- as one
        ``output_item.added`` -> ``mcp_list_tools.in_progress`` ->
        ``mcp_list_tools.completed`` -> ``output_item.done`` lifecycle, exactly
        once (no re-emission across IRR rounds), with ids/indices/sequence
        numbers that agree with the terminal snapshot. This is what turns an
        opaque terminal listing into discovery progress the client can render.
        """

        stream = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the get_weather function for Paris. "
                "Do not answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "mcp",
                    "server_label": "weather",
                    "connector_id": "trusted-mcp",
                    "allowed_tools": ["weather_get_weather"],
                    "require_approval": "never",
                }
            ],
            store=False,
            stream=True,
            max_output_tokens=512,
        )

        added = []  # (position, output_index, item_type, item_id, item, sequence_number)
        done = []   # (output_index, item_type, item_id, sequence_number)
        # (type, item_id, output_index, seq) for the discovery-specific events.
        list_progress = []
        final_response = None

        for position, event in enumerate(stream):
            etype = event.type
            if etype == "response.output_item.added":
                item = event.item.model_dump()
                added.append(
                    (position, event.output_index, item.get("type"), item.get("id"),
                     item, event.sequence_number)
                )
            elif etype == "response.output_item.done":
                item = event.item.model_dump()
                done.append(
                    (event.output_index, item.get("type"), item.get("id"),
                     event.sequence_number)
                )
            elif etype in (
                "response.mcp_list_tools.in_progress",
                "response.mcp_list_tools.completed",
                "response.mcp_list_tools.failed",
            ):
                list_progress.append(
                    (etype, event.item_id, event.output_index, event.sequence_number)
                )
            elif etype == "response.completed":
                final_response = event.response

        assert final_response is not None, (
            "stream must terminate with a response.completed event"
        )

        # #1022 core: the successful discovery surfaces as exactly one incremental
        # output_item.added. Without the synthesis it appears only in the terminal
        # snapshot -- so this is the assertion that fails when #1022 is absent.
        list_added = [a for a in added if a[2] == "mcp_list_tools"]
        assert len(list_added) == 1, (
            "successful discovery should surface as exactly one "
            f"response.output_item.added; got incremental added items: "
            f"{[(a[1], a[2], a[3]) for a in added]}"
        )
        _, list_index, _, list_id, list_item, list_added_seq = list_added[0]
        assert list_id and list_id.startswith("mcpl_"), (
            f"synthesized mcp_list_tools must carry an mcpl_ id; got: {list_id!r}"
        )
        assert list_item.get("server_label") == "weather", list_item
        assert list_item.get("error") is None, (
            f"a successful discovery listing must carry a null error; got: {list_item}"
        )
        assert any(
            tool.get("name") == "weather_get_weather" and isinstance(tool.get("input_schema"), dict)
            for tool in list_item.get("tools", [])
        ), f"the streamed listing must carry the discovered tool: {list_item}"

        # Exactly one matching output_item.done for the same id: proves the
        # listing is not re-emitted across IRR rounds and that the pair is closed.
        list_done = [d for d in done if d[1] == "mcp_list_tools" and d[2] == list_id]
        assert len(list_done) == 1, (
            "the discovery listing should be closed by exactly one "
            f"output_item.done for id {list_id!r}; got done items: {done}"
        )
        assert list_done[0][0] == list_index, (
            "output_item.done must reuse the added item's output_index; "
            f"added index={list_index}, done index={list_done[0][0]}"
        )

        # Between the generic output-item pair the listing must emit in_progress
        # then completed (discovery succeeds, so never failed), all keyed by the
        # same item id and sharing its output index.
        prog = [p for p in list_progress if p[1] == list_id]
        prog_types = [p[0] for p in prog]
        assert prog_types.count("response.mcp_list_tools.in_progress") == 1, (
            "the discovery listing must emit exactly one in_progress event for "
            f"id {list_id!r}; got progress events: {list_progress}"
        )
        assert prog_types.count("response.mcp_list_tools.completed") == 1, (
            "a successful discovery must emit exactly one completed event for "
            f"id {list_id!r}; got progress events: {list_progress}"
        )
        assert "response.mcp_list_tools.failed" not in prog_types, (
            "a successful discovery must not emit a failed event; "
            f"got progress events: {list_progress}"
        )
        for _, _, prog_index, _ in prog:
            assert prog_index == list_index, (
                "discovery progress events must share the listing's output index; "
                f"listing index={list_index}, progress={list_progress}"
            )
        in_progress_seq = next(
            p[3] for p in prog if p[0] == "response.mcp_list_tools.in_progress"
        )
        completed_seq = next(
            p[3] for p in prog if p[0] == "response.mcp_list_tools.completed"
        )
        assert (
            list_added_seq < in_progress_seq < completed_seq < list_done[0][3]
        ), (
            "mcp_list_tools events must be ordered added -> in_progress -> "
            f"completed -> done by sequence_number; added={list_added_seq}, "
            f"in_progress={in_progress_seq}, completed={completed_seq}, "
            f"done={list_done[0][3]}"
        )

        # Discovery precedes all model/tool output: it is the very first
        # output_item.added in the logical stream.
        assert added[0][3] == list_id, (
            "the discovery listing must be the first announced output item, ahead "
            f"of any model output; got added order: {[(a[2], a[3]) for a in added]}"
        )

        # Snapshot agrees with the stream: the terminal response.completed carries
        # the same listing (same id) at the same output index it was streamed at.
        snapshot = [
            (idx, item.type, item.id)
            for idx, item in enumerate(final_response.output)
        ]
        assert any(
            item_type == "mcp_list_tools" and item_id == list_id and idx == list_index
            for idx, item_type, item_id in snapshot
        ), (
            "the terminal snapshot must agree with the streamed mcp_list_tools "
            f"(id={list_id!r}, index={list_index}); got snapshot: {snapshot}"
        )

    @requires_vllm_compat
    def test_web_search_streams_local_call_as_incremental_output_items(
        self, translated_agentic_client,
    ):
        """Issue #276: locally executed web-search activity is streamed live.

        The web-search sibling of
        test_mcp_tool_streams_local_call_as_incremental_output_items. On a
        Chat-Completions-backed model the proxy executes the search locally, so
        the model backend's SSE stream never carries the web_search_call.*
        progress events. Without #276 the search surfaces only in the terminal
        response.completed snapshot; this asserts the behavior #276 adds: every
        locally executed web_search_call is synthesized as an incremental
        output_item.added -> web_search_call.in_progress -> searching ->
        completed -> output_item.done sequence exactly once per call (no
        re-emission across IRR rounds), with ids and output indices that agree
        with the terminal snapshot. The assertions expect exactly one search item
        because the request sets max_tool_calls=1.
        """
        stream = translated_agentic_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input=(
                "Search the web once for the latest Rust release, then report the result title. "
                "/no_think"
            ),
            tools=[{"type": "web_search"}],
            tool_choice={"type": "web_search"},
            max_tool_calls=1,
            store=False,
            stream=True,
            max_output_tokens=512,
        )

        # Record incremental output-item events in arrival order, plus every
        # output_text.delta with its output index, so ordering can be asserted
        # against *resumed*-round text without depending on model prose.
        added = []  # (output_index, item_type, item_id, sequence_number)
        done = []   # (output_index, item_type, item_id, sequence_number)
        # #276 tool-specific progress/outcome events: (type, item_id, output_index, seq).
        ws_progress = []
        sequence_numbers = []
        ws_added_at = None
        # (position, output_index) per output_text.delta; the ordering check
        # isolates resumed text (output_index > ws_index) from any round-0
        # narration the model streams before it calls the tool.
        text_deltas = []
        final_response = None
        terminal_events = []
        event_types = []

        for position, event in enumerate(stream):
            sequence_numbers.append(event.sequence_number)
            etype = event.type
            event_types.append(etype)
            # Keep terminal status/error evidence without retaining text deltas
            # or request headers. An incomplete/failed response is different
            # from a stream that closed without any terminal event.
            if etype in ("response.completed", "response.incomplete", "response.failed"):
                response = event.response
                terminal_events.append({
                    "type": etype,
                    "status": response.status,
                    "error": response.error,
                    "incomplete_details": response.incomplete_details,
                })
            elif etype == "error":
                terminal_events.append(event.model_dump())
            if etype == "response.output_item.added":
                item = event.item.model_dump()
                added.append(
                    (event.output_index, item.get("type"), item.get("id"),
                     event.sequence_number)
                )
                if item.get("type") == "web_search_call" and ws_added_at is None:
                    ws_added_at = position
            elif etype == "response.output_item.done":
                item = event.item.model_dump()
                done.append(
                    (event.output_index, item.get("type"), item.get("id"),
                     event.sequence_number)
                )
            elif etype in (
                "response.web_search_call.in_progress",
                "response.web_search_call.searching",
                "response.web_search_call.completed",
            ):
                ws_progress.append(
                    (etype, event.item_id, event.output_index, event.sequence_number)
                )
            elif etype == "response.output_text.delta":
                text_deltas.append((position, event.output_index))
            elif etype == "response.completed":
                final_response = event.response

        assert final_response is not None, (
            "stream must terminate with a response.completed event; "
            f"terminal_events={terminal_events!r}, event_types={event_types!r}, "
            f"added={added!r}, done={done!r}, web_search_progress={ws_progress!r}"
        )
        assert all(isinstance(number, int) for number in sequence_numbers), sequence_numbers
        assert sequence_numbers == sorted(set(sequence_numbers)), sequence_numbers

        # #276 core: each locally executed web_search_call must be streamed as
        # one incremental output_item.added. Without the synthesis they appear
        # only in the terminal snapshot and never here.
        ws_added = [a for a in added if a[1] == "web_search_call"]
        assert len(ws_added) == 1, (
            "expected exactly one incremental web_search_call with "
            f"max_tool_calls=1; got {len(ws_added)}: {ws_added}"
        )
        ws_ids = [item_id for _, _, item_id, _ in ws_added]
        assert all(ws_ids), f"every synthesized web_search_call must carry an id; got: {ws_added}"

        # Each id must have exactly one matching output_item.done, proving the
        # item is not re-emitted across IRR rounds and that every pair closes.
        ws_done = [d for d in done if d[1] == "web_search_call"]
        done_ids = [item_id for _, _, item_id, _ in ws_done]
        assert len(done_ids) == len(set(done_ids)) and set(done_ids) == set(ws_ids), (
            "each synthesized web_search_call must close exactly once; "
            f"added ids={ws_ids}, done ids={done_ids}"
        )

        # Each local call gets one complete progress lifecycle between its
        # output-item events, regardless of how many times the model searches.
        progress_ids = [item_id for _, item_id, _, _ in ws_progress]
        assert len(progress_ids) == len(ws_ids) * 3 and set(progress_ids) == set(ws_ids), (
            "each web_search_call must emit exactly three progress events; "
            f"added ids={ws_ids}, progress events={ws_progress}"
        )
        for ws_index, _, ws_id, ws_added_seq in ws_added:
            ws_done_item = next(item for item in ws_done if item[2] == ws_id)
            assert ws_done_item[0] == ws_index, (
                "output_item.done must reuse the added item's output_index; "
                f"id={ws_id!r}, added index={ws_index}, done index={ws_done_item[0]}"
            )
            ws_prog = [p for p in ws_progress if p[1] == ws_id]
            prog_types = [p[0] for p in ws_prog]
            expected_progress = [
                "response.web_search_call.in_progress",
                "response.web_search_call.searching",
                "response.web_search_call.completed",
            ]
            assert prog_types == expected_progress, (
                f"web_search_call {ws_id!r} must emit its progress events once "
                f"in order; got: {ws_prog}"
            )
            assert all(p[2] == ws_index for p in ws_prog), (
                "each web_search_call progress event must reuse the added item's "
                f"output_index; id={ws_id!r}, added index={ws_index}, progress={ws_prog}"
            )
            assert (
                ws_added_seq
                < ws_prog[0][3]
                < ws_prog[1][3]
                < ws_prog[2][3]
                < ws_done_item[3]
            ), (
                "web_search_call events must be ordered added -> in_progress -> "
                f"searching -> completed -> done; id={ws_id!r}, "
                f"seqs={[ws_added_seq, *(p[3] for p in ws_prog), ws_done_item[3]]}"
            )

        ws_index = ws_added[0][0]

        # Ordering: synthesized tool activity must precede the *resumed* model
        # output. The model may narrate (stream output_text) in the round that
        # declares the tool, before it is dispatched; that round-0 text occupies
        # an output index below the web_search_call, so it is not "resumed"
        # output. Resumed text is the first output_text.delta whose output_index
        # is above the synthesized web_search_call's index -- the web_search_call
        # added event must precede it.
        first_resumed_text_delta_at = next(
            (pos for pos, output_index in text_deltas if output_index > ws_index),
            None,
        )
        if first_resumed_text_delta_at is not None:
            assert (
                ws_added_at is not None
                and ws_added_at < first_resumed_text_delta_at
            ), (
                "synthesized web_search_call output_item.added must precede the "
                f"resumed model text (output_index > {ws_index}); "
                f"ws_added_at={ws_added_at}, "
                f"first_resumed_text_delta_at={first_resumed_text_delta_at}"
            )

        # Snapshot agrees with the stream: the terminal response.completed
        # carries the same web_search_call (same id) at the same output index it
        # was streamed at -- the incremental events and final snapshot are one
        # coherent view, not two divergent ones.
        snapshot = [
            (idx, item.id, item.status)
            for idx, item in enumerate(final_response.output)
            if item.type == "web_search_call"
        ]
        streamed_calls = [(idx, item_id) for idx, _, item_id, _ in ws_added]
        snapshot_calls = [(idx, item_id) for idx, item_id, _ in snapshot]
        assert snapshot_calls == streamed_calls, (
            "the terminal snapshot must match every streamed web_search_call "
            f"at the same output index; streamed={streamed_calls}, snapshot={snapshot_calls}"
        )
        assert all(status == "completed" for _, _, status in snapshot), (
            "each terminal web_search_call must be completed; "
            f"snapshot={snapshot}"
        )

    def test_client_function_exits_openai(self, agentic_client):
        """Client-side function tools exit the agentic loop without
        auto-execution, even when the IRR is active.

        This proves the IRR + openai_agentic_loop + mcp_dispatch correctly
        distinguish MCP tools (auto-loop) from client functions
        (return to caller).
        """
        response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the get_weather function for Paris. "
                "Do not answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                }
            ],
            temperature=0,
            store=False,
            max_output_tokens=256,
        )

        assert response.status == "completed"

        function_calls = [
            item for item in response.output if item.type == "function_call"
        ]
        assert len(function_calls) >= 1, (
            "client-side function calls should be returned to the caller; "
            f"got output types: {[i.type for i in response.output]}"
        )
        assert function_calls[0].name == "get_weather"

    def test_agentic_loop_accumulates_usage_across_rounds(
        self, agentic_client, agentic_proxy,
    ):
        """Issue #983: usage accumulates across consecutive inference rounds.

        Buffered variant. A single auto-executed MCP tool drives a
        model -> tool -> model loop; the terminal response exposes the
        cross-round accumulated output trace (function_call + mcp_call + the
        final message) and one usage object summed across every inference
        round.

        The deterministic exact-sum contract over *two sequential tool rounds*
        lives in the Rust test ``two_tool_rounds_accumulate_output_and_usage``
        (tests/integration/tests/suite/examples/openai_agentic_loop.rs) with a
        StatefulCapturingBackend. That scenario is not reproducible live: a
        small model batches multiple tool calls into one round, which
        openai_agentic_loop rejects (``exactly one function call per round``),
        so this live counterpart drives one reliable tool round and asserts the
        accumulation *machinery* end to end -- a genuine multi-round trace plus
        a present, positive, internally consistent summed usage -- against a
        real backend.
        """

        response = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the get_weather function for Paris. "
                "Do not answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "mcp",
                    "server_label": "weather",
                    "connector_id": "trusted-mcp",
                    "allowed_tools": ["weather_get_weather"],
                    "require_approval": "never",
                }
            ],
            store=False,
            max_output_tokens=512,
        )

        _assert_multi_round_usage_and_trace(response, transport="buffered")

    def test_agentic_loop_streaming_accumulates_usage_across_rounds(
        self, agentic_client, agentic_proxy,
    ):
        """Issue #983: streaming sibling of
        test_agentic_loop_accumulates_usage_across_rounds.

        With stream=True the proxy auto-executes the intermediate tool round
        internally and streams only the terminal round to the client as ONE
        logical SSE response (response.created -> ... -> response.completed).
        The logical-stream finalizer stamps that terminal event with the
        cross-round accumulated output and the summed usage, so the single
        response.completed exposes the same multi-round trace and internally
        consistent usage the buffered variant observes -- criterion e:
        buffered and streaming expose equivalent accumulated terminal output
        and usage.
        """

        stream = agentic_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "You MUST call the get_weather function for Paris. "
                "Do not answer directly. /no_think"
            ),
            tools=[
                {
                    "type": "mcp",
                    "server_label": "weather",
                    "connector_id": "trusted-mcp",
                    "allowed_tools": ["weather_get_weather"],
                    "require_approval": "never",
                }
            ],
            store=False,
            stream=True,
            max_output_tokens=512,
        )

        event_types = []
        final_response = None
        for event in stream:
            event_types.append(event.type)
            if event.type == "response.completed":
                final_response = event.response

        # One coherent SSE lifecycle framing across the whole multi-round loop.
        assert event_types[0] == "response.created", event_types
        assert event_types[-1] == "response.completed", event_types
        assert final_response is not None, (
            "stream must terminate with a response.completed event; "
            f"got: {event_types}"
        )

        _assert_multi_round_usage_and_trace(final_response, transport="streaming")


# ---------------------------------------------------------------------------
# Streaming MCP discovery failure (issue #320)
# ---------------------------------------------------------------------------


def _retrieve_with_retry(client, response_id, attempts=15, delay=0.4):
    """Retrieve a stored response, tolerating brief post-stream write latency.

    Streaming persistence completes as the proxy finishes serving the response
    body; a retrieve issued the instant the client's stream iterator returns
    can race that write. Retry a bounded number of times, treating a 404 as
    "not persisted yet" rather than a hard failure.
    """
    from openai import NotFoundError

    last_exc = None
    for _ in range(attempts):
        try:
            return client.responses.retrieve(response_id)
        except NotFoundError as exc:
            last_exc = exc
            time.sleep(delay)
    raise AssertionError(
        f"response {response_id} not retrievable after {attempts} attempts: "
        f"{last_exc}"
    )


def _collect_replay_with_retry(
    client, response_id, *, starting_after=None, attempts=15, delay=0.4
):
    """Replay a stored streaming response's event log via ``GET ?stream=true``.

    The replay event log is flushed as the proxy finishes serving the streamed
    response body; a replay issued the instant the create-stream iterator
    returns can race that write and briefly see the "no replayable event
    stream" 400. Retry a bounded number of times, treating only that specific
    400 as "not flushed yet" and re-raising every other error immediately.
    """
    from openai import BadRequestError

    kwargs: dict[str, Any] = {"stream": True}
    if starting_after is not None:
        kwargs["starting_after"] = starting_after

    last_exc = None
    for _ in range(attempts):
        try:
            return _collect_stream(client.responses.retrieve(response_id, **kwargs))
        except BadRequestError as exc:
            if "replayable" not in str(exc).lower():
                raise
            last_exc = exc
            time.sleep(delay)
    raise AssertionError(
        f"response {response_id} not replayable after {attempts} attempts: "
        f"{last_exc}"
    )


@pytest.fixture(scope="session")
def streaming_mcp_failure_client(
    tmp_path_factory, request, backend_endpoint, nemo_guardrails_server
):
    """Start a full-flow proxy whose configured MCP connector is unreachable."""
    proxy_port = _free_port()
    dead_mcp_port = _free_port()
    db_dir = tmp_path_factory.mktemp("streaming-mcp-failure")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        proxy_port,
        db_path,
        backend_endpoint=backend_endpoint,
        mcp_endpoint=f"http://127.0.0.1:{dead_mcp_port}/mcp",
        nemo_port=nemo_guardrails_server,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False
    client = _make_openai_client(
        proxy_port,
        default_headers={**TRUSTED_OWNER_HEADERS, **TRUSTED_MCP_HEADERS},
    )
    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(proxy_port, proc, log_path)
        started = True
        yield client
    finally:
        client.close()
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Streaming MCP failure Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


class TestStreamingMcpDiscoveryFailureVLLM:
    """Issue #320: a streaming Responses request whose MCP ``tools/list``
    discovery fails at runtime must surface to the official OpenAI SDK as a
    single, well-formed Responses SSE lifecycle terminating in
    ``response.failed`` -- never an HTTP error, an exception, or a hung
    stream -- and, when ``store`` is effective, the failed resource must be
    retrievable via the SDK.

    The configured broker discovers tools from a dead loopback endpoint.
    The broker returns a JSON-RPC error to the connector before inference.

    Complements the Rust integration suite, which asserts the raw SSE bytes:
    here we prove the official OpenAI Python SDK parses those frames into a
    clean event stream and a retrievable failed resource.
    """

    def test_streaming_discovery_failure_surfaces_failed_lifecycle(
        self, streaming_mcp_failure_client,
    ):
        stream = streaming_mcp_failure_client.responses.create(
            model=VLLM_MODEL,
            input="What is the weather in Paris? /no_think",
            tools=[
                {
                    "type": "mcp",
                    "server_label": "weather",
                    "connector_id": "trusted-mcp",
                    "allowed_tools": ["weather_get_weather"],
                    "require_approval": "never",
                }
            ],
            store=True,
            stream=True,
            max_output_tokens=128,
            instructions="Be concise",
            metadata={"trace": "sdk-mcp-failure"},
        )

        event_types = []
        response_id = None
        failed_response = None
        for event in stream:
            event_types.append(event.type)
            if event.type == "response.created":
                response_id = event.response.id
            if event.type == "response.failed":
                failed_response = event.response.model_dump()

        # One ordered lifecycle: created first, failed last, with the MCP
        # discovery-failure event in between.
        assert event_types, "the stream must yield at least one event"
        assert event_types[0] == "response.created", event_types
        assert event_types[-1] == "response.failed", event_types
        assert "response.mcp_list_tools.failed" in event_types, event_types
        assert "response.mcp_list_tools.completed" not in event_types, event_types

        # The terminal response carries the failure, not a partial success.
        assert failed_response is not None, event_types
        assert failed_response["status"] == "failed", failed_response
        assert failed_response["error"]["code"] == "server_error", (
            failed_response
        )
        assert failed_response["instructions"] == "Be concise", (
            "streamed failure response must echo the request instructions; "
            f"got: {failed_response}"
        )
        assert failed_response["metadata"] == {"trace": "sdk-mcp-failure"}, (
            "streamed failure response must echo the request metadata; "
            f"got: {failed_response}"
        )

        mcp_items = [
            item
            for item in failed_response.get("output", [])
            if item.get("type") == "mcp_list_tools"
        ]
        assert mcp_items, (
            "the failed response must include the mcp_list_tools output item; "
            f"got output types: "
            f"{[i.get('type') for i in failed_response.get('output', [])]}"
        )
        item = mcp_items[0]
        assert item["server_label"] == "weather", item
        assert item["tools"] == [], item
        assert item["error"], "the failed listing item must carry an error"

        # store=True -> the failed resource is persisted and retrievable
        # through the SDK, echoing the same failed status and error.
        assert response_id, "response.created must carry an id for retrieval"
        retrieved = _retrieve_with_retry(streaming_mcp_failure_client, response_id)
        rd = retrieved.model_dump()
        assert rd["status"] == "failed", rd
        assert rd["error"]["code"] == "server_error", rd
        assert rd["instructions"] == "Be concise", (
            "retrieved failure response must echo the request instructions; "
            f"got: {rd}"
        )
        assert rd["metadata"] == {"trace": "sdk-mcp-failure"}, (
            "retrieved failure response must echo the request metadata; "
            f"got: {rd}"
        )
        assert any(
            it.get("type") == "mcp_list_tools" for it in rd.get("output", [])
        ), rd


# ---------------------------------------------------------------------------
# File search: dedicated proxy config, fixtures, and tests
# ---------------------------------------------------------------------------


class VectorStoreWitnessHandler(BaseHTTPRequestHandler):
    """Recording shim between the file-search callout and OGX.

    Captures the request headers of every vector-store request the callout
    forwards, then proxies transparently to OGX so the search still runs and
    the full pipeline completes. Tests assert the full-flow ``outbound_chain``
    actually ran by checking the re-projected owner identity
    (``x-tenant-id``/``x-user-id`` from ``project_state_owner_headers``) and the
    ``Authorization`` injected from the ``ogx_files`` credential are present on
    every captured request — proving the callout dispatched through the
    ``FilteredSubrequestExecutor`` outbound chain rather than reaching OGX by
    some other path (or not at all).
    """

    captured_headers: ClassVar[list[dict[str, str]]] = []

    def log_message(self, fmt, *args):
        pass

    def _forward(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        type(self).captured_headers.append(
            {k.lower(): v for k, v in self.headers.items()}
        )
        headers = {
            k: v
            for k, v in self.headers.items()
            if k.lower() not in ("host", "content-length")
        }
        url = f"{OGX_BASE_URL.rstrip('/')}{self.path}"
        with httpx.Client(timeout=300.0) as client:
            with client.stream(
                self.command, url, headers=headers, content=body
            ) as upstream:
                self.send_response(upstream.status_code)
                for key, value in upstream.headers.items():
                    if key.lower() in (
                        "transfer-encoding",
                        "content-length",
                        "connection",
                    ):
                        continue
                    self.send_header(key, value)
                self.end_headers()
                for chunk in upstream.iter_raw():
                    if chunk:
                        self.wfile.write(chunk)
                        self.wfile.flush()

    def do_POST(self):
        self._forward()

    def do_GET(self):
        self._forward()

    def do_DELETE(self):
        self._forward()


@pytest.fixture(scope="session")
def vector_store():
    """Create a vector store with a test document in OGX."""
    import httpx

    marker = "PRAXIS-FILE-SEARCH-8472"
    embedding_model = os.environ.get(
        "OGX_EMBEDDING_MODEL",
        "sentence-transformers/nomic-ai/nomic-embed-text-v1.5",
    )
    embedding_dimension = int(os.environ.get("OGX_EMBEDDING_DIMENSION", "768"))

    client = httpx.Client(base_url=OGX_BASE_URL, timeout=300)
    store_id = ""
    file_id = ""

    try:
        store = client.post(
            "/v1/vector_stores",
            json={
                "name": f"praxis-file-search-{os.getpid()}",
                "embedding_model": embedding_model,
                "embedding_dimension": embedding_dimension,
                "provider_id": "faiss",
            },
        ).json()
        store_id = store["id"]

        file_content = (
            f"Praxis file-search integration report.\n"
            f"The secret marker is {marker}.\n"
            f"Revenue grew 37 percent year over year.\n"
        )
        uploaded = client.post(
            "/v1/files",
            files={"file": ("test-marker.txt", file_content.encode(), "text/plain")},
            data={"purpose": "assistants"},
        ).json()
        file_id = uploaded["id"]

        client.post(
            f"/v1/vector_stores/{store_id}/files",
            json={
                "file_id": file_id,
                "attributes": {"department": "finance"},
            },
        )

        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            status = client.get(f"/v1/vector_stores/{store_id}/files/{file_id}").json()
            if status.get("status") == "completed":
                break
            if status.get("status") in ("failed", "cancelled"):
                raise RuntimeError(f"OGX indexing failed: {status.get('last_error')}")
            time.sleep(0.5)
        else:
            raise TimeoutError("OGX indexing timed out after 300s")

        yield store_id, marker

    finally:
        if store_id:
            try:
                client.delete(f"/v1/vector_stores/{store_id}")
            except Exception:
                pass
        if file_id:
            try:
                client.delete(f"/v1/files/{file_id}")
            except Exception:
                pass
        client.close()


@pytest.fixture()
def file_search_filters_env(tmp_path, request, stream, native_call):
    """Run the shipped file-search pipeline against strict, local-only backends."""
    model_requests = []
    searches = []
    citation_case = getattr(request, "param", None)
    incomplete = citation_case in ("incomplete-url-citation", "incomplete-marker-citation", "incomplete-snapshot-citation")
    error_after_text = citation_case == "error-after-text-citation"
    interrupted = incomplete or error_after_text or citation_case == "interrupted-url-citation"
    snapshot_only = citation_case in ("incomplete-snapshot-citation", "item-snapshot-citation")
    marker_only_citation = snapshot_only or citation_case in ("incomplete-marker-citation", "item-marker-citation")
    later_citation = citation_case == "citations-terminal-later-citation"
    many_citations = citation_case == "citations-terminal-many-citations"
    terminal_merges_messages = citation_case == "citations-terminal-merged-message" or later_citation
    terminal_id_changes = citation_case == "citations-terminal-id-changes" or terminal_merges_messages or many_citations
    structured_citations = citation_case == "citations" or terminal_id_changes

    class Backend(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            status = 200
            if self.path.startswith("/v1/vector_stores/"):
                searches.append({"path": self.path, "body": body})
                if "filters" in body and not isinstance(body["filters"], dict):
                    status = 400
                    response = {"error": {"message": "filters must be an object"}}
                else:
                    response = {
                        "object": "vector_store.search_results.page",
                        "search_query": ["rain"], "data": [],
                        "has_more": False, "next_page": None,
                    }
                    if citation_case:
                        response["data"] = [{
                            "file_id": "file-42", "filename": "handbook.txt", "score": 0.98,
                            "content": [{"type": "text", "text": "Rain is in the forecast."}],
                            "attributes": None,
                        }]
            else:
                assert self.path == "/v1/responses", "model requests must use the Responses endpoint"
                model_requests.append(body)
                round_number = len(model_requests)
                item = {
                    "id": "fs_filters", "type": "file_search_call",
                    "status": "searching", "queries": ["rain"],
                } if native_call else {
                    "id": "fc_filters", "type": "function_call",
                    "call_id": "call_filters", "name": "file_search",
                    "arguments": json.dumps({"query": "rain"}),
                    "status": "completed",
                }
                if round_number == 2:
                    part = {"type": "output_text", "text": "Done", "annotations": [], "logprobs": []}
                    if interrupted or marker_only_citation:
                        marker = "<|file-42|>" if marker_only_citation or error_after_text else ""
                        part["text"] = marker + "Done"
                        start_index = len(marker) if error_after_text else 0
                        end_index = len(marker if marker_only_citation else part["text"]) - 1
                        part["annotations"] = [{
                            "type": "url_citation", "start_index": start_index, "end_index": end_index,
                            "url": "https://example.test/forecast", "title": "Forecast",
                        }]
                    elif later_citation:
                        part["text"] = "Looking."
                    elif many_citations:
                        part["text"] = "A <|file-42|>" * 1025
                    elif structured_citations:
                        marker = "<|file-42|>"
                        part["text"] = marker + "AB"
                        part["annotations"] = [
                            {"type": "url_citation", "start_index": start, "end_index": end,
                             "url": f"https://example.test/{title}", "title": title}
                            for start, end, title in [
                                (0, len(marker) - 1, "removed"),
                                (len(marker), len(marker), "survives"),
                            ]
                        ]
                    item = {
                        "id": "msg_filters", "type": "message",
                        "role": "assistant", "status": "completed",
                        "content": [part],
                    }
                response = {
                    "id": f"resp_filters_{round_number}", "object": "response",
                    "created_at": 1797200000, "completed_at": 1797200001,
                    "status": "completed", "model": body["model"],
                    "output": [item], "tools": body["tools"],
                    "parallel_tool_calls": True, "tool_choice": "auto",
                    "error": None, "incomplete_details": None,
                    "instructions": None, "metadata": {}, "store": False,
                    "temperature": 1, "top_p": 1, "truncation": "disabled",
                    "text": {"format": {"type": "text"}}, "usage": None,
                    "access_programs": None, "background": False,
                    "previous_response_id": None, "presence_penalty": 0,
                    "frequency_penalty": 0, "top_logprobs": 0, "reasoning": None,
                    "max_output_tokens": None, "max_tool_calls": None,
                    "service_tier": "default", "safety_identifier": None,
                    "prompt_cache_key": None,
                }

            if body.get("stream"):
                events = [
                    {"type": "response.created",
                     "response": {**response, "status": "in_progress",
                                  "completed_at": None, "output": []}},
                    {"type": "response.output_item.added", "output_index": 0, "item": item},
                ]
                if citation_case and round_number == 2:
                    events[-1]["item"] = {**item, "status": "in_progress", "content": []}
                if citation_case and round_number == 2 and not snapshot_only:
                    address = {"item_id": item["id"], "output_index": 0, "content_index": 0}
                    events.extend([
                        {"type": "response.content_part.added", **address,
                         "part": {**part, "text": "", "annotations": []}},
                        {"type": "response.output_text.delta", **address,
                         "delta": part["text"], "logprobs": []},
                    ])
                    events.extend(
                        {"type": "response.output_text.annotation.added", **address,
                         "annotation_index": index, "annotation": annotation}
                        for index, annotation in enumerate(part["annotations"])
                    )
                    if structured_citations or error_after_text:
                        events.append({
                            "type": "response.output_text.done", **address,
                            "text": part["text"], "logprobs": [],
                        })
                    if structured_citations:
                        events.append({"type": "response.content_part.done", **address, "part": part})
                if incomplete and round_number == 2:
                    events.append({
                        "type": "response.incomplete",
                        "response": {
                            **response, "status": "incomplete",
                            "incomplete_details": {"reason": "max_output_tokens"},
                        },
                    })
                elif error_after_text and round_number == 2:
                    events.append({
                        "type": "error", "code": "server_error",
                        "message": "Provider stream interrupted", "param": None,
                    })
                elif not (interrupted and round_number == 2):
                    events.append({"type": "response.output_item.done", "output_index": 0, "item": item})
                    if terminal_id_changes and round_number == 2:
                        terminal_item = {**item, "id": "msg_terminal"}
                        if terminal_merges_messages:
                            tail_text = " Two <|file-42|>." if later_citation else " Two."
                            tail = {**part, "text": tail_text, "annotations": []}
                            tail_item = {**item, "id": "msg_tail", "content": [tail]}
                            events.extend([
                                {"type": "response.output_item.added", "output_index": 1,
                                 "item": {**tail_item, "status": "in_progress", "content": []}},
                                {"type": "response.output_item.done", "output_index": 1, "item": tail_item},
                            ])
                            terminal_item["content"] = [{**part, "text": part["text"] + tail["text"]}]
                        response = {**response, "output": [terminal_item]}
                    events.append({"type": "response.completed", "response": response})
                payload = "".join(
                    f"event: {event['type']}\ndata: "
                    + json.dumps({**event, "sequence_number": index}) + "\n\n"
                    for index, event in enumerate(events)
                ).encode()
                content_type = "text/event-stream"
            else:
                payload = json.dumps(response).encode()
                content_type = "application/json"
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    backend = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
    request.addfinalizer(backend.server_close)
    worker = threading.Thread(target=backend.serve_forever, daemon=True)
    worker.start()
    request.addfinalizer(worker.join)
    request.addfinalizer(backend.shutdown)
    port = _free_port()
    example = "file-search-streaming.yaml" if stream else "file-search-dispatch.yaml"
    config = (Path(__file__).resolve().parents[4]
              / "examples/configs/openai/responses" / example).read_text()
    config = config.replace("127.0.0.1:8080", f"127.0.0.1:{port}")
    for endpoint in ("127.0.0.1:3001", "127.0.0.1:8001"):
        config = config.replace(endpoint, f"127.0.0.1:{backend.server_port}")
    config_path = _persist_config(config)
    request.addfinalizer(lambda: os.unlink(config_path))
    log_path = tmp_path / "proxy.log"
    binary = str(Path(_find_binary()).resolve())
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [binary, "-c", str(config_path)],
            cwd=tmp_path, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            _wait_for_proxy(port, proc, str(log_path))
            with _make_openai_client(port, timeout=15) as client:
                yield client, model_requests, searches
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if request.session.testsfailed:
                print(log_path.read_text(), file=sys.stderr)


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize("native_call", [False, True], ids=["function-call", "native-call"])
@pytest.mark.parametrize("filter_fields", [
    pytest.param({}, id="omitted"),
    pytest.param({"filters": None}, id="null"),
    pytest.param({"filters": {"type": "eq", "key": "team", "value": "infra"}},
                 id="comparison"),
    pytest.param({"filters": {"type": "and", "filters": [
        {"type": "eq", "key": "team", "value": "infra"},
        {"type": "gte", "key": "year", "value": 2026},
    ]}}, id="compound"),
])
@qualification_profile("supporting")
def test_file_search_nullable_filters(file_search_filters_env, filter_fields, stream):
    """Nullable tool filters must become valid search requests on every fan-out."""
    client, model_requests, searches = file_search_filters_env
    tool = {"type": "file_search", "vector_store_ids": ["vs_a", "vs_b"], **filter_fields}
    response = client.responses.create(
        model="gpt-4.1", input="Search for rain", tools=[tool],
        store=False, stream=stream,
    )
    if stream:
        events = list(response)
        completed = [event.response for event in events if event.type == "response.completed"]
        assert len(completed) == 1, "all inference rounds must share one terminal event"
        response = completed[0]
    assert response.status == "completed", "the model must complete after consuming the search results"
    assert response.output_text == "Done", "the final response must contain the continuation model's answer"
    assert len(model_requests) == 2, "the model must receive the search results"
    assert len(searches) == 2, "each configured vector store must be searched once"
    expected = {"query": "rain", "rewrite_query": False}
    if filter_fields.get("filters") is not None:
        expected["filters"] = filter_fields["filters"]
    assert sorted(search["path"] for search in searches) == [
        "/v1/vector_stores/vs_a/search", "/v1/vector_stores/vs_b/search",
    ], "fan-out must target each declared vector store's search endpoint once"
    for search in searches:
        assert search["body"] == expected, (
            f"{search['path']}: each search must preserve the query and rewrite policy; "
            "null or omitted filters must be absent, and structured filters must remain unchanged"
        )


@qualification_profile("supporting")
@pytest.mark.parametrize("native_call", [False])
@pytest.mark.parametrize(
    ("stream", "file_search_filters_env", "message_id", "expected_text"),
    [(False, "citations", "msg_filters", "AB"), (True, "citations", "msg_filters", "AB"),
     (True, "citations-terminal-id-changes", "msg_terminal", "AB"),
     (True, "citations-terminal-merged-message", "msg_terminal", "AB Two.")],
    ids=["buffered", "streaming", "terminal-id-changes", "terminal-merged-message"],
    indirect=["file_search_filters_env"],
)
def test_file_search_drops_url_citations_whose_text_was_removed(file_search_filters_env, stream, message_id, expected_text):
    client, _, searches = file_search_filters_env
    response = client.responses.create(
        model="gpt-4.1", input="Search for rain",
        tools=[{"type": "file_search", "vector_store_ids": ["vs_a"]}],
        store=False, stream=stream,
    )
    if stream:
        events = list(response)
        completed = [event.response for event in events if event.type == "response.completed"]
        assert len(completed) == 1
        response = completed[0]
        text_done, = (event for event in events if event.type == "response.output_text.done")
        assert text_done.text == "AB"
    assert response.status == "completed"
    assert len(searches) == 1
    message = next(item for item in response.output if item.type == "message")
    assert message.id == message_id
    part = message.content[0]
    assert part.text == expected_text
    assert [annotation.type for annotation in part.annotations] == ["url_citation", "file_citation"]
    url, file = part.annotations
    assert (url.title, url.start_index, url.end_index) == ("survives", 0, 0)
    assert file.file_id == "file-42"
    assert (file.filename, file.index) == ("handbook.txt", 0)
    if stream:
        part_done, = (event for event in events if event.type == "response.content_part.done")
        item_done, = (
            event for event in events
            if event.type == "response.output_item.done" and event.item.id == "msg_filters"
        )
        assert text_done.text == part_done.part.text == item_done.item.content[0].text == "AB"
        assert part_done.part.annotations == item_done.item.content[0].annotations == part.annotations
        added = [event for event in events if event.type == "response.output_text.annotation.added"]
        # SDK versions may expose event annotations as dictionaries or models.
        added_annotations = [
            annotation if isinstance(annotation, dict) else annotation.model_dump(exclude_unset=True)
            for annotation in (event.annotation for event in added)
        ]
        assert added_annotations == [annotation.model_dump(exclude_unset=True) for annotation in part.annotations]
        assert [event.annotation_index for event in added] == [0, 1]
        for event in added:
            assert (event.item_id, event.output_index, event.content_index) == (
                item_done.item.id, item_done.output_index, part_done.content_index,
            )
            assert event.sequence_number < part_done.sequence_number


@qualification_profile("supporting")
@pytest.mark.parametrize("stream", [True])
@pytest.mark.parametrize("native_call", [False])
@pytest.mark.parametrize(
    ("file_search_filters_env", "expected_text", "citation_count", "live_item_id"),
    [("citations-terminal-later-citation", "Looking. Two.", 1, "msg_tail"),
     ("citations-terminal-many-citations", "A" * 1025, 1025, "msg_filters")],
    indirect=["file_search_filters_env"],
)
def test_file_search_reuses_citation_allowance_when_terminal_messages_change(
    file_search_filters_env, expected_text, citation_count, live_item_id,
):
    client, _, _ = file_search_filters_env
    with client.responses.create(
        model="gpt-4.1", input="Search for rain",
        tools=[{"type": "file_search", "vector_store_ids": ["vs_a"]}],
        store=False, stream=True,
    ) as stream:
        events = list(stream)

    terminal, = (event.response for event in events if event.type == "response.completed")
    message, = (item for item in terminal.output if item.type == "message")
    assert message.id == "msg_terminal"
    part, = message.content
    assert part.text == expected_text
    assert len(part.annotations) == citation_count
    assert all(annotation.file_id == "file-42" for annotation in part.annotations)
    added = [event for event in events if event.type == "response.output_text.annotation.added"]
    assert len(added) == citation_count
    assert {event.item_id for event in added} == {live_item_id}


@qualification_profile("supporting")
@pytest.mark.parametrize("stream", [True])
@pytest.mark.parametrize("native_call", [False])
@pytest.mark.parametrize(
    ("file_search_filters_env", "terminal_type"),
    [("interrupted-url-citation", "error"), ("incomplete-url-citation", "response.incomplete")],
    indirect=["file_search_filters_env"],
)
def test_file_search_preserves_provider_annotation_before_interrupted_closeout(
    file_search_filters_env, terminal_type,
):
    client, _, searches = file_search_filters_env
    with client.responses.create(
        model="gpt-4.1", input="Search for rain",
        tools=[{"type": "file_search", "vector_store_ids": ["vs_a"]}],
        store=False, stream=True,
    ) as stream:
        events = list(stream)
    assert len(searches) == 1
    annotation, = (event for event in events if event.type == "response.output_text.annotation.added")
    assert annotation.model_dump()["annotation"]["url"] == "https://example.test/forecast"
    terminal, = (event for event in events if event.type == terminal_type)
    assert annotation.sequence_number < terminal.sequence_number
    assert not any(
        event.type in ("response.output_text.done", "response.content_part.done", "response.completed")
        for event in events
    )


@qualification_profile("supporting")
@pytest.mark.parametrize("stream", [True])
@pytest.mark.parametrize("native_call", [False])
@pytest.mark.parametrize(
    ("file_search_filters_env", "terminal_type"),
    [
        ("incomplete-marker-citation", "response.incomplete"),
        ("item-marker-citation", "response.completed"),
        ("incomplete-snapshot-citation", "response.incomplete"),
        ("item-snapshot-citation", "response.completed"),
    ],
    indirect=["file_search_filters_env"],
)
def test_file_search_replaces_provider_annotation_when_part_closeout_is_missing(
    file_search_filters_env, terminal_type,
):
    client, _, searches = file_search_filters_env
    with client.responses.create(
        model="gpt-4.1", input="Search for rain",
        tools=[{"type": "file_search", "vector_store_ids": ["vs_a"]}],
        store=False, stream=True,
    ) as stream:
        events = list(stream)

    assert len(searches) == 1
    terminal, = (event for event in events if event.type == terminal_type)
    (output_index, message), = (
        (index, item) for index, item in enumerate(terminal.response.output) if item.type == "message"
    )
    part, = message.content
    assert part.text == "Done"
    file, = part.annotations
    assert (file.type, file.file_id, file.filename, file.index) == ("file_citation", "file-42", "handbook.txt", 0)

    annotation, = (event for event in events if event.type == "response.output_text.annotation.added")
    assert annotation.model_dump()["annotation"] == file.model_dump(exclude_unset=True)
    assert (annotation.item_id, annotation.output_index, annotation.content_index, annotation.annotation_index) == (
        message.id, output_index, 0, 0,
    )
    assert annotation.sequence_number < terminal.sequence_number
    if terminal_type == "response.completed":
        item_done, = (
            event for event in events
            if event.type == "response.output_item.done" and event.item.type == "message"
        )
        assert item_done.item.content == message.content
        assert annotation.output_index == item_done.output_index
        assert annotation.sequence_number < item_done.sequence_number


@qualification_profile("supporting")
@pytest.mark.parametrize("stream", [True])
@pytest.mark.parametrize("native_call", [False])
@pytest.mark.parametrize("file_search_filters_env", ["error-after-text-citation"], indirect=True)
def test_file_search_remaps_surviving_url_citation_before_provider_error(file_search_filters_env):
    client, _, searches = file_search_filters_env
    with client.responses.create(
        model="gpt-4.1", input="Search for rain",
        tools=[{"type": "file_search", "vector_store_ids": ["vs_a"]}],
        store=False, stream=True,
    ) as stream:
        events = list(stream)

    assert len(searches) == 1
    text_done, = (event for event in events if event.type == "response.output_text.done")
    assert text_done.text == "Done"
    url_event, = (
        event for event in events
        if event.type == "response.output_text.annotation.added"
        and event.model_dump()["annotation"]["type"] == "url_citation"
    )
    assert url_event.model_dump()["annotation"] == {
        "type": "url_citation", "start_index": 0, "end_index": 3,
        "url": "https://example.test/forecast", "title": "Forecast",
    }
    error, = (event for event in events if event.type == "error")
    assert text_done.sequence_number < error.sequence_number
    assert url_event.sequence_number < error.sequence_number
    assert not any(event.type == "response.completed" for event in events)


@qualification_profile("supporting")
@pytest.mark.parametrize("uid", [0, 1000], ids=["root", "non-root"])
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize("startup_failure", [False, True], ids=["started", "startup-failed"])
def test_file_search_filters_fixture_inherits_runner_mode(
    tmp_path, monkeypatch, uid, stream, startup_failure,
):
    """The fixture's proxy must start under whichever user runs the harness.

    The ephemeral GPU runner runs as root, where Praxis refuses to start
    without ``insecure_options.allow_root``; the fixture must inherit that
    override from the shared config writer on every path.
    """
    monkeypatch.setattr(os, "geteuid", lambda: uid)
    monkeypatch.setattr(sys.modules[__name__], "_find_binary", lambda: "praxis-ai")
    configs = []
    finalizers = []
    fixture_request = Mock()
    fixture_request.session.testsfailed = 0
    fixture_request.addfinalizer.side_effect = finalizers.append

    def launch_proxy(argv, **kwargs):
        config_path = Path(argv[2])
        configs.append(config_path)
        config = config_path.read_text()
        if uid == 0:
            assert config.count("allow_root: true") == 1, config
        else:
            assert "allow_root:" not in config, config
        return Mock()

    def wait_for_proxy(*args):
        if startup_failure:
            raise RuntimeError("simulated proxy startup failure")

    monkeypatch.setattr(subprocess, "Popen", launch_proxy)
    monkeypatch.setattr(sys.modules[__name__], "_wait_for_proxy", wait_for_proxy)
    fixture = file_search_filters_env.__wrapped__(tmp_path, fixture_request, stream, False)
    try:
        if startup_failure:
            with pytest.raises(RuntimeError, match="simulated proxy startup failure"):
                next(fixture)
        else:
            next(fixture)
        assert len(configs) == 1
        assert configs[0].is_file()
    finally:
        fixture.close()
        for finalizer in reversed(finalizers):
            finalizer()
    assert not configs[0].exists(), "the fixture must remove its temporary config after teardown"


@pytest.fixture(scope="session")
def file_search_backend(backend_endpoint):
    """Backend endpoint for the native ``/v1/responses`` file-search path.

    Praxis lowers the hosted tool before the request reaches either the
    simulator or live vLLM, so both modes use the configured backend directly.
    """
    yield backend_endpoint


@pytest.fixture(scope="session")
def file_search_proxy(
    tmp_path_factory, request, file_search_backend, nemo_guardrails_server
):
    """Start a Praxis proxy with the file-search-dispatch pipeline.

    The vector-store callout is pointed at an in-process recording shim
    (:class:`VectorStoreWitnessHandler`) that forwards transparently to OGX, so
    a test can assert the configured ``outbound_chain`` ran by inspecting the
    headers the shim captured.
    """
    VectorStoreWitnessHandler.captured_headers = []
    shim_port = _free_port()
    shim = HTTPServer(("127.0.0.1", shim_port), VectorStoreWitnessHandler)
    shim_thread = threading.Thread(target=shim.serve_forever, daemon=True)
    shim_thread.start()

    port = _free_port()
    db_dir = tmp_path_factory.mktemp("file-search")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=file_search_backend,
        vector_store_endpoint=f"127.0.0.1:{shim_port}",
        nemo_port=nemo_guardrails_server,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False

    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        shim.shutdown()
        shim_thread.join()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== File search proxy logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def file_search_client(file_search_proxy):
    """Return an OpenAI client pointed at the file-search Praxis proxy."""
    return _make_openai_client(
        file_search_proxy,
        default_headers={**TRUSTED_OWNER_HEADERS, "x-user-ogx-key": "Bearer test"},
    )


class TestFileSearchVLLM:
    """File search integration tests: vLLM -> Praxis -> OGX -> vLLM."""

    @pytest.mark.critical_vllm
    def test_file_search_with(self, file_search_client, vector_store):
        """vLLM emits function_call(name=file_search) which the proxy
        translates to file_search_call, executes the OGX search callout,
        and returns results to the client.
        """
        store_id, marker = vector_store
        response = file_search_client.responses.create(
            model=VLLM_MODEL,
            input=(
                "Use the file_search tool to find information about "
                "the Praxis marker. Repeat the marker exactly. /no_think"
            ),
            tools=[
                {
                    "type": "file_search",
                    "vector_store_ids": [store_id],
                }
            ],
            # Force the hosted file_search call so the translate/execute path is
            # exercised deterministically instead of depending on the small
            # model to elect the tool.
            tool_choice={"type": "file_search"},
            include=["file_search_call.results"],
            store=False,
            # Room for the continuation round's reasoning plus the final message
            # (Qwen3 emits a reasoning block that /no_think does not suppress).
            max_output_tokens=2048,
        )

        assert response.status in ("completed", "incomplete"), (
            f"response should complete; got status={response.status}"
        )

        output_types = [item.type for item in response.output]
        assert output_types, "response should have at least one output item"

        file_search_items = [
            item for item in response.output if item.type == "file_search_call"
        ]
        assert file_search_items, (
            "translated function_call(name=file_search) should appear as "
            f"file_search_call; got output types: {output_types}"
        )
        for item in file_search_items:
            assert item.status in ("completed", "incomplete"), (
                f"file_search_call status should be terminal; got: {item.status}"
            )
            assert item.id, "the translated file_search_call must retain a public id"
            assert "call_id" not in item.model_dump(), (
                "the private function call_id must not reach the OpenAI client"
            )

        decoded_results = [
            result
            for item in file_search_items
            for result in (item.results or [])
        ]
        assert decoded_results, "included file_search_call results should be decoded"
        assert any(marker in result.text for result in decoded_results), (
            "decoded file-search results should contain the indexed marker"
        )
        assert all(
            result.file_id and result.filename and result.score is not None
            for result in decoded_results
        ), "decoded file-search results should retain typed result metadata"

        # Prove the callout actually dispatched the vector-store search through
        # the configured FilteredSubrequestExecutor outbound chain — not merely
        # that a file_search_call item surfaced. The recording shim in front of
        # OGX captured each forwarded request; every one must carry the trusted
        # owner identity the full-flow outbound chain re-projects
        # (project_state_owner_headers) plus the Authorization injected from the
        # ogx_files credential, which only the executor path can add.
        captured = VectorStoreWitnessHandler.captured_headers
        assert captured, (
            "the file-search callout must forward at least one vector-store "
            "request through the outbound chain to OGX"
        )
        for headers in captured:
            assert headers.get("x-tenant-id") == TRUSTED_OWNER_HEADERS[
                "x-auth-tenant"
            ], (
                "every vector-store request must carry the re-projected tenant "
                f"identity, proving the outbound chain ran; got headers: {headers}"
            )
            assert headers.get("x-user-id") == TRUSTED_OWNER_HEADERS[
                "x-auth-user"
            ], (
                "every vector-store request must carry the re-projected subject "
                f"identity, proving the outbound chain ran; got headers: {headers}"
            )
            assert headers.get("authorization") == "Bearer test", (
                "every vector-store request must carry the Authorization injected "
                f"from the ogx_files credential; got headers: {headers}"
            )


# ---------------------------------------------------------------------------
# File search via Chat Completions translation (issue #296)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def file_search_chat_proxy(
    tmp_path_factory, request, backend_endpoint, nemo_guardrails_server
):
    """Start a Praxis proxy with the file-search Chat Completions pipeline."""
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("file-search-chat")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=backend_endpoint,
        vector_store_endpoint=_ogx_endpoint(),
        chat_translation_model=VLLM_MODEL,
        nemo_port=nemo_guardrails_server,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False

    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== File search (chat) proxy logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def file_search_chat_client(file_search_chat_proxy):
    """Return an OpenAI client pointed at the file-search chat proxy."""
    return _make_openai_client(
        file_search_chat_proxy,
        default_headers={**TRUSTED_OWNER_HEADERS, "x-user-ogx-key": "Bearer test"},
    )


class TestFileSearchChatCompletionsVLLM:
    """Issue #296: hosted file_search against a Chat Completions backend.

    Unlike TestFileSearchVLLM (which proxies vLLM's native /v1/responses),
    this drives openai_responses_to_chat_completions: the native file_search tool
    is synthesized into a private chat `function`, vLLM's
    /v1/chat/completions emits the call, the proxy runs the OGX vector-store
    search, and drives one more finite inference round -- without ever
    exposing the private function to the client.
    """

    def test_file_search_translated_to_chat_function_round_trip(
        self, file_search_chat_client, vector_store
    ):
        store_id, marker = vector_store
        recorded_request_count = len(SimulatorBackendHandler.recorded_requests)
        response = file_search_chat_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input=(
                "You MUST use the file_search tool to find the Praxis marker "
                "in the indexed report. Do not answer from memory. /no_think"
            ),
            tools=[
                {
                    "type": "file_search",
                    "vector_store_ids": [store_id],
                }
            ],
            include=["file_search_call.results"],
            store=False,
            max_output_tokens=512,
        )

        assert response.status in ("completed", "incomplete"), (
            f"response should reach a terminal status; got {response.status}"
        )

        # The backend-lowered private function must not leak into the echoed
        # request declarations. openai_file_search_dispatch rewrites
        # request_body.tools into {"type":"function","name":"file_search"} for the
        # Chat backend, but openai_responses_to_chat_completions must echo the hosted
        # tool the client sent, derived from the preserved ResponsesState.tools.
        dumped = response.model_dump()
        echoed_tools = dumped.get("tools") or []
        assert echoed_tools, (
            f"response should echo the client's tool declarations; got {dumped.get('tools')!r}"
        )
        assert any(t.get("type") == "file_search" for t in echoed_tools), (
            f"response.tools must echo the hosted file_search tool; got {echoed_tools}"
        )
        assert not any(
            t.get("type") == "function" and t.get("name") == "file_search"
            for t in echoed_tools
        ), (
            "the backend-only private file_search function must not leak into "
            f"response.tools; got {echoed_tools}"
        )
        echoed_file_search = next(
            t for t in echoed_tools if t.get("type") == "file_search"
        )
        assert store_id in (echoed_file_search.get("vector_store_ids") or []), (
            "the echoed hosted file_search tool must retain the client's "
            f"vector_store_ids; got {echoed_file_search}"
        )
        # The client left tool_choice unset, so the echo must be the hosted
        # default "auto", never the lowered {"type":"function","name":"file_search"}.
        assert dumped.get("tool_choice") == "auto", (
            "response.tool_choice should echo the hosted default 'auto'; got "
            f"{dumped.get('tool_choice')!r}"
        )

        output_types = [item.type for item in response.output]

        # The synthesized private function must never leak to the client; it
        # is normalized back to a hosted file_search_call.
        assert all(t != "function_call" for t in output_types), (
            "the private file_search function must not surface as a client "
            f"function_call; got output types: {output_types}"
        )

        file_search_items = [
            item for item in response.output if item.type == "file_search_call"
        ]
        assert file_search_items, (
            "the synthesized file_search function call should be normalized "
            f"back to a file_search_call; got output types: {output_types}"
        )
        for item in file_search_items:
            assert item.status in ("completed", "incomplete"), (
                f"file_search_call status should be terminal; got: {item.status}"
            )

        # Results come from OGX deterministically (not the model), so the
        # indexed marker must round-trip through the model->search->model flow.
        # If a future OGX result shape omits content text, relax this to
        # asserting file_search results are simply non-empty.
        payload = json.dumps(response.model_dump(), default=str)
        assert marker in payload, (
            "OGX search results (via include=file_search_call.results) should "
            f"contain the indexed marker {marker!r}; got: {payload}"
        )
        if VLLM_TEST_BACKEND == "simulator":
            # The Chat shim scripts this ID; native Responses generates its own.
            assert any(
                item.id == "fc_call_simulator_file_search" for item in file_search_items
            ), "the scripted Chat function call's public id must be preserved"
            _assert_simulator_auto_tool_round(
                recorded_request_count,
                tool_name="file_search",
            )

    @requires_simulator
    def test_file_search_result_survives_previous_response_id_continuation(
        self, file_search_chat_client, vector_store
    ):
        """Issue #2036: a stored continuation replays the private search result.

        The gateway feeds the retrieved passage to the next round as a private
        tool call/result pair. A ``previous_response_id`` follow-up must replay
        that exact pair from the store, not just the public file_search_call.
        """
        store_id, marker = vector_store
        tools = [{"type": "file_search", "vector_store_ids": [store_id]}]
        recorded_start = len(SimulatorBackendHandler.recorded_requests)
        first = file_search_chat_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="Find the Praxis marker with file_search. /no_think",
            tools=tools,
            max_output_tokens=512,
        )
        assert first.status == "completed", f"first turn: {first.status}"
        assert any(item.type == "file_search_call" for item in first.output)

        continuation_start = len(SimulatorBackendHandler.recorded_requests)
        second = file_search_chat_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="What else does the report say? /no_think",
            previous_response_id=first.id,
            tools=tools,
            max_output_tokens=512,
        )
        assert second.status == "completed", f"continuation: {second.status}"
        continuation_end = len(SimulatorBackendHandler.recorded_requests)

        def search_pairs(start: int, end: int):
            """Return (assistant tool_calls, tool results) per Chat request."""
            pairs = []
            for path, body in SimulatorBackendHandler.recorded_requests[start:end]:
                if not path.rstrip("/").endswith("/v1/chat/completions"):
                    continue
                messages = body.get("messages", [])
                calls = [
                    call
                    for message in messages
                    if message.get("role") == "assistant"
                    for call in message.get("tool_calls") or []
                    if call.get("function", {}).get("name") == "file_search"
                ]
                results = [
                    message for message in messages if message.get("role") == "tool"
                ]
                pairs.append((calls, results))
            return pairs

        live = [pair for pair in search_pairs(recorded_start, continuation_start) if pair[1]]
        assert len(live) == 1, f"one live re-entry carries the search result: {live}"
        replayed = search_pairs(continuation_start, continuation_end)
        assert len(replayed) == 1, f"one continuation inference: {replayed}"
        live_calls, live_results = live[0]
        replayed_calls, replayed_results = replayed[0]
        assert replayed_calls == live_calls, (
            "the continuation must replay the live private file_search call"
        )
        assert replayed_results == live_results, (
            "the continuation must replay the live private file_search result"
        )
        assert any(marker in (result.get("content") or "") for result in replayed_results), (
            "the replayed tool result must carry the retrieved passage"
        )
        assert {result.get("tool_call_id") for result in replayed_results} == {
            call.get("id") for call in replayed_calls
        }, "replayed call and result must keep their correlation id"


# ---------------------------------------------------------------------------
# Streaming hosted file search (issue #313)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def file_search_streaming_proxy(
    tmp_path_factory, request, file_search_backend, nemo_guardrails_server
):
    """Start a Praxis proxy with the streaming file-search-dispatch pipeline."""
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("file-search-streaming")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=file_search_backend,
        vector_store_endpoint=_ogx_endpoint(),
        nemo_port=nemo_guardrails_server,
    )
    binary = _find_binary()

    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False

    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== File search streaming proxy logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def file_search_streaming_client(file_search_streaming_proxy):
    """Return an OpenAI client pointed at the streaming file-search proxy."""
    return _make_openai_client(
        file_search_streaming_proxy,
        default_headers={**TRUSTED_OWNER_HEADERS, "x-user-ogx-key": "Bearer test"},
    )


def _drain_response_stream(stream):
    """Consume a Responses SSE stream.

    Returns the ordered event types, every output item announced via
    output_item.added/.done, and the terminal response status and output.
    """
    event_types = []
    output_items = []
    terminal_status = None
    terminal_output = []
    for event in stream:
        event_types.append(event.type)
        if event.type in (
            "response.output_item.added",
            "response.output_item.done",
        ):
            output_items.append(event.item)
        if event.type in ("response.completed", "response.incomplete"):
            terminal_status = event.response.status
            terminal_output = event.response.output
    return event_types, output_items, terminal_status, terminal_output


class TestFileSearchStreamingVLLM:
    """Issue #313: streaming hosted file_search (stream=True).

    Unlike TestFileSearchVLLM (buffered), this drives the #313 streaming
    example config: openai_stream_events(logical_stream) + openai_file_search_dispatch
    + openai_responses_proxy (streaming transport auto-derived from
    stream=True). vLLM emits a private
    function_call(name=file_search), which the callout suppresses and replaces
    with a synthesized file_search_call lifecycle, runs the OGX search, and
    streams a terminal re-inference round -- all collapsed onto a single
    client-visible SSE response envelope.
    """

    _INPUT = (
        "Use the file_search tool to find information about the Praxis "
        "marker. Repeat the marker exactly. /no_think"
    )

    @pytest.mark.critical_vllm
    def test_streaming_file_search_lifecycle_events(
        self, file_search_streaming_client, vector_store
    ):
        """The hosted file_search lifecycle is synthesized onto the stream."""
        store_id, _marker = vector_store
        stream = file_search_streaming_client.responses.create(
            model=VLLM_MODEL,
            input=self._INPUT,
            tools=[{"type": "file_search", "vector_store_ids": [store_id]}],
            # Force the hosted file_search call so the synthesized lifecycle is
            # exercised deterministically instead of depending on the small
            # model to elect the tool.
            tool_choice={"type": "file_search"},
            include=["file_search_call.results"],
            store=False,
            stream=True,
            # Room for the continuation round's reasoning plus the final message
            # (Qwen3 emits a reasoning block that /no_think does not suppress).
            max_output_tokens=2048,
        )

        event_types, output_items, terminal_status, terminal_output = _drain_response_stream(
            stream
        )

        assert event_types, "stream should yield at least one event"
        assert event_types[0] == "response.created", event_types
        assert event_types[-1] in (
            "response.completed",
            "response.incomplete",
        ), event_types
        assert terminal_status in ("completed", "incomplete"), terminal_status

        assert "response.file_search_call.completed" in event_types, (
            "streaming hosted file_search must emit the completed lifecycle "
            f"event; got: {event_types}"
        )

        file_search_items = [
            item for item in output_items if item.type == "file_search_call"
        ]
        assert file_search_items, (
            "a hosted file_search_call item must be announced on the stream; "
            f"got event types: {event_types}"
        )
        announced_ids = {item.id for item in file_search_items}
        terminal_ids = {
            item.id for item in terminal_output if item.type == "file_search_call"
        }
        assert terminal_ids == announced_ids, (
            "the terminal output must retain each announced file-search ID; "
            f"announced={announced_ids}, terminal={terminal_ids}"
        )
        for item in file_search_items:
            assert item.status in ("searching", "completed", "incomplete"), (
                "file_search_call status should be a known lifecycle state; "
                f"got: {item.status}"
            )

    def test_streaming_file_search_single_logical_stream(
        self, file_search_streaming_client, vector_store
    ):
        """The search round and terminal round collapse into one envelope."""
        store_id, _marker = vector_store
        stream = file_search_streaming_client.responses.create(
            model=VLLM_MODEL,
            input=self._INPUT,
            tools=[{"type": "file_search", "vector_store_ids": [store_id]}],
            include=["file_search_call.results"],
            store=False,
            stream=True,
            max_output_tokens=512,
        )

        event_types, output_items, _status, _terminal_output = _drain_response_stream(stream)

        # The #756/#313 logical stream unifies the search round and the
        # terminal re-inference round into ONE client-visible envelope.
        assert event_types.count("response.created") == 1, (
            "multiple model rounds must collapse to a single response.created; "
            f"got: {event_types}"
        )
        terminal_count = sum(
            1
            for t in event_types
            if t in ("response.completed", "response.incomplete")
        )
        assert terminal_count == 1, (
            "the logical stream must emit exactly one terminal response event; "
            f"got: {event_types}"
        )

        # The private function used to drive the search must never surface to
        # the client as a function_call.
        leaked = [
            item for item in output_items if item.type == "function_call"
        ]
        assert not leaked, (
            "the hosted file_search must not leak as a client function_call; "
            f"leaked: {[getattr(item, 'name', '?') for item in leaked]}"
        )


STRUCTURED_OUTPUT_SCHEMA_CASES = [
    pytest.param(
        "Generate a profile for Tom, a software engineer in Raleigh. /no_think",
        {
            "type": "object",
            "properties": {
                "name": {"type": "string", "maxLength": 64},
                "occupation": {"type": "string", "maxLength": 64},
                "city": {"type": "string", "maxLength": 64},
            },
            "required": ["name", "occupation", "city"],
            "additionalProperties": False,
        },
        id="string-types",
    ),
    pytest.param(
        "Generate a profile for Bob, who is 25 years old. /no_think",
        {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
            },
            "required": ["name", "age"],
            "additionalProperties": False,
        },
        id="integer-types",
    ),
    pytest.param(
        "Generate an active user named Alice with a verified email. /no_think",
        {
            "type": "object",
            "properties": {
                "username": {"type": "string"},
                "is_active": {"type": "boolean"},
                "email_verified": {"type": "boolean"},
            },
            "required": ["username", "is_active", "email_verified"],
            "additionalProperties": False,
        },
        id="boolean-types",
    ),
    pytest.param(
        "Generate product information for a laptop priced at 999.99. /no_think",
        {
            "type": "object",
            "properties": {
                "product_name": {"type": "string"},
                "price": {"type": "number"},
            },
            "required": ["product_name", "price"],
            "additionalProperties": False,
        },
        id="number-types",
    ),
    pytest.param(
        "Generate a profile for Charlie with Python, JavaScript, and Docker skills. /no_think",
        {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "skills": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": 64},
                    "minItems": 1,
                    "maxItems": 3,
                },
            },
            "required": ["name", "skills"],
            "additionalProperties": False,
        },
        id="array-of-strings",
    ),
    pytest.param(
        'Return exactly this JSON object: {"student_name":"Dana","scores":[85,92,78]}. /no_think',
        {
            "type": "object",
            "properties": {
                "student_name": {"type": "string", "enum": ["Dana"]},
                "scores": {
                    "type": "array",
                    "items": {"type": "integer", "enum": [78, 85, 92]},
                    "minItems": 3,
                    "maxItems": 3,
                },
            },
            "required": ["student_name", "scores"],
            "additionalProperties": False,
        },
        marks=pytest.mark.xfail(
            condition=VLLM_MODEL == "Qwen/Qwen3-0.6B",
            strict=False,
            raises=json.JSONDecodeError,
            reason="CPU Qwen3-0.6B can exhaust the output limit for this schema",
        ),
        id="array-of-integers",
    ),
    pytest.param(
        "Generate an Engineering team with Alice as lead and Bob as developer. /no_think",
        {
            "type": "object",
            "properties": {
                "team_name": {"type": "string"},
                "members": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string"},
                        },
                        "required": ["name", "role"],
                        "additionalProperties": False,
                    },
                    "minItems": 1,
                    "maxItems": 2,
                },
            },
            "required": ["team_name", "members"],
            "additionalProperties": False,
        },
        id="array-of-objects",
    ),
    pytest.param(
        "Generate employee Susan, ID 1001, in Engineering managed by Frank. /no_think",
        {
            "type": "object",
            "properties": {
                "employee": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "employee_id": {"type": "integer"},
                    },
                    "required": ["name", "employee_id"],
                    "additionalProperties": False,
                },
                "department": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "manager": {"type": "string"},
                    },
                    "required": ["name", "manager"],
                    "additionalProperties": False,
                },
            },
            "required": ["employee", "department"],
            "additionalProperties": False,
        },
        id="nested-objects",
    ),
    pytest.param(
        "Generate an active profile for Grace, age 35, salary 120000, with Python and SQL skills, living at 123 Main St in Raleigh, zipcode 27601. /no_think",
        {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "salary": {"type": "number"},
                "is_active": {"type": "boolean"},
                "skills": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": 64},
                    "minItems": 1,
                    "maxItems": 2,
                },
                "address": {
                    "type": "object",
                    "properties": {
                        "street": {"type": "string"},
                        "city": {"type": "string"},
                        "zipcode": {"type": "integer"},
                    },
                    "required": ["street", "city", "zipcode"],
                    "additionalProperties": False,
                },
            },
            "required": ["name", "age", "salary", "is_active", "skills", "address"],
            "additionalProperties": False,
        },
        id="mixed-types-and-structures",
    ),
]


def _assert_matches_schema(value: Any, schema: dict[str, Any], path: str = "$") -> None:
    """Assert the JSON value has the types and closed shape declared by a case."""
    if "enum" in schema:
        assert value in schema["enum"], f"{path} is not an allowed value: {value!r}"
    expected_type = schema["type"]
    if expected_type == "object":
        assert isinstance(value, dict), f"{path} should be an object: {value!r}"
        required = set(schema.get("required", []))
        assert required <= value.keys(), f"{path} is missing {required - value.keys()}"
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            assert value.keys() <= properties.keys(), f"{path} has unexpected keys: {value.keys() - properties.keys()}"
        for key, child_schema in properties.items():
            if key in value:
                _assert_matches_schema(value[key], child_schema, f"{path}.{key}")
        return
    if expected_type == "array":
        assert isinstance(value, list), f"{path} should be an array: {value!r}"
        assert value, f"{path} should not be empty"
        if "minItems" in schema:
            assert len(value) >= schema["minItems"], f"{path} has too few items"
        if "maxItems" in schema:
            assert len(value) <= schema["maxItems"], f"{path} has too many items"
        for index, item in enumerate(value):
            _assert_matches_schema(item, schema["items"], f"{path}[{index}]")
        return
    if expected_type == "string":
        assert isinstance(value, str), f"{path} should be a string: {value!r}"
        if "maxLength" in schema:
            assert len(value) <= schema["maxLength"], f"{path} is too long"
        return
    if expected_type == "integer":
        assert isinstance(value, int) and not isinstance(value, bool), f"{path} should be an integer: {value!r}"
        return
    if expected_type == "number":
        assert isinstance(value, (int, float)) and not isinstance(value, bool), f"{path} should be a number: {value!r}"
        return
    if expected_type == "boolean":
        assert isinstance(value, bool), f"{path} should be a boolean: {value!r}"
        return
    raise AssertionError(f"unsupported test schema type {expected_type!r} at {path}")


@requires_real_inference
@pytest.mark.parametrize("prompt,schema", STRUCTURED_OUTPUT_SCHEMA_CASES)
def test_structured_output_schema_shapes(openai_client, prompt, schema):
    """Exercise nine structured-output schema shapes."""
    text_format = {
        "type": "json_schema",
        "name": "extended_response_shape",
        "description": "A recording-free structured output compatibility case",
        "schema": schema,
        "strict": True,
    }
    response = openai_client.responses.create(
        model=VLLM_MODEL,
        input=prompt,
        stream=False,
        text={"format": text_format},
        temperature=0,
        store=False,
        max_output_tokens=512,
    )

    assert response.text.format.model_dump(exclude_none=True, by_alias=True) == text_format
    _assert_matches_schema(json.loads(response.output_text), schema)


@requires_vllm_compat
def test_include_logprobs_non_streaming(openai_client):
    """Verify the finite include=message.output_text.logprobs scenario."""
    response = openai_client.responses.create(
        model=VLLM_MODEL,
        input="Which planet do humans live on? /no_think",
        stream=False,
        include=["message.output_text.logprobs"],
        store=False,
        max_output_tokens=64,
    )

    messages = [item for item in response.output if item.type == "message"]
    assert len(messages) == 1
    assert messages[0].content[0].logprobs


@pytest.fixture()
def chat_logprob_bytes_client(tmp_path, request, null_target):
    """Run the shipped Chat translation example against controlled logprobs."""
    binary = str(Path(_find_binary()).resolve())
    captured = []
    token_bytes = None if null_target in {"main", "both"} else list(b"Hello")
    alternative_bytes = (
        None if null_target in {"alternative", "both"} else list(b"Hello")
    )
    if null_target == "main_noninteger":
        token_bytes = [72, "invalid"]
    if null_target == "alternative_noninteger":
        alternative_bytes = [72, 1.5]
    record = {
        "token": "Hello", "logprob": -0.1, "bytes": token_bytes,
        "top_logprobs": [
            {"token": "Hello", "logprob": -0.2, "bytes": alternative_bytes}
        ],
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            captured.append((self.path, body))
            identity = {"id": "chatcmpl-logprob-bytes", "model": body["model"], "created": 0}
            if body.get("stream"):
                prefix = {
                    "token": "A", "logprob": -0.1, "bytes": [65], "top_logprobs": []
                }
                choices = [
                    {"index": 0, "finish_reason": None, "delta": {"role": "assistant", "content": "A"},
                     "logprobs": {"content": [prefix]}},
                    {"index": 0, "finish_reason": None, "delta": {"content": "Hello"},
                     "logprobs": {"content": [record]}},
                    {"index": 0, "delta": {}, "finish_reason": "stop"},
                ]
                if not body.get("logprobs"):
                    for choice in choices:
                        choice.pop("logprobs", None)
                frames = [
                    {**identity, "object": "chat.completion.chunk", "choices": [choice]}
                    for choice in choices
                ]
                payload = (
                    "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
                    + "data: [DONE]\n\n"
                ).encode()
                content_type = "text/event-stream"
            else:
                choice = {
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Hello"},
                }
                if body.get("logprobs"):
                    choice["logprobs"] = {"content": [record]}
                payload = json.dumps({
                    **identity, "object": "chat.completion", "choices": [choice],
                }).encode()
                content_type = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = _free_port()
    database_path = tmp_path / "responses.db"
    repo = Path(__file__).resolve().parents[4]
    config = (repo / "examples/configs/openai/responses/responses-to-chat-completions.yaml").read_text()
    config = config.replace("127.0.0.1:8080", f"127.0.0.1:{port}")
    config = config.replace("127.0.0.1:3001", f"127.0.0.1:{server.server_port}")
    config = _patch_store_backend(config, str(database_path))
    config_path = _persist_config(config)
    log_path = tmp_path / "proxy.log"
    client = OpenAI(
        base_url=f"http://127.0.0.1:{port}/v1", api_key="fixture",
        max_retries=0, timeout=10, _strict_response_validation=True,
    )
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [binary, "-c", str(config_path)],
            cwd=tmp_path, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            _wait_for_proxy(port, proc, str(log_path))
            for _ in range(100):
                ready = httpx.get(f"http://127.0.0.1:{port}/v1/responses/resp_initialize")
                if ready.status_code == 404:
                    break
                assert ready.status_code == 503, ready.text
                time.sleep(0.05)
            else:
                pytest.fail("SQLite response storage did not initialize")
            yield client, captured, None if DATABASE_URL.startswith("postgres") else database_path
        finally:
            client.close()
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            server.shutdown()
            thread.join()
            server.server_close()
            os.unlink(config_path)
            if request.session.testsfailed:
                print(log_path.read_text(), file=sys.stderr)


@pytest.mark.parametrize(
    "null_target", [None, "main", "alternative", "both", "main_noninteger", "alternative_noninteger"]
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("top_logprobs", [None, 1], ids=["include-only", "with-top-logprobs"])
def test_chat_logprob_bytes_contract(chat_logprob_bytes_client, null_target, stream, top_logprobs):
    """Legal nullable Chat bytes must never become invalid Responses logprobs."""
    client, captured, database_path = chat_logprob_bytes_client
    expected_message = (
        "upstream token logprobs cannot be translated to Responses: "
        "bytes must be integer arrays. Retry without requesting logprobs."
    )
    options = dict(
        model="synthetic-chat-logprobs", input="Hi", store=True, stream=stream,
        include=["message.output_text.logprobs"],
    )
    if top_logprobs is not None:
        options["top_logprobs"] = top_logprobs
    if null_target is not None and not stream:
        with pytest.raises(APIStatusError) as error:
            client.responses.create(**options)
        assert error.value.status_code == 500, error.value
        assert error.value.response.headers["content-type"].split(";")[0] == "application/json"
        assert error.value.response.json() == {"error": {
            "message": expected_message, "type": "server_error",
            "param": None, "code": "server_error",
        }}
        if database_path is not None:
            with closing(sqlite3.connect(database_path)) as store:
                assert store.execute("SELECT COUNT(*) FROM openai_responses").fetchone()[0] == 0
    else:
        response = client.responses.create(**options)
        if stream:
            events = list(response)
            expected_terminal = "response.failed" if null_target else "response.completed"
            assert events[-1].type == expected_terminal, [event.type for event in events]
            assert sum(event.type == expected_terminal for event in events) == 1
            deltas = [event for event in events if event.type == "response.output_text.delta"]
            assert deltas[0].delta == "A"
            if null_target:
                assert [event.delta for event in deltas] == ["A"]
                assert not any(event.type == "response.completed" for event in events)
            response = events[-1].response
        if null_target:
            assert response.status == "failed"
            assert response.output == []
            assert response.error.message == expected_message
        else:
            assert response.status == "completed"
            assert response.output_text == ("AHello" if stream else "Hello")
            logprob = response.output[0].content[0].logprobs[-1]
            assert logprob.bytes == list(b"Hello")
            assert logprob.top_logprobs[0].bytes == list(b"Hello")
        stored = client.responses.retrieve(response.id)
        assert stored.status == response.status
        assert stored.output == response.output
    assert len(captured) == 1, captured
    path, upstream = captured[0]
    assert path == "/v1/chat/completions"
    assert upstream["logprobs"] is True
    if top_logprobs is None:
        assert "top_logprobs" not in upstream
    else:
        assert upstream["top_logprobs"] == top_logprobs
    assert upstream["stream"] is stream

    if null_target is not None and top_logprobs is None:
        options.pop("include")
        options["store"] = False
        retried = client.responses.create(**options)
        if stream:
            events = list(retried)
            assert events[-1].type == "response.completed"
            retried = events[-1].response
        assert retried.status == "completed"
        assert retried.output_text == ("AHello" if stream else "Hello")
        assert not retried.output[0].content[0].logprobs
        assert len(captured) == 2, captured
        assert not captured[-1][1].get("logprobs")


@requires_vllm_compat
def test_include_logprobs_streaming(openai_client):
    """Verify the streaming include=message.output_text.logprobs scenario."""
    events = list(
        openai_client.responses.create(
            model=VLLM_MODEL,
            input="Which planet do humans live on? /no_think",
            stream=True,
            include=["message.output_text.logprobs"],
            store=False,
            max_output_tokens=64,
        )
    )

    deltas = [event for event in events if event.type == "response.output_text.delta"]
    assert deltas
    assert all(event.logprobs for event in deltas)

    completed = [event for event in events if event.type == "response.completed"]
    assert len(completed) == 1
    messages = [item for item in completed[0].response.output if item.type == "message"]
    assert len(messages) == 1
    assert messages[0].content[0].logprobs


@requires_vllm_compat
def test_response_extra_body_guided_choice(openai_client):
    """Verify the vLLM-specific structured_outputs.choice passthrough case."""
    response = openai_client.responses.create(
        model=VLLM_MODEL,
        input="Classify this sentence: I am feeling really sad today. /no_think",
        stream=False,
        extra_body={"structured_outputs": {"choice": ["joy", "sadness"]}},
        store=False,
        max_output_tokens=16,
    )

    assert response.output_text.strip() in {"joy", "sadness"}


def _create_short_response(openai_client, **options):
    return openai_client.responses.create(
        model=VLLM_MODEL,
        input="Say exactly: RESPONSES-COVERAGE-OK /no_think",
        temperature=0,
        max_output_tokens=64,
        **options,
    )


@requires_vllm_compat
def test_openai_response_with_prompt_cache_key_streaming(openai_client):
    """Verify the streaming prompt_cache_key response-shape scenario."""
    cache_key = "responses-coverage-streaming-cache"
    events = list(
        _create_short_response(
            openai_client,
            prompt_cache_key=cache_key,
            stream=True,
            store=False,
        )
    )

    terminal = _assert_stream_contract(events)
    assert events[0].response.prompt_cache_key == cache_key
    assert terminal.prompt_cache_key == cache_key


@requires_vllm_compat
def test_openai_response_with_prompt_cache_key_and_previous_response(openai_client):
    """Verify the prompt_cache_key plus previous_response_id scenario."""
    cache_key = "responses-coverage-continuation-cache"
    first = _create_short_response(
        openai_client,
        prompt_cache_key=cache_key,
        store=True,
    )
    second = _create_short_response(
        openai_client,
        prompt_cache_key=cache_key,
        previous_response_id=first.id,
        store=False,
    )

    assert first.prompt_cache_key == cache_key
    assert second.prompt_cache_key == cache_key
    assert second.previous_response_id == first.id


@requires_vllm_compat
def test_openai_response_with_truncation_disabled_streaming(openai_client):
    """Verify the streaming truncation response-shape scenario."""
    events = list(
        _create_short_response(
            openai_client,
            truncation="disabled",
            stream=True,
            store=False,
        )
    )

    terminal = _assert_stream_contract(events)
    assert events[0].response.truncation == "disabled"
    assert terminal.truncation == "disabled"


@pytest.mark.xfail(
    strict=True,
    reason="native Responses currently reports the default top_p instead of the requested value",
)
@requires_vllm_compat
def test_openai_response_with_top_p_streaming(openai_client):
    """Verify the streaming top_p response-shape scenario."""
    events = list(
        _create_short_response(
            openai_client,
            top_p=0.8,
            stream=True,
            store=False,
        )
    )

    terminal = _assert_stream_contract(events)
    assert events[0].response.top_p == 0.8
    assert terminal.top_p == 0.8


@pytest.mark.xfail(
    strict=True,
    reason="native Responses currently reports the default top_p instead of the requested value",
)
@requires_vllm_compat
def test_openai_response_with_top_p_and_previous_response(openai_client):
    """Verify the top_p plus previous_response_id scenario."""
    first = _create_short_response(openai_client, top_p=0.7, store=True)
    second = _create_short_response(
        openai_client,
        top_p=0.7,
        previous_response_id=first.id,
        store=False,
    )

    assert first.top_p == 0.7
    assert second.top_p == 0.7
    assert second.previous_response_id == first.id


@requires_vllm_compat
def test_openai_response_with_parallel_tool_calls_disabled_streaming(openai_client):
    """Verify the streaming parallel_tool_calls=false shape scenario."""
    events = list(
        _create_short_response(
            openai_client,
            parallel_tool_calls=False,
            stream=True,
            store=False,
        )
    )

    terminal = _assert_stream_contract(events)
    assert events[0].response.parallel_tool_calls is False
    assert terminal.parallel_tool_calls is False


@requires_vllm_compat
def test_openai_response_with_parallel_tool_calls_and_previous_response(openai_client):
    """Verify the parallel_tool_calls plus continuation scenario."""
    first = _create_short_response(
        openai_client,
        parallel_tool_calls=False,
        store=True,
    )
    second = _create_short_response(
        openai_client,
        parallel_tool_calls=False,
        previous_response_id=first.id,
        store=False,
    )

    assert first.parallel_tool_calls is False
    assert second.parallel_tool_calls is False
    assert second.previous_response_id == first.id


def test_openai_response_with_stream_options_includes_usage(openai_client):
    """Verify the streaming stream_options and usage scenario."""
    events = list(
        _create_short_response(
            openai_client,
            stream=True,
            stream_options={"include_obfuscation": True},
            store=False,
        )
    )

    terminal = _assert_stream_contract(events)
    assert terminal.usage is not None
    assert terminal.usage.total_tokens > 0


def test_openai_response_with_stream_options_non_streaming(openai_client):
    """Verify the finite stream_options acceptance scenario."""
    response = _create_short_response(
        openai_client,
        stream_options={"include_obfuscation": True},
        store=False,
    )

    assert response.object == "response"
    assert response.status == "completed"
    messages = [item for item in response.output if item.type == "message"]
    assert len(messages) == 1
    assert messages[0].content
    assert messages[0].content[0].type == "output_text"
    _assert_usage(response.usage)


def test_openai_response_with_stream_options_and_previous_response(openai_client):
    """Verify the streaming stream_options plus continuation scenario."""
    first = _create_short_response(openai_client, store=True)
    events = list(
        _create_short_response(
            openai_client,
            previous_response_id=first.id,
            stream=True,
            stream_options={"include_obfuscation": True},
            store=False,
        )
    )

    terminal = _assert_stream_contract(events)
    assert terminal.previous_response_id == first.id
    assert terminal.usage is not None


@requires_vllm_compat
def test_invalid_model_raises_not_found_error(openai_client):
    """Verify the SDK exception contract for an unknown model."""
    with pytest.raises(NotFoundError) as exc_info:
        openai_client.responses.create(
            model="nonexistent-model-responses-coverage",
            input="Hello",
        )

    assert exc_info.value.status_code == 404, "unknown model must return 404"


@pytest.mark.xfail(
    strict=True,
    reason="max_tool_calls=0 is not yet rejected at the Responses boundary",
)
def test_invalid_max_tool_calls_raises_bad_request(openai_client):
    """Verify the max_tool_calls lower-bound error scenario."""
    with pytest.raises(BadRequestError) as exc_info:
        openai_client.responses.create(
            model=VLLM_MODEL,
            input="Search for news",
            tools=[{"type": "web_search"}],
            max_tool_calls=0,
        )

    assert exc_info.value.status_code == 400, "max_tool_calls=0 must return 400"
    assert "max_tool_calls" in str(exc_info.value).lower(), "error must name max_tool_calls"


@requires_vllm_compat
def test_invalid_temperature_raises_bad_request(openai_client):
    """Verify propagation of the backend's sampling-temperature validation."""
    with pytest.raises(BadRequestError) as exc_info:
        openai_client.responses.create(
            model=VLLM_MODEL,
            input="Hello",
            temperature=-1.0,
        )

    assert exc_info.value.status_code == 400, "invalid temperature must return 400"
    assert "temperature" in str(exc_info.value).lower(), "error must name temperature"


@requires_vllm_compat
def test_invalid_tool_choice_raises_bad_request(openai_client):
    """Verify the invalid tool_choice error scenario."""
    with pytest.raises(BadRequestError) as exc_info:
        openai_client.responses.create(
            model=VLLM_MODEL,
            input="Hello",
            tools=[
                {
                    "type": "function",
                    "name": "test_tool",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
            tool_choice="invalid_choice",
        )

    assert exc_info.value.status_code == 400, "invalid tool_choice must return 400"
    assert "tool_choice" in str(exc_info.value).lower(), "error must name tool_choice"


@pytest.fixture(scope="module")
def nullable_function_tool_env(tmp_path_factory, request):
    """Run the shipped Chat bridge against a controlled strict Chat backend."""
    class StrictChatHandler(BaseHTTPRequestHandler):
        recorded: ClassVar[list[tuple[str, dict]]] = []

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.recorded.append((self.path, body))
            function = body["tools"][0]["function"]
            invalid = any(
                field in function and function[field] is None
                for field in ("description", "parameters")
            )
            completion = {
                "id": "chatcmpl-nullable-tools", "object": "chat.completion",
                "created": 0, "model": "synthetic-chat-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
            if invalid:
                payload = json.dumps({"error": {
                    "type": "invalid_request_error", "message": "Null Chat function fields",
                }}).encode()
                content_type = "application/json"
            elif body.get("stream"):
                chunks = [
                    {**completion, "object": "chat.completion.chunk", "usage": None, "choices": [{
                        "index": 0, "delta": {"role": "assistant", "content": "Hello"},
                        "finish_reason": None,
                    }]},
                    {**completion, "object": "chat.completion.chunk", "usage": None, "choices": [{
                        "index": 0, "delta": {}, "finish_reason": "stop",
                    }]},
                    {**completion, "object": "chat.completion.chunk", "choices": []},
                ]
                payload = ("".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
                           + "data: [DONE]\n\n").encode()
                content_type = "text/event-stream"
            else:
                payload = json.dumps(completion).encode()
                content_type = "application/json"
            self.send_response(400 if invalid else 200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), StrictChatHandler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()

    def stop_server():
        server.shutdown()
        worker.join()
        server.server_close()

    request.addfinalizer(stop_server)
    directory = tmp_path_factory.mktemp("nullable-function-tools")
    port = _free_port()
    config = (Path(__file__).resolve().parents[4]
              / "examples/configs/openai/responses/responses-to-chat-completions.yaml").read_text()
    config = config.replace("127.0.0.1:8080", f"127.0.0.1:{port}")
    config = config.replace("127.0.0.1:3001", f"127.0.0.1:{server.server_port}")
    config = _patch_store_backend(config, str(directory / "responses.db"))
    config_path = _persist_config(config)
    request.addfinalizer(lambda: os.unlink(config_path))
    log_path = str(directory / "proxy.log")
    with open(log_path, "w") as log:
        proc = subprocess.Popen([_find_binary(), "-c", str(config_path)], stdout=log, stderr=log)
        try:
            _wait_for_proxy(port, proc, log_path)
            with OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="fixture", max_retries=0) as client:
                yield client, StrictChatHandler.recorded
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


@qualification_profile("supporting")
@pytest.mark.parametrize("uid", [0, 1000], ids=["root", "non-root"])
@pytest.mark.parametrize(
    "database_url", ["", "postgres://test:test@127.0.0.1:3001/responses"], ids=["sqlite", "postgres"],
)
@pytest.mark.parametrize("startup_failure", [False, True], ids=["started", "startup-failed"])
def test_nullable_function_tool_fixture_inherits_runner_mode(
    tmp_path_factory, monkeypatch, uid, database_url, startup_failure,
):
    monkeypatch.setattr(os, "geteuid", lambda: uid)
    monkeypatch.setattr(sys.modules[__name__], "DATABASE_URL", database_url)
    monkeypatch.setattr(sys.modules[__name__], "_find_binary", lambda: "praxis-ai")
    configs = []
    finalizers = []
    fixture_request = Mock()
    fixture_request.addfinalizer.side_effect = finalizers.append

    def launch_proxy(argv, **kwargs):
        config_path = Path(argv[2])
        configs.append(config_path)
        config = config_path.read_text()
        if uid == 0:
            assert config.count("allow_root: true") == 1, config
        else:
            assert "allow_root:" not in config, config
        if database_url:
            assert "backend: postgres" in config, config
            assert f'database_url: "{database_url}"' in config, config
        else:
            assert "backend: sqlite" in config, config
        return Mock()

    def wait_for_proxy(*args):
        if startup_failure:
            raise RuntimeError("simulated proxy startup failure")

    monkeypatch.setattr(subprocess, "Popen", launch_proxy)
    monkeypatch.setattr(sys.modules[__name__], "_wait_for_proxy", wait_for_proxy)
    fixture = nullable_function_tool_env.__wrapped__(tmp_path_factory, fixture_request)
    try:
        if startup_failure:
            with pytest.raises(RuntimeError, match="simulated proxy startup failure"):
                next(fixture)
        else:
            next(fixture)
        assert len(configs) == 1
        assert configs[0].is_file()
    finally:
        fixture.close()
        for finalizer in reversed(finalizers):
            finalizer()
    assert not configs[0].exists(), "the fixture must remove its temporary config after teardown"


@qualification_profile("supporting")
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("fields,expected", [
    ({}, {}),
    ({"description": None}, {}),
    ({"parameters": None}, {}),
    ({"description": None, "parameters": {}}, {"parameters": {}}),
    ({"description": "Look up a value", "parameters": None}, {"description": "Look up a value"}),
    ({"description": None, "parameters": None}, {}),
    ({"description": None, "parameters": None, "strict": None}, {"strict": None}),
    ({"description": "", "parameters": {}, "strict": False},
     {"description": "", "parameters": {}, "strict": False}),
    ({"description": "Look up a value", "parameters": {
        "type": "object", "properties": {"value": {"type": ["string", "null"], "default": None}},
    }, "strict": True},
     {"description": "Look up a value", "parameters": {
        "type": "object", "properties": {"value": {"type": ["string", "null"], "default": None}},
    }, "strict": True}),
])
def test_function_tool_nullable_fields_sdk(nullable_function_tool_env, fields, expected, stream):
    """#2482: valid nullable Responses tools reach strict Chat backends in both modes."""
    client, recorded = nullable_function_tool_env
    request_start = len(recorded)
    result = client.responses.create(
        model="synthetic-chat-model", input="Hello", store=True, stream=stream,
        tools=[{"type": "function", "name": "lookup", **fields}],
    )
    if stream:
        with result:
            responses = [event.response for event in result if event.type == "response.completed"]
        assert len(responses) == 1
        response = responses[0]
    else:
        response = result
    assert response.status == "completed"
    assert response.output_text == "Hello"
    assert len(recorded) == request_start + 1
    path, forwarded = recorded[request_start]
    assert path == "/v1/chat/completions"
    assert forwarded["tools"] == [{"type": "function", "function": {"name": "lookup", **expected}}]
    persisted = client.responses.retrieve(response.id)
    assert persisted.model_dump()["tools"] == response.model_dump()["tools"]
    assert persisted.tools[0].description == fields.get("description")
    assert persisted.tools[0].parameters == fields.get("parameters")


def test_null_tool_choice_succeeds_sdk(chat_streaming_client):
    """Verify null is omitted upstream and normalized to auto for the client."""
    request_start = len(SimulatorBackendHandler.recorded_requests)
    response = chat_streaming_client.responses.create(
        model=CHAT_TRANSLATION_MODEL,
        input="Hello",
        tools=[
            {
                "type": "function",
                "name": "test_tool",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
        tool_choice=None,
    )
    assert response.status == "completed"
    assert response.tool_choice == "auto"

    if VLLM_TEST_BACKEND == "simulator":
        recorded = [
            body
            for path, body in SimulatorBackendHandler.recorded_requests[request_start:]
            if path.rstrip("/").endswith("/v1/chat/completions")
        ]
        assert len(recorded) == 1, recorded
        translated = recorded[0]
        assert "tool_choice" not in translated, translated
        assert translated["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "test_tool",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]


@pytest.mark.skipif(
    VLLM_TEST_BACKEND != "simulator",
    reason="uses the simulator's scripted Chat stream",
)
@pytest.mark.parametrize("include_obfuscation", [None, True, False])
def test_translated_stream_obfuscation(chat_streaming_client, include_obfuscation):
    options = (
        {} if include_obfuscation is None
        else {"stream_options": {"include_obfuscation": include_obfuscation}}
    )
    with chat_streaming_client.responses.with_streaming_response.create(
        model=CHAT_TRANSLATION_MODEL,
        input="STREAM-SERVICE-TIER-1549",
        store=False,
        stream=True,
        **options,
    ) as stream:
        wire = b"".join(stream.iter_bytes())

    events = []
    for frame in wire.split(b"\n\n"):
        for line in frame.splitlines():
            if line.startswith(b"data: "):
                events.append((json.loads(line.removeprefix(b"data: ")), len(frame) + 2))

    assert events[-1][0]["type"] == "response.completed"
    deltas = [(event, size) for event, size in events if event["type"] == "response.output_text.delta"]
    assert deltas
    for event, size in deltas:
        if include_obfuscation is False:
            assert "obfuscation" not in event
        else:
            assert 1 <= len(event["obfuscation"]) <= 64
            assert size % 64 == 0
    assert all("obfuscation" not in event for event, _ in events if not event["type"].endswith(".delta"))


def test_translated_stream_rejects_non_boolean_obfuscation(chat_streaming_client):
    with pytest.raises(openai.BadRequestError, match=r"stream_options\.include_obfuscation"):
        chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="STREAM-SERVICE-TIER-1549",
            store=False,
            stream=True,
            extra_body={"stream_options": {"include_obfuscation": "false"}},
        )


@pytest.mark.skipif(
    VLLM_TEST_BACKEND != "simulator",
    reason="the service-tier provider response is deterministically scripted",
)
def test_streaming_service_tier_snapshot_uses_provider_value(chat_streaming_client):
    """Opening and terminal snapshots agree on the provider service tier."""
    request_start = len(SimulatorBackendHandler.recorded_requests)
    events = list(
        chat_streaming_client.responses.create(
            model=CHAT_TRANSLATION_MODEL,
            input="STREAM-SERVICE-TIER-1549",
            service_tier="auto",
            store=False,
            stream=True,
        )
    )

    snapshots = [
        event.response
        for event in events
        if event.type in {"response.created", "response.in_progress", "response.completed"}
    ]
    event_types = [event.type for event in events]
    assert event_types.count("response.created") == 1, event_types
    assert event_types.count("response.in_progress") == 1, event_types
    assert len(snapshots) == 3, event_types
    assert all(response.service_tier == "scale" for response in snapshots)

    recorded = [
        body
        for path, body in SimulatorBackendHandler.recorded_requests[request_start:]
        if path.rstrip("/").endswith("/v1/chat/completions")
    ]
    assert len(recorded) == 1, recorded
    assert recorded[0]["service_tier"] == "auto", recorded[0]


@pytest.mark.parametrize(
    "choice_case,tool_choice,with_tools",
    [
        pytest.param("null", None, True, id="null-with-tools"),
        pytest.param("null", None, False, id="null-without-tools"),
        pytest.param("omitted", None, True, id="omitted-with-tools"),
        pytest.param("omitted", None, False, id="omitted-without-tools"),
        pytest.param("value", "none", True, id="none-with-tools"),
        pytest.param("value", "none", False, id="none-without-tools"),
        pytest.param("value", "auto", True, id="auto-with-tools"),
        pytest.param("value", "auto", False, id="auto-without-tools"),
        pytest.param(
            "value",
            {"type": "function", "name": "test_tool"},
            True,
            id="forced-function-with-tools",
        ),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
@requires_vllm_compat
def test_valid_tool_choice_variants_raw_http(
    chat_streaming_client, choice_case, tool_choice, with_tools, stream
):
    """Verify translated tool_choice variants in buffered and streaming modes."""
    body = {
        "model": CHAT_TRANSLATION_MODEL,
        "input": "Hello",
        "stream": stream,
    }
    if choice_case != "omitted":
        body["tool_choice"] = tool_choice
    if with_tools:
        body["tools"] = [
            {
                "type": "function",
                "name": "test_tool",
                "parameters": {"type": "object", "properties": {}},
            }
        ]

    raw = httpx.post(
        f"{str(chat_streaming_client.base_url).rstrip('/')}/responses",
        headers={"Authorization": "Bearer test", **TRUSTED_OWNER_HEADERS},
        json=body,
        timeout=30,
    )
    assert raw.status_code == 200, (
        f"Failed for case={choice_case}, choice={tool_choice}, "
        f"tools={with_tools}, stream={stream}: {raw.text}"
    )

    expected_choice = "auto" if choice_case in {"null", "omitted"} else tool_choice
    if not stream:
        data = raw.json()
        assert data["tool_choice"] == expected_choice
    else:
        # Check that emitted SSE response objects carry normalized tool_choice
        for line in raw.text.splitlines():
            if line.startswith("data: "):
                try:
                    event = json.loads(line[6:])
                    if isinstance(event, dict) and "response" in event:
                        assert event["response"]["tool_choice"] == expected_choice
                except json.JSONDecodeError:
                    pass


@pytest.mark.parametrize(
    "malformed_choice",
    [
        42,
        {"name": "test_tool"},  # missing "type" discriminator
        "invalid_choice",
    ],
)
@pytest.mark.parametrize("stream", [False, True])
@requires_vllm_compat
def test_malformed_tool_choice_variants_raw_http(
    chat_streaming_client, malformed_choice, stream
):
    """Verify malformed tool_choice variants return 400 over raw HTTP in buffered and streaming modes."""
    raw = httpx.post(
        f"{str(chat_streaming_client.base_url).rstrip('/')}/responses",
        headers={"Authorization": "Bearer test", **TRUSTED_OWNER_HEADERS},
        json={
            "model": CHAT_TRANSLATION_MODEL,
            "input": "Hello",
            "tools": [
                {
                    "type": "function",
                    "name": "test_tool",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
            "tool_choice": malformed_choice,
            "stream": stream,
        },
        timeout=30,
    )
    assert raw.status_code == 400, "malformed tool_choice must return 400"
    assert (
        "tool_choice" in raw.text.lower() or "invalid" in raw.text.lower()
    ), "error must identify the invalid tool_choice"


# ---------------------------------------------------------------------------
# openai_file_resolve outbound-chain (fully stubbed upstreams; no vLLM/OGX)
# ---------------------------------------------------------------------------

_FILE_RESOLVE_CONTENT = b"Hello, world!"
_FILE_RESOLVE_B64 = "SGVsbG8sIHdvcmxkIQ=="  # base64("Hello, world!")
_FILE_RESOLVE_ID = "test-file-123"
# The filename carries a .pdf extension so the full-flow ``openai_doc_extract``
# filter (absent from the retired isolated config) classifies the resolved
# content as a non-text-safe MIME and skips it (on_unsupported: continue),
# leaving the inlined ``file_data`` base64 intact for the assertions below. A
# text extension would make doc_extract rewrite the part into input_text.
_FILE_RESOLVE_METADATA = json.dumps(
    {
        "id": _FILE_RESOLVE_ID,
        "object": "file",
        "bytes": len(_FILE_RESOLVE_CONTENT),
        "created_at": 1750000000,
        "filename": "test.pdf",
        "purpose": "user_data",
    }
).encode()

# Minimal Responses object the OpenAI SDK can deserialize, so the stubbed
# inference backend can stand in for vLLM. Shape mirrors
# fixtures/inference/recordings/vllm/responses/native-basic-nonstream.json.
_FILE_RESOLVE_STUB_RESPONSE = {
    "id": "resp_file_resolve_stub",
    "object": "response",
    "created_at": 0,
    "model": "gpt-4.1",
    "status": "completed",
    "error": None,
    "incomplete_details": None,
    "instructions": None,
    "max_output_tokens": None,
    "metadata": {},
    "parallel_tool_calls": True,
    "previous_response_id": None,
    "temperature": 1.0,
    "tool_choice": "none",
    "tools": [],
    "top_p": 1.0,
    "output": [
        {
            "id": "msg_file_resolve_stub",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}


class _FilesApiStubHandler(BaseHTTPRequestHandler):
    """Files API stub for `file_id` callouts.

    Answers metadata and content only when the full-flow outbound chain
    re-projected the trusted owner identity onto the callout
    (``x-tenant-id``/``x-user-id`` via project_state_owner_headers) AND injected
    the ``ogx_files`` credential (``Authorization: Bearer test``), so a resolved
    file proves both the bound outbound pipeline executed and the credential was
    injected. Captures the re-projected identity and credential of every callout
    for the assertions below.
    """

    callout_headers: ClassVar[list[dict[str, str | None]]] = []
    content_type: ClassVar[str] = "application/pdf"
    metadata: ClassVar[bytes] = _FILE_RESOLVE_METADATA
    callout_paths: ClassVar[list[str]] = []

    def do_GET(self):
        identity = {
            "x-tenant-id": self.headers.get("x-tenant-id"),
            "x-user-id": self.headers.get("x-user-id"),
            "authorization": self.headers.get("Authorization"),
        }
        type(self).callout_headers.append(identity)
        type(self).callout_paths.append(self.path)
        if (
            identity["x-tenant-id"] != TRUSTED_OWNER_HEADERS["x-auth-tenant"]
            or identity["x-user-id"] != TRUSTED_OWNER_HEADERS["x-auth-user"]
            or identity["authorization"] != "Bearer test"
        ):
            self.send_response(403)
            self.end_headers()
            return
        if self.path == f"/ogx/v1/files/{_FILE_RESOLVE_ID}/content":
            body, ctype = _FILE_RESOLVE_CONTENT, type(self).content_type
        elif self.path == f"/ogx/v1/files/{_FILE_RESOLVE_ID}":
            body, ctype = type(self).metadata, "application/json"
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass


class _FileUrlStubHandler(BaseHTTPRequestHandler):
    """Client-controlled `file_url` stub.

    Serves content only when the re-projected owner identity is ABSENT, proving
    the credentialed outbound chain never runs for client-supplied URLs (the
    credential-free resolver downloads with an empty header map). Serves an
    ``application/pdf`` content type so the full-flow ``openai_doc_extract``
    filter leaves the inlined data URI intact for the assertions below.
    """

    requests: ClassVar[int] = 0
    content_type: ClassVar[str] = "application/pdf"

    def do_GET(self):
        type(self).requests += 1
        # The credential-free resolver downloads client-supplied file_url targets
        # with an EMPTY header map. Reject if the re-projected owner identity
        # (x-tenant-id/x-user-id) OR any credential (the ogx_files Authorization
        # or the raw x-user-ogx-key secret) leaks onto this request, so a
        # regression that routes file_url through the credentialed outbound chain
        # fails here instead of silently serving content.
        leaked = [
            name
            for name in (
                "x-auth-tenant",
                "x-auth-user",
                "x-tenant-id",
                "x-user-id",
                "authorization",
                "x-user-ogx-key",
                "x-user-mcp-key",
                "x-mcp-authorized",
            )
            if self.headers.get(name) is not None
        ]
        if leaked:
            self.send_response(403)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", type(self).content_type)
        self.send_header("Content-Length", str(len(_FILE_RESOLVE_CONTENT)))
        self.end_headers()
        self.wfile.write(_FILE_RESOLVE_CONTENT)

    def log_message(self, fmt, *args):
        pass


class _FileResolveBackendHandler(BaseHTTPRequestHandler):
    """Capturing inference backend: records the forwarded Responses body."""

    captured: ClassVar[list[dict]] = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        try:
            type(self).captured.append(json.loads(body))
        except json.JSONDecodeError:
            pass
        payload = json.dumps(_FILE_RESOLVE_STUB_RESPONSE).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt, *args):
        pass


@pytest.fixture()
def file_resolve_stub_env(tmp_path_factory, request, weather_server, clock_server):
    """Function-scoped file-resolve proxy with fully stubbed upstreams.

    Needs only the compiled binary — no vLLM and no OGX — so it exercises the
    full-flow ``openai_file_resolve`` outbound-chain flow through the OpenAI SDK.
    The files stub serves the files-api cluster. The inference stub stands
    in for the native Responses backend. Yields
    ``(client, files_stub, backend, file_url)``.
    """
    _FilesApiStubHandler.callout_headers = []
    _FilesApiStubHandler.callout_paths = []
    _FileUrlStubHandler.requests = 0
    _FileResolveBackendHandler.captured = []

    servers = []
    for handler in (
        _FilesApiStubHandler,
        _FileResolveBackendHandler,
        _FileUrlStubHandler,
    ):
        # Keep each ephemeral port bound instead of probing and releasing it.
        server = HTTPServer(("127.0.0.1", 0), handler)
        request.addfinalizer(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        request.addfinalizer(server.shutdown)
        servers.append(server)
    files_port, backend_port, file_url_port = (
        server.server_port for server in servers
    )

    port = _free_port()
    db_dir = tmp_path_factory.mktemp("file-resolve-stub")
    db_path = str(db_dir / "responses.db")
    log_path = str(db_dir / "praxis.log")
    log_file = open(log_path, "w")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=f"127.0.0.1:{backend_port}",
        ogx_endpoint=f"127.0.0.1:{files_port}",
        files_api_path="/ogx/",
        file_url_origin=f"http://127.0.0.1:{file_url_port}",
        mcp_endpoint=weather_server.url,
        clock_mcp_endpoint=clock_server.url,
    )
    if getattr(request, "param", "continue") == "reject":
        config_file = Path(config_path)
        config = config_file.read_text()
        marker = "      - filter: openai_doc_extract\n        allow_pre_security_callout: true\n        on_unsupported: continue"
        assert config.count(marker) == 1
        config_file.write_text(config.replace(marker, marker.removesuffix("continue") + "reject"))
    started = False
    proc = subprocess.Popen(
        [_find_binary(), "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        client = _make_openai_client(
            port,
            default_headers={
                **TRUSTED_OWNER_HEADERS,
                **TRUSTED_MCP_HEADERS,
                "x-user-ogx-key": "Bearer test",
            },
            timeout=60,
        )
        yield (
            client,
            _FilesApiStubHandler,
            _FileResolveBackendHandler,
            f"http://127.0.0.1:{file_url_port}/document.txt",
        )
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== File-resolve Praxis logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


class TestFileResolveOutboundChain:
    """SDK coverage for the openai_file_resolve outbound-chain callout."""

    @pytest.mark.parametrize("file_resolve_stub_env", ["continue", "reject"], indirect=True)
    @pytest.mark.parametrize("filename", [{}, {"filename": None}, {"filename": "custom.txt"}])
    @pytest.mark.parametrize("reference", ["file_id", "file_url"])
    def test_function_output_file_filename_fallback(
        self, file_resolve_stub_env, monkeypatch, filename, reference
    ):
        """#2167: a nullable function-result filename must use the resolved name."""
        client, files_stub, backend, file_url = file_resolve_stub_env
        metadata = json.loads(_FILE_RESOLVE_METADATA)
        metadata["filename"] = "notes.txt"
        monkeypatch.setattr(files_stub, "metadata", json.dumps(metadata).encode())
        monkeypatch.setattr(files_stub, "content_type", "text/plain")
        monkeypatch.setattr(_FileUrlStubHandler, "content_type", "text/plain")

        response = client.responses.create(
            model="gpt-4.1",
            input=[
                {
                    "type": "function_call", "call_id": "call_file",
                    "name": "retrieve", "arguments": "{}",
                },
                {
                    "type": "function_call_output", "call_id": "call_file",
                    "output": [{
                        "type": "input_file",
                        reference: _FILE_RESOLVE_ID if reference == "file_id" else file_url,
                        "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"},
                        **filename,
                    }],
                },
            ],
            store=False,
        )

        assert response.status == "completed"
        assert len(backend.captured) == 1, backend.captured
        output = backend.captured[0]["input"][1]["output"]
        source = filename.get("filename") or (
            "notes.txt" if reference == "file_id" else "document.txt"
        )
        assert output == [{
            "type": "input_text",
            "text": f"[Source: {source}]\n{_FILE_RESOLVE_CONTENT.decode()}",
            "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"},
        }], "missing and null filenames must both extract the resolved text"
        assert len(files_stub.callout_headers) == (2 if reference == "file_id" else 0), (
            "only file IDs must fetch metadata and content through the Files API"
        )
        assert _FileUrlStubHandler.requests == (1 if reference == "file_url" else 0), (
            "only file URLs must use the credential-free download path"
        )

    def test_file_id_resolved_via_outbound_chain_not_file_url(
        self, file_resolve_stub_env
    ):
        """SDK analogue of the Rust functional test
        ``example_config_outbound_chain_runs_for_file_id_not_file_url``.

        One request carries both a ``file_id`` and a client ``file_url``. The
        Files API stub answers only when the outbound chain re-projected the
        owner identity (``x-tenant-id``/``x-user-id``); the ``file_url`` stub
        answers only when it did not. A single completed response with both parts
        inlined therefore proves the credentialed outbound chain ran for the
        ``file_id`` callout but never for the client-controlled ``file_url``
        download.
        """
        client, files_stub, backend, file_url = file_resolve_stub_env

        response = client.responses.create(
            model="gpt-4.1",
            input=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_file", "file_id": _FILE_RESOLVE_ID},
                        {"type": "input_file", "file_url": file_url},
                        {"type": "input_text", "text": "summarize"},
                    ],
                }
            ],
            store=False,
        )

        assert response.status == "completed"
        assert len(backend.captured) == 1, backend.captured
        content = backend.captured[0]["input"][0]["content"]

        # file_id inlined as raw base64 file_data (the outbound chain ran).
        assert content[0]["file_data"] == _FILE_RESOLVE_B64, content
        assert "file_id" not in content[0], content

        # file_url inlined as a data URI (the outbound chain did NOT run for it).
        assert content[1]["file_data"] == (
            f"data:application/pdf;base64,{_FILE_RESOLVE_B64}"
        ), content

        # Every Files API callout carried the re-projected owner identity and the
        # injected ogx_files credential, proving the credentialed outbound chain
        # ran for the file_id callout.
        assert files_stub.callout_paths == [
            f"/ogx/v1/files/{_FILE_RESOLVE_ID}",
            f"/ogx/v1/files/{_FILE_RESOLVE_ID}/content",
        ]
        assert files_stub.callout_headers, "Files API stub should receive callouts"
        assert all(
            h["x-tenant-id"] == TRUSTED_OWNER_HEADERS["x-auth-tenant"]
            and h["x-user-id"] == TRUSTED_OWNER_HEADERS["x-auth-user"]
            and h["authorization"] == "Bearer test"
            for h in files_stub.callout_headers
        ), files_stub.callout_headers

    def test_repeated_file_references_reuse_source_specific_cache(
        self, file_resolve_stub_env
    ):
        client, files_stub, backend, file_url = file_resolve_stub_env

        response = client.responses.create(
            model="gpt-4.1",
            input=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_file", "file_id": _FILE_RESOLVE_ID},
                        {"type": "input_file", "file_id": _FILE_RESOLVE_ID},
                        {"type": "input_file", "file_url": file_url},
                        {"type": "input_file", "file_url": file_url},
                    ],
                }
            ],
            store=False,
        )

        assert response.status == "completed", "file resolution should complete"
        assert len(backend.captured) == 1, "one Responses request should reach the backend"
        content = backend.captured[0]["input"][0]["content"]
        assert [part["file_data"] for part in content] == [
            _FILE_RESOLVE_B64,
            _FILE_RESOLVE_B64,
            f"data:application/pdf;base64,{_FILE_RESOLVE_B64}",
            f"data:application/pdf;base64,{_FILE_RESOLVE_B64}",
        ], "repeated file IDs and URLs should inline in input order"
        assert len(files_stub.callout_headers) == 2, (
            "one metadata and one content fetch should serve both file_id parts"
        )
        assert _FileUrlStubHandler.requests == 1, (
            "repeated file_url parts should share one fetch"
        )

    @pytest.mark.parametrize("reference", ["file_id", "file_url"])
    def test_file_resolution_preserves_member_order(
        self, file_resolve_stub_env, reference
    ):
        client, _, backend, file_url = file_resolve_stub_env
        part = {
            reference: _FILE_RESOLVE_ID if reference == "file_id" else file_url,
            "type": "input_file",
            "filename": "client.pdf",
            "opaque": {"z": 1, "a": 2},
        }
        response = client.responses.create(
            model="gpt-4.1",
            input=[{"content": [part], "role": "user", "type": "message"}],
            store=False,
        )
        assert response.status == "completed"
        assert len(backend.captured) == 1
        actual = backend.captured[0]["input"][0]["content"][0]
        assert list(actual) == ["type", "filename", "opaque", "file_data"]
        assert actual["filename"] == "client.pdf"
        assert list(actual["opaque"]) == ["z", "a"]
        assert actual["file_data"].endswith(_FILE_RESOLVE_B64)

    def test_mcp_resolution_preserves_request_and_tool_order(
        self, file_resolve_stub_env
    ):
        client, _, backend, _ = file_resolve_stub_env
        sent = []

        def capture_request(request):
            sent.append(json.loads(request.content))

        tools = [
            {
                "type": "function", "name": name,
                "parameters": {
                    "type": "object",
                    "properties": {"z": {"type": "string"}, "a": {"type": "number"}},
                },
            }
            for name in ["zebra", "alpha"]
        ]
        tools.append({
            "type": "mcp", "server_label": "weather",
            "connector_id": "trusted-mcp", "require_approval": "never",
        })
        with httpx.Client(event_hooks={"request": [capture_request]}) as transport:
            response = client.with_options(http_client=transport).responses.create(
                model="gpt-4.1", input="hello", tools=tools, store=False,
                tool_choice={"type": "mcp", "server_label": "weather", "name": "weather_get_weather"},
                metadata={"z": "last", "a": "first"},
                extra_body={"extra": {"z": 1, "a": 2}},
            )
        assert response.status == "completed"
        assert len(sent) == len(backend.captured) == 1
        before, after = sent[0], backend.captured[0]
        assert [key for key in before if key in after] == [
            key for key in after if key in before
        ]
        assert after["tools"][:2] == tools[:2]
        assert [tool["name"] for tool in after["tools"][:2]] == ["zebra", "alpha"]
        for tool in after["tools"][:2]:
            assert list(tool["parameters"]["properties"]) == ["z", "a"]
        assert list(after["metadata"]) == ["z", "a"]
        assert list(after["extra"]) == ["z", "a"]
        assert after["tool_choice"] == {"type": "function", "name": "weather__weather_get_weather"}
        assert any(
            tool.get("type") == "function" and tool.get("name") == "weather__weather_get_weather"
            for tool in after["tools"]
        ), "the selected MCP function definition must reach the backend"

    def test_deferred_mcp_sanitization_preserves_public_member_order(
        self, file_resolve_stub_env
    ):
        client, _, backend, _ = file_resolve_stub_env
        tool = {
            "type": "mcp", "connector_id": "trusted-mcp",
            "server_label": "weather", "defer_loading": True,
            "server_description": "weather lookup", "allowed_callers": ["assistant"],
            "allowed_tools": ["weather_get_weather"], "require_approval": "never",
        }
        response = client.responses.create(
            model="gpt-4.1", input="hello", store=False,
            tools=[{"type": "tool_search"}, tool],
        )
        assert response.status == "completed"
        assert len(backend.captured) == 1
        actual = backend.captured[0]["tools"][1]
        assert list(actual) == [key for key in tool if key != "connector_id"]
        assert actual == {key: value for key, value in tool.items() if key != "connector_id"}

    def test_file_url_rejects_cloud_metadata(self, file_resolve_stub_env):
        """Private-origin opt-ins must not grant access to metadata services."""
        client, _, backend, _ = file_resolve_stub_env
        path_secret = "PATH_BEARER_SECRET"

        with pytest.raises(PermissionDeniedError) as exc_info:
            client.responses.create(
                model="gpt-4.1",
                input=[
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {
                                "type": "input_file",
                                "file_url": (
                                    "http://169.254.169.254/"
                                    f"{path_secret}/latest/meta-data/"
                                ),
                            }
                        ],
                    }
                ],
                store=False,
            )

        assert exc_info.value.status_code == 403, "metadata file URLs should return 403"
        assert "blocked by security policy" in str(
            exc_info.value
        ), "metadata file URLs should report the security-policy rejection"
        assert path_secret not in str(
            exc_info.value
        ), "credential-bearing URL paths must not appear in client errors"
        assert backend.captured == [], "blocked metadata requests must not reach the backend"


# ---------------------------------------------------------------------------
# Model rewrite on Chat Completions
# ---------------------------------------------------------------------------

# The client-facing name the alias table maps onto the real backend model.
# Matches the full-flow native Chat ingress policy's "codex-*" wildcard alias
# (instance B), which rewrites it to the backend model on POST
# /v1/chat/completions before binding the direct passthrough cluster.
MODEL_REWRITE_CLIENT_MODEL = "codex-mini-2026-06-24"


@pytest.fixture(scope="session")
def model_rewrite_proxy(tmp_path_factory, request, backend_endpoint):
    """Start the unified full-flow gateway for native Chat model rewrite.

    The native Chat ingress model policy (full-flow instance B) rewrites the
    client-facing ``codex-*`` alias and the default model to the backend model
    before the request leaves the proxy, then binds POST /v1/chat/completions to
    a direct passthrough cluster. ``chat_rewrite_model`` retargets that policy at
    the model the live Chat backend serves so the rewrite is accepted.
    """
    port = _free_port()
    db_dir = tmp_path_factory.mktemp("model-rewrite-db")
    db_path = str(db_dir / "responses.db")
    config_path = _write_full_flow_config(
        port,
        db_path,
        backend_endpoint=backend_endpoint,
        chat_rewrite_model=VLLM_MODEL,
    )
    binary = _find_binary()

    log_dir = tmp_path_factory.mktemp("model-rewrite")
    log_path = str(log_dir / "praxis.log")
    log_file = open(log_path, "w")
    started = False

    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(port, proc, log_path)
        started = True
        yield port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(
                    f"\n=== Model rewrite proxy logs ===\n{f.read()}",
                    file=sys.stderr,
                )
        os.unlink(config_path)


@pytest.fixture(scope="session")
def model_rewrite_client(model_rewrite_proxy):
    """Return an OpenAI client pointed at the model-rewrite proxy."""
    return _make_openai_client(
        model_rewrite_proxy, default_headers=TRUSTED_OWNER_HEADERS
    )


class TestModelRewriteChatCompletionsVLLM:
    """openai_responses_model_rewrite applied to POST /v1/chat/completions.

    A gateway advertises one client-facing model name while the selected
    backend requires its own. The filter rewrites the top-level `model`
    before the request leaves the proxy, so the backend never sees the
    client-facing name and never 404s on an unknown model.
    """

    def test_chat_completions_alias_rewritten_for_backend(
        self, model_rewrite_client
    ):
        completion = model_rewrite_client.chat.completions.create(
            model=MODEL_REWRITE_CLIENT_MODEL,
            messages=[{"role": "user", "content": "Say hi."}],
            max_tokens=16,
        )

        assert completion.model == VLLM_MODEL, (
            f"backend should report the rewritten model, got {completion.model!r}"
        )
        assert completion.choices, "backend should return at least one choice"

    def test_chat_completions_streaming_alias_rewritten_for_backend(
        self, model_rewrite_client
    ):
        stream = model_rewrite_client.chat.completions.create(
            model=MODEL_REWRITE_CLIENT_MODEL,
            messages=[{"role": "user", "content": "Say hi."}],
            max_tokens=16,
            stream=True,
        )

        models = set()
        chunks = 0
        for chunk in stream:
            chunks += 1
            if chunk.model:
                models.add(chunk.model)

        assert chunks, "streamed chat completion should yield at least one chunk"
        assert models == {VLLM_MODEL}, (
            f"every chunk should report the rewritten model, got {models!r}"
        )

    def test_chat_completions_default_model_injected(self, model_rewrite_proxy):
        """A request with no `model` picks up the configured default_model.

        The SDK requires `model`, so this drives the raw HTTP endpoint.
        """
        response = httpx.post(
            f"http://127.0.0.1:{model_rewrite_proxy}/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Say hi."}],
                "max_tokens": 16,
            },
            headers=TRUSTED_OWNER_HEADERS,
            timeout=300.0,
        )

        assert response.status_code == 200, response.text
        assert response.json()["model"] == VLLM_MODEL, response.text


# ---------------------------------------------------------------------------
# Time to first token: native Chat Completions model label
# ---------------------------------------------------------------------------


@requires_real_inference
def test_native_chat_completions_ttft_labeled_by_request_model(ttft_proxy):
    """A streamed native chat completion labels TTFT with its request model.

    Drives ``openai_chat_completions_request`` through the OpenAI client: the
    filter reads the model from the native ``POST /v1/chat/completions`` body and
    publishes the fact ``time_to_first_token`` records as the
    ``praxis_ai_ttft_seconds`` model label. Without the request filter the sample
    would fall back to ``unknown``.
    """
    praxis_port, metrics_port = ttft_proxy
    client = _make_openai_client(praxis_port)

    stream = client.chat.completions.create(
        model=VLLM_MODEL,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        max_tokens=16,
        stream=True,
    )
    chunks = list(stream)
    assert chunks, "native chat completion should stream at least one chunk"

    # The histogram is recorded as the first SSE chunk is relayed on the response
    # path; retry briefly so the scrape never races the recorder's render.
    deadline = time.monotonic() + 10
    metrics_text = ""
    while time.monotonic() < deadline:
        metrics_text = _scrape_metrics(metrics_port)
        if _has_ttft_sample_for_model(metrics_text, VLLM_MODEL):
            break
        time.sleep(0.2)

    assert _has_ttft_sample_for_model(metrics_text, VLLM_MODEL), (
        "praxis_ai_ttft_seconds must carry a sample labeled with the request "
        f"model {VLLM_MODEL!r}; got:\n{metrics_text}"
    )


@requires_real_inference
def test_native_chat_completions_tool_round_trip(ttft_proxy):
    """Complete an SDK tool round trip through the native vLLM route."""
    praxis_port, _ = ttft_proxy
    tool = {
        "type": "function",
        "function": {
            "name": "lookup_code",
            "description": "Look up the requested code.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    }
    messages = [{"role": "user", "content": "Call lookup_code, then reply with the code it returns."}]
    with _make_openai_client(praxis_port) as client:
        first = client.chat.completions.create(
            model=VLLM_MODEL,
            messages=messages,
            tools=[tool],
            tool_choice={"type": "function", "function": {"name": "lookup_code"}},
            max_tokens=256,
        )
        choice = first.choices[0]
        # vLLM reports "stop" for a forced named tool, even when it returns a call.
        assert choice.finish_reason == "stop"
        assert choice.message.tool_calls and len(choice.message.tool_calls) == 1
        call = choice.message.tool_calls[0]
        assert call.type == "function"
        assert call.function.name == "lookup_code"
        assert json.loads(call.function.arguments) == {}

        final = client.chat.completions.create(
            model=VLLM_MODEL,
            messages=[
                *messages,
                {"role": "assistant", "tool_calls": [call.model_dump(exclude_none=True)]},
                {"role": "tool", "tool_call_id": call.id, "content": "The code is ZEBRA-204."},
            ],
            tools=[tool],
            tool_choice="none",
            max_tokens=256,
        )
    final_choice = final.choices[0]
    assert final_choice.finish_reason == "stop"
    assert final_choice.message.content and "ZEBRA-204" in final_choice.message.content
    assert final.usage is not None
    assert final.usage.prompt_tokens > 0
    assert final.usage.completion_tokens > 0
    assert final.usage.total_tokens == final.usage.prompt_tokens + final.usage.completion_tokens


@pytest.fixture()
def native_guardrails_client(tmp_path, request):
    """Use the request guardrail example with passing NeMo and native backend mocks."""
    class GuardrailChecksHandler(NemoGuardrailsHandler):
        requests: ClassVar[list[dict[str, Any]]] = []
        request_count = 0

    class NativeBackendHandler(_FileResolveBackendHandler):
        captured: ClassVar[list[dict]] = []

    servers = []
    for handler in (GuardrailChecksHandler, NativeBackendHandler):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        request.addfinalizer(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        request.addfinalizer(server.shutdown)
        servers.append(server)

    port = _free_port()
    config = Path("examples/configs/nemo-guardrails.yaml").read_text()
    config = config.replace("0.0.0.0:8080", f"127.0.0.1:{port}")
    config = config.replace("127.0.0.1:3001", f"127.0.0.1:{servers[0].server_port}")
    config = config.replace("127.0.0.1:3000", f"127.0.0.1:{servers[1].server_port}")
    config_path = _persist_config(config)
    request.addfinalizer(lambda: os.unlink(config_path))
    log_path = tmp_path / "praxis.log"
    with log_path.open("w") as log_file:
        proc = subprocess.Popen(
            [_find_binary(), "-c", str(config_path)],
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        started = False
        try:
            _wait_for_proxy(port, proc, str(log_path))
            started = True
            with _make_openai_client(port, timeout=30) as client:
                yield client, GuardrailChecksHandler.requests, NativeBackendHandler.captured
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if not started or request.session.testsfailed > 0:
                log_file.flush()
                print(f"\n=== Native guardrails Praxis logs ===\n{log_path.read_text()}", file=sys.stderr)


@qualification_profile("supporting")
@pytest.mark.parametrize("uid", [0, 1000], ids=["root", "non-root"])
def test_native_guardrails_fixture_inherits_root_override(tmp_path, monkeypatch, request, uid):
    """Check the actual fixture's launch config without needing a root process."""
    monkeypatch.setattr(os, "geteuid", lambda: uid)
    monkeypatch.setattr(sys.modules[__name__], "_find_binary", lambda: "praxis-ai")
    monkeypatch.setattr(sys.modules[__name__], "_wait_for_proxy", lambda *args: None)
    configs = []

    def launch_proxy(argv, **kwargs):
        config_path = Path(argv[2])
        configs.append(config_path)
        config = config_path.read_text()
        if uid == 0:
            assert config.count("allow_root: true") == 1, config
        else:
            assert "allow_root:" not in config, config
        return Mock()

    monkeypatch.setattr(subprocess, "Popen", launch_proxy)
    fixture = native_guardrails_client.__wrapped__(tmp_path, request)
    try:
        next(fixture)
    finally:
        fixture.close()
    assert len(configs) == 1


@pytest.mark.parametrize(
    "input_value",
    ["Hello", [{"role": "user", "content": [{"type": "input_text", "text": "Hello"}]}]],
    ids=["string-input", "message-input"],
)
def test_guardrails_preserves_native_responses_options(native_guardrails_client, input_value):
    """Native options must reach the model after a real SDK request is screened."""
    client, checks, forwarded = native_guardrails_client
    body = {
        "model": "test",
        "input": input_value,
        "instructions": "Follow policy.",
        "truncation": "auto",
        "background": True,
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
        "tool_choice": {"type": "code_interpreter"},
    }
    response = client.responses.create(**body)
    assert response.status == "completed", "the native mock response should reach the SDK"
    assert len(checks) == 1, "the request must actually reach NeMo before forwarding"
    assert checks[0]["messages"] == [
        {"role": "system", "content": "Follow policy."},
        {"role": "user", "content": "Hello"},
    ], "only canonical conversation messages should be sent for evaluation"
    assert forwarded == [body], "the upstream must receive all original native request options"


if __name__ == "__main__":
    sys.exit(
        pytest.main(
            [__file__, "-v", "--tb=short", "-ra", "--durations=20"] + sys.argv[1:]
        )
    )
