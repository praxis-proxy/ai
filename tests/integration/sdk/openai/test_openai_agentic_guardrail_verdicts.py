#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "httpx>=0.27,<1",
#     "openai>=1.0,<4",
#     "pytest>=8.0,<9",
# ]
# ///
"""OpenAI-client acceptance for configured agentic-loop guardrail verdicts (#2122).

Drives the shipped ``agentic-loop-guardrails.yaml`` example through the official
OpenAI Python client. The model round is scripted by the test, the hosted tool is
a real MCP server, and the screening endpoint is a local stub, so each verdict is
a real gateway decision. The assertions pin the SDK-visible error type, code, and
message for the buffered verdicts and prove a committed stream fails instead of
ending in a successful terminal.

Usage:
    cargo build -p praxis-ai-proxy --features full,openai-all,store-sqlite
    uv run tests/integration/sdk/openai/test_openai_agentic_guardrail_verdicts.py -s

Set ``PRAXIS_AI_BIN`` to override the binary path.

If the machine-wide uv config is unparseable, run with
``UV_CONFIG_FILE=/dev/null``; the MCP harness spawns ``uv run`` for the real MCP
server.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import openai
import pytest
from openai import InternalServerError, OpenAI, PermissionDeniedError

# The shared MCP harness starts a real MCP SDK process. The machine-wide uv
# config is version-sensitive, so the child runs with its default config.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcp_sdk_harness import McpSdkServer  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
CONFIG_PATH = REPO / "examples/configs/openai/responses/agentic-loop-guardrails.yaml"
TOOL_NAME = "get_weather"
MODEL_TOOL_NAME = f"weather__{TOOL_NAME}"
SCREENED_RESULT = "72F and sunny in SF"

BLOCKED_MESSAGE = "Tool result blocked by guardrails: indirect_prompt_injection"
MODIFIED_MESSAGE = (
    "Tool result was modified by guardrails but sanitized content cannot be safely applied: pii"
)
PROVIDER_503_MESSAGE = (
    "Tool-result guardrail evaluation failed: ai_guardrails (nemo): "
    "provider returned HTTP status code 503"
)
PROVIDER_500_MESSAGE = (
    "Tool-result guardrail evaluation failed: ai_guardrails (nemo): "
    "provider returned HTTP status code 500"
)
UNREACHABLE_PREFIX = (
    "Tool-result guardrail evaluation failed: ai_guardrails (nemo): callout transport failure (status "
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_for_proxy(port: int, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f"proxy did not start within {timeout}s on port {port}")


def _find_binary() -> str:
    override = os.environ.get("PRAXIS_AI_BIN")
    if override:
        if not os.path.isfile(override):
            raise FileNotFoundError(f"PRAXIS_AI_BIN={override!r} not found")
        return override
    for candidate in ["target/debug/praxis-ai", "target/release/praxis-ai"]:
        if os.path.isfile(REPO / candidate):
            return str(REPO / candidate)
    raise FileNotFoundError("praxis binary not found; build praxis-ai-proxy first")


def _sse(event: str, payload: dict) -> bytes:
    body = dict(payload)
    body.setdefault("type", event)
    return f"event: {event}\ndata: {json.dumps(body)}\n\n".encode()


def _tool_call_item() -> dict:
    return {
        "type": "function_call",
        "id": "fc_guardrail_sdk_1",
        "call_id": "call_guardrail_sdk_1",
        "name": MODEL_TOOL_NAME,
        "arguments": json.dumps({"city": "SF"}),
        "status": "completed",
    }


def _final_item() -> dict:
    return {
        "type": "message",
        "id": "msg_guardrail_sdk_2",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "safe"}],
    }


def _input_has_tool_output(body: dict) -> bool:
    for item in body.get("input") or []:
        if isinstance(item, dict) and item.get("type") == "function_call_output":
            return True
    return False


def _response_object(item: dict) -> dict:
    return {
        "id": "resp_guardrail_sdk_1" if item["type"] == "function_call" else "resp_guardrail_sdk_2",
        "object": "response",
        "status": "completed",
        "output": [item],
        "usage": {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10},
    }


class ModelHandler(BaseHTTPRequestHandler):
    """Turn 1 asks for the hosted MCP tool; a later turn answers with text."""

    protocol_version = "HTTP/1.1"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        item = _final_item() if _input_has_tool_output(body) else _tool_call_item()
        if body.get("stream"):
            created = _response_object(item)
            created["status"] = "in_progress"
            created["output"] = []
            payload = b"".join(
                [
                    _sse("response.created", {"response": created, "sequence_number": 0}),
                    _sse(
                        "response.output_item.added",
                        {
                            "response_id": created["id"],
                            "output_index": 0,
                            "item": item,
                            "sequence_number": 1,
                        },
                    ),
                    _sse(
                        "response.completed",
                        {"response": _response_object(item), "sequence_number": 2},
                    ),
                    b"data: [DONE]\n\n",
                ]
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        payload = json.dumps(_response_object(item)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):  # noqa: A002
        pass


class VerdictState:
    """The screening verdict the next NeMo call returns."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.status = 200
        self.payload = {"status": "passed", "content": "safe"}
        self.calls = 0


class NemoHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    state: VerdictState

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        self.state.calls += 1
        if self.state.status == 200:
            payload = json.dumps(self.state.payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
        else:
            payload = b"NeMo unavailable"
            self.send_response(self.state.status)
            self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):  # noqa: A002
        pass


def _start_http(handler) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class StartedProxy:
    """A proxy child plus the temporary config and log file it owns."""

    def __init__(self, proc: subprocess.Popen, config_path: str, log_path: str):
        self.proc = proc
        self._config_path = config_path
        self._log_path = log_path

    def close(self) -> None:
        self.proc.kill()
        self.proc.wait(timeout=10)
        for path in (self._config_path, self._log_path):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass


def _start_proxy(config_text: str, port: int) -> StartedProxy:
    fd, config_path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(config_text)
    # Send the child's output to a file. A pipe nobody reads blocks the proxy
    # once its log fills the pipe buffer, which times requests out.
    log_path = f"{config_path}.log"
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(
            [_find_binary(), "-c", config_path],
            cwd=str(REPO),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    proxy = StartedProxy(proc, config_path, log_path)
    try:
        _wait_for_proxy(port)
    except BaseException:
        proxy.close()
        raise
    return proxy


def _config_text(proxy_port: int, model_port: int, nemo_port: int) -> str:
    text = CONFIG_PATH.read_text(encoding="utf-8")
    return (
        text.replace("127.0.0.1:8080", f"127.0.0.1:{proxy_port}")
        .replace("127.0.0.1:3001", f"127.0.0.1:{model_port}")
        .replace("127.0.0.1:3002", f"127.0.0.1:{nemo_port}")
    )


class Gateway:
    """One guarded proxy, scripted model, MCP server, and screening stub."""

    def __init__(self):
        self.state = VerdictState()
        NemoHandler.state = self.state
        self.mcp = None
        self.model = None
        self.nemo = None
        self.proxy = None
        try:
            self.mcp = McpSdkServer("weather")
            self.model = _start_http(ModelHandler)
            self.nemo = _start_http(NemoHandler)
            self.port = _free_port()
            self.proxy = _start_proxy(
                _config_text(self.port, self.model.server_port, self.nemo.server_port), self.port
            )
        except BaseException:
            self.close()
            raise
        self.client = OpenAI(
            api_key="not-needed",
            base_url=f"http://127.0.0.1:{self.port}/v1",
            max_retries=0,
            timeout=30.0,
        )

    def close(self) -> None:
        if self.proxy is not None:
            self.proxy.close()
            self.proxy = None
        for server in (self.model, self.nemo):
            if server is not None:
                server.shutdown()
                server.server_close()
        self.model = None
        self.nemo = None
        if self.mcp is not None:
            self.mcp.stop()
            self.mcp = None

    def ask(self, **kwargs):
        return self.client.responses.create(
            model="gpt-4.1",
            input="What is the weather in SF?",
            tools=[
                {
                    "type": "mcp",
                    "server_label": "weather",
                    "server_url": f"http://127.0.0.1:{self.mcp.port}/mcp",
                    "allowed_tools": [TOOL_NAME],
                    "require_approval": "never",
                }
            ],
            **kwargs,
        )


@pytest.fixture(scope="module")
def gateway():
    instance = Gateway()
    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture(scope="module")
def unreachable_gateway():
    """A gateway whose screening endpoint refuses connections."""
    mcp = None
    model = None
    proxy = None
    try:
        mcp = McpSdkServer("weather")
        model = _start_http(ModelHandler)
        port = _free_port()
        dead_nemo_port = _free_port()
        proxy = _start_proxy(_config_text(port, model.server_port, dead_nemo_port), port)
        client = OpenAI(api_key="not-needed", base_url=f"http://127.0.0.1:{port}/v1", max_retries=0, timeout=30.0)
        yield client, mcp
    finally:
        if proxy is not None:
            proxy.close()
        if model is not None:
            model.shutdown()
            model.server_close()
        if mcp is not None:
            mcp.stop()


def _set_passing(gateway: Gateway) -> None:
    gateway.state.reset()


def _assert_envelope(error, status: int, code: str, message: str) -> None:
    assert error.status_code == status
    assert error.code == code, f"error code: {error.code!r}"
    assert error.type == code, f"error type: {error.type!r}"
    assert error.body.get("param") is None
    assert error.body.get("message") == message


class TestAgenticGuardrailVerdicts:
    def test_blocked_is_permission_denied(self, gateway):
        gateway.state.status = 200
        gateway.state.payload = {
            "status": "blocked",
            "content": "blocked",
            "rail": "indirect_prompt_injection",
        }
        with pytest.raises(PermissionDeniedError) as exc_info:
            gateway.ask()
        _assert_envelope(exc_info.value, 403, "content_blocked", BLOCKED_MESSAGE)
        assert gateway.state.calls == 1
        assert SCREENED_RESULT not in json.dumps(exc_info.value.body)
        _set_passing(gateway)

    def test_modified_fails_closed(self, gateway):
        gateway.state.status = 200
        gateway.state.payload = {"status": "modified", "content": "masked tool result", "rail": "pii"}
        with pytest.raises(InternalServerError) as exc_info:
            gateway.ask()
        _assert_envelope(exc_info.value, 502, "guardrail_error", MODIFIED_MESSAGE)
        body = json.dumps(exc_info.value.body)
        assert "masked tool result" not in body
        assert SCREENED_RESULT not in body
        _set_passing(gateway)

    def test_provider_503_fails_closed(self, gateway):
        gateway.state.status = 503
        with pytest.raises(InternalServerError) as exc_info:
            gateway.ask()
        _assert_envelope(exc_info.value, 502, "guardrail_error", PROVIDER_503_MESSAGE)
        assert gateway.state.calls == 1
        _set_passing(gateway)

    def test_provider_500_fails_closed(self, gateway):
        gateway.state.status = 500
        with pytest.raises(InternalServerError) as exc_info:
            gateway.ask()
        _assert_envelope(exc_info.value, 502, "guardrail_error", PROVIDER_500_MESSAGE)
        assert gateway.state.calls == 1
        _set_passing(gateway)

    def test_unreachable_endpoint_fails_closed(self, unreachable_gateway):
        client, mcp = unreachable_gateway
        with pytest.raises(InternalServerError) as exc_info:
            client.responses.create(
                model="gpt-4.1",
                input="What is the weather in SF?",
                tools=[
                    {
                        "type": "mcp",
                        "server_label": "weather",
                        "server_url": f"http://127.0.0.1:{mcp.port}/mcp",
                        "allowed_tools": [TOOL_NAME],
                        "require_approval": "never",
                    }
                ],
            )
        error = exc_info.value
        assert error.status_code == 502
        assert error.code == "guardrail_error"
        assert error.type == "guardrail_error"
        body = error.body if isinstance(error.body, dict) else {}
        assert body.get("param") is None
        assert body.get("message", "").startswith(UNREACHABLE_PREFIX)
        assert body.get("message", "").endswith(")")

    def test_blocked_committed_stream_raises_instead_of_completing(self, gateway):
        gateway.state.status = 200
        gateway.state.payload = {
            "status": "blocked",
            "content": "blocked",
            "rail": "indirect_prompt_injection",
        }
        seen = []
        raised = None
        try:
            with gateway.ask(stream=True) as stream:
                for event in stream:
                    seen.append(event)
        except openai.APIError as exc:
            # Newer SDK lanes raise on the Responses error event instead of
            # yielding it; either way the turn must not look successful.
            raised = exc

        rendered = json.dumps([event.model_dump() for event in seen], default=str)
        assert not any(
            getattr(event, "type", None) in ("response.completed", "response.failed", "response.incomplete")
            for event in seen
        ), "a blocked stream must not end in a success terminal"
        assert SCREENED_RESULT not in rendered, "the blocked tool result must not reach the client"

        if raised is not None:
            body = getattr(raised, "body", None)
            body = body if isinstance(body, dict) else {}
            code = getattr(raised, "code", None) or body.get("code")
            assert code == "content_blocked", f"raised error code must be content_blocked, got {code!r}"
            message = getattr(raised, "message", None) or str(raised)
            assert BLOCKED_MESSAGE in message, f"raised error must carry the guardrail message: {message!r}"
            if body:
                assert body.get("message") == BLOCKED_MESSAGE
                assert body.get("param") is None
            assert SCREENED_RESULT not in str(raised), "the blocked result must not reach the client"
            assert SCREENED_RESULT not in json.dumps(body, default=str)
        else:
            error_events = [event for event in seen if getattr(event, "type", None) == "error"]
            assert len(error_events) == 1, f"exactly one error event, saw {rendered}"
            error = error_events[0]
            assert error.code == "content_blocked"
            assert error.message == BLOCKED_MESSAGE
            assert error.param is None
            assert isinstance(error.sequence_number, int)
        _set_passing(gateway)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"] + sys.argv[1:]))
