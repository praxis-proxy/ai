#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "anthropic==1.17.0",
#     "pytest>=8.0",
# ]
# ///
"""
Anthropic Messages MCP connector integration tests through the official SDK.

Drives the shipped `anthropic/mcp-connector.yaml` example with local stubs: a
model serving native Messages and Chat Completions, and an MCP server. The SDK
sends the connector exactly as it would to Anthropic (`client.beta.messages.create` with
`mcp_servers`, an `mcp_toolset` tool, and the `mcp-client-2025-11-20` beta);
Praxis lists the server's tools, runs the model's MCP calls, and returns
`mcp_tool_use` / `mcp_tool_result` blocks that the SDK parses into its own
types.

The `TestAnthropicMcpBrokerChain` cases drive `anthropic/mcp-broker-chain.yaml`
instead: the request names the `tools` connector, and the `mcp` broker in the
connector's outbound chain answers the MCP session and reaches the stub.

The `TestAnthropicMcpBrokerTwoServers` cases put two real MCP servers, built on
the official Python MCP SDK, behind the same broker.

The `TestAnthropicMcpRequestNamedServers` cases drive
`anthropic/mcp-request-named-servers.yaml`: the request names its own MCP
server, which receives only the request's credential, and `policy` in the
outbound chain admits or denies it by host.

Usage:
    cargo build -p praxis-ai-proxy --features anthropic-mcp-connector-filter
    uv run tests/integration/sdk/anthropic/test_anthropic_mcp_connector.py -s -v

Environment variables:
    PRAXIS_AI_BIN  path to praxis-ai binary (auto-detected if unset)
"""

import gzip
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.client import HTTPConnection, IncompleteRead
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from anthropic import APIStatusError, Anthropic, BadRequestError, InternalServerError

from mcp_stub import McpStub, two_server_broker_config, weather_result

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp_sdk_harness import McpSdkServer  # noqa: E402

CONFIG_PATH = "examples/configs/anthropic/mcp-connector.yaml"
EXAMPLE_MCP_URL = "http://127.0.0.1:9100/mcp"
MODEL = "openai/gpt-oss-20b"
BETA = "mcp-client-2025-11-20"
ENCODED_TOOL = "weather__get_weather"
FINAL_TEXT = "It is sunny in Paris."

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _find_binary() -> str:
    override = os.environ.get("PRAXIS_AI_BIN")
    if override:
        if os.path.isfile(override):
            return override
        raise FileNotFoundError(f"PRAXIS_AI_BIN={override!r} not found")
    for candidate in ["target/debug/praxis-ai", "target/release/praxis-ai"]:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        "praxis-ai binary not found — run "
        "`cargo build -p praxis-ai-proxy --features anthropic-mcp-connector-filter` first"
    )


def _wait_for_proxy(port: int, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"Praxis did not start within {timeout}s")


def _has_tool_result(request: dict) -> bool:
    for message in request.get("messages", []):
        content = message.get("content")
        if isinstance(content, list) and any(block.get("type") == "tool_result" for block in content):
            return True
    return False


def _message(content: list[dict], stop_reason: str, usage: tuple[int, int]) -> bytes:
    return json.dumps(
        {
            "id": "msg_stub",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": usage[0], "output_tokens": usage[1]},
        }
    ).encode()


# ---------------------------------------------------------------------------
# Native Messages and Chat Completions model stub
# ---------------------------------------------------------------------------


class _ModelHandler(BaseHTTPRequestHandler):
    """Emit model rounds for both routes and wait for the streaming client at the gate."""

    protocol_version = "HTTP/1.1"

    def do_POST(self):  # noqa: N802 (http.server API)
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length) or b"{}")
        self.server.captured.append(
            {"body": request, "headers": {key.lower(): value for key, value in self.headers.items()}}
        )
        prompt = request["messages"][0]["content"]
        if prompt in ("HTML upstream error", "Messages upstream error"):
            payload = (
                b"<html>upstream unavailable</html>" if prompt.startswith("HTML")
                else b'{"type":"error","error":{"type":"overloaded_error","message":"provider detail"}}'
            )
            self.send_response(503)
            self.send_header("Content-Type", "text/html" if prompt.startswith("HTML") else "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if prompt in ("truncated HTTP error", "oversized HTTP error"):
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self._chunk('{"type":"error",')
            self.server.release_first_round.wait(timeout=10)
            if prompt == "oversized HTTP error":
                self._chunk('"error":{"type":"api_error","message":"' + "x" * 8000 + '"}}')
                self.wfile.write(b"0\r\n\r\n")
            self.close_connection = True
            return
        if prompt == "compressed model response":
            frame = 'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","name":"weather__get_weather","id":"call","input":{}}}\n\n'
            payload = gzip.compress(frame.encode())
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if request.get("stream"):
            if urlsplit(self.path).path == "/v1/chat/completions":
                self._chat_stream(request)
            else:
                self._stream(request)
            return
        tool_names = [tool.get("name") for tool in request.get("tools", [])]
        if _has_tool_result(request) or ENCODED_TOOL not in tool_names:
            body = _message([{"type": "text", "text": FINAL_TEXT}], "end_turn", (20, 7))
        else:
            call = {"type": "tool_use", "id": "toolu_stub_1", "name": ENCODED_TOOL, "input": {"city": "Paris"}}
            body = _message([{"type": "text", "text": "Let me check."}, call], "tool_use", (10, 5))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _stream(self, request):
        round_number = sum(
            1 for m in request["messages"]
            if isinstance(m["content"], list) and any(b["type"] == "tool_result" for b in m["content"])
        )
        prompt = request["messages"][0]["content"]
        self._start_sse(large_headers=prompt == "large round headers", trailers=prompt == "hold after message stop")

        def event(kind, **payload):
            data = json.dumps({"type": kind, **payload})
            delimiter = "\r" if prompt == "hold after message stop" else "\n"
            self._chunk(delimiter.join((f"event: {kind}", f"data: {data}", "", "")))

        answer = round_number == 2
        message = json.loads(_message([], None, (10, 0)))
        message["id"] = f"msg_{round_number}"
        event("message_start", message=message)
        event("content_block_start", index=0, content_block={"type": "text", "text": ""})
        event("content_block_delta", index=0, delta={"type": "text_delta", "text": FINAL_TEXT if answer else "Checking."})
        if prompt == "hold after error":
            event("error", error={"type": "api_error", "message": "model interrupted"})
            self.server.release_first_round.wait(timeout=10)
            self.close_connection = True
            return
        if prompt == "large round headers":
            event("content_block_delta", index=0, delta={"type": "text_delta", "text": "x" * 3500})
        if round_number == 0:
            # The client releases this gate only after observing the first text.
            # A buffering proxy cannot finish this backend round to unblock itself.
            if not self.server.release_first_round.wait(timeout=10):
                event("error", error={"type": "api_error", "message": "client did not receive the first text delta"})
                self.wfile.write(b"0\r\n\r\n")
                return
        event("content_block_stop", index=0)
        cities = [["Paris", "Lyon"], ["Nice"], []][round_number]
        for index, city in enumerate(cities, start=1):
            event("content_block_start", index=index, content_block={
                "type": "tool_use", "id": f"toolu_{round_number}_{index}", "name": ENCODED_TOOL, "input": {}
            })
            for part in ['{"city":', json.dumps(city) + "}"]:
                event("content_block_delta", index=index, delta={"type": "input_json_delta", "partial_json": part})
            event("content_block_stop", index=index)
        if round_number == 0:
            event("content_block_start", index=3, content_block={"type": "compaction", "content": None})
            event("content_block_delta", index=3, delta={
                "type": "compaction_delta", "content": "Weather checks in progress.", "encrypted_content": "opaque"
            })
            event("content_block_stop", index=3)
            if any(tool["name"] == "local" for tool in request["tools"]):
                event("content_block_start", index=4, content_block={
                    "type": "tool_use", "id": "client_1", "name": "local", "input": {}
                })
                event("content_block_delta", index=4, delta={"type": "input_json_delta", "partial_json": ""})
                event("content_block_stop", index=4)
        metadata = {"context_management": {"applied_edits": []}, "input_transformations": []} if answer else {}
        usage = {"output_tokens": 5}
        if answer:
            usage["iterations"] = [{"type": "message", "input_tokens": 10, "output_tokens": 5}]
            event("message_delta", delta={}, usage=usage, **metadata)
            metadata["context_management"] = None
        event("message_delta", delta={"stop_reason": "end_turn" if answer or prompt == "mixed end turn" else "tool_use", "stop_sequence": None},
              usage=usage, **metadata)
        event("message_stop")
        self._finish_sse(prompt)

    def _start_sse(self, large_headers=False, identity=False, trailers=False):
        self.send_response(200)
        if trailers:
            self.send_header("Trailer", "x-model-complete")
        if identity:
            self.send_header("Content-Encoding", "identity")
        if large_headers:
            self.send_header("x-model-metadata", "h" * 4500)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _chunk(self, text):
        frame = text.encode()
        self.wfile.write(f"{len(frame):x}\r\n".encode() + frame + b"\r\n")
        self.wfile.flush()

    def _chat_stream(self, request):
        self._start_sse(identity=True, trailers=request["messages"][0]["content"] == "hold after message stop")
        if any(message["role"] == "tool" for message in request["messages"]):
            final = {"id": "chatcmpl_final", "model": request["model"],
                     "choices": [{"index": 0, "delta": {"content": FINAL_TEXT}, "finish_reason": "stop"}]}
            self._chunk(f"data: {json.dumps(final)}\n\n")
        else:
            path = Path(__file__).resolve().parents[2] / "fixtures/inference/recordings/synthetic/messages/mcp-model-tool-stream.json"
            frames = json.loads(path.read_text())["turns"][0]["upstream"]["response"]["body"]["frames"]
            for index, frame in enumerate(frames):
                self._chunk(f"data: {frame['data']}\n\n")
                if index == 0 and not self.server.release_first_round.wait(timeout=10):
                    break
        self._chunk("data: [DONE]\n\n")
        self._finish_sse(request["messages"][0]["content"])

    def _finish_sse(self, prompt):
        if prompt == "hold after message stop":
            self.server.release_message_eof.wait(timeout=10)
            self.wfile.write(b"0\r\nx-model-complete: true\r\n\r\n")
        else:
            self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def log_message(self, *_args):
        pass


class _ModelStub:
    def __init__(self):
        self.port = _free_port()
        self.requests: list[dict] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), _ModelHandler)
        self.release_first_round = threading.Event()
        self._server.release_first_round = self.release_first_round
        self.release_message_eof = threading.Event()
        self._server.release_message_eof = self.release_message_eof
        self._server.captured = self.requests
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def start(self) -> "_ModelStub":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _write_config(proxy_port: int, model_port: int, mcp_url: str, router_settings: dict | None = None) -> str:
    """Retarget the shipped example to the local stubs."""
    with open(CONFIG_PATH) as f:
        config = f.read()
    for old, new in [
        ("127.0.0.1:8080", f"127.0.0.1:{proxy_port}"),
        ('endpoints: ["127.0.0.1:8000"]', f'endpoints: ["127.0.0.1:{model_port}"]'),
        ('endpoints: ["127.0.0.1:8001"]', f'endpoints: ["127.0.0.1:{model_port}"]'),
        (EXAMPLE_MCP_URL, mcp_url),
    ]:
        replaced = config.replace(old, new)
        assert replaced != config, f"example drift: {old!r} not found"
        config = replaced
    if router_settings:
        router_settings = dict(router_settings)
        if header := router_settings.pop("outbound_header", None):
            name, value = header
            chain = (
                "                timeout_ms: 30000\n"
                "                outbound_chain:\n"
                "                  name: mcp-connector-outbound\n"
                "                  filters:\n"
                "                    - filter: headers\n"
                "                      request_set:\n"
                f"                        - name: {name}\n"
                f"                          value: {value}"
            )
            config = config.replace("                timeout_ms: 30000", chain)
        if limit := router_settings.pop("connector_max_body_bytes", None):
            config = config.replace("                timeout_ms: 30000",
                                    f"                timeout_ms: 30000\n                max_body_bytes: {limit}")
        settings = "".join(f"\n        {key}: {value}" for key, value in router_settings.items())
        config = config.replace("        initial_step: inference", "        initial_step: inference" + settings)
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        f.write(config)
    return path


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stack(request):
    """Start the model and MCP stubs and a proxy on the shipped example."""
    try:
        binary = _find_binary()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))

    model = _ModelStub().start()
    mcp = McpStub().start()
    proxy_port = _free_port()
    config_path = _write_config(proxy_port, model.port, mcp.url, getattr(request, "param", None))
    log_fd, log_path = tempfile.mkstemp(suffix=".log")
    log_file = os.fdopen(log_fd, "w")
    started = False
    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        # The Chat Completions cluster's credential is resolved at build time.
        env={**os.environ, "VLLM_API_KEY": "test-vllm-key"},
    )
    try:
        _wait_for_proxy(proxy_port)
        started = True
        yield {"proxy_port": proxy_port, "model": model, "mcp": mcp}
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        model.stop()
        mcp.stop()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(f"\n=== Praxis logs ===\n{f.read()}", file=sys.stderr)
        os.unlink(config_path)
        os.unlink(log_path)


@pytest.fixture
def client(stack):
    stack["model"].requests.clear()
    stack["mcp"].requests.clear()
    stack["mcp"].headers.clear()
    return Anthropic(
        base_url=f"http://127.0.0.1:{stack['proxy_port']}",
        api_key="test-anthropic-key",
        max_retries=0,
        timeout=60,
    )


def _connector_kwargs(stack, toolset: dict | None = None) -> dict:
    return {
        "model": MODEL,
        "max_tokens": 512,
        "betas": [BETA],
        "mcp_servers": [{"type": "url", "url": stack["mcp"].url, "name": "weather"}],
        "tools": [toolset or {"type": "mcp_toolset", "mcp_server_name": "weather"}],
        "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestAnthropicMcpConnector:
    def test_sdk_receives_mcp_tool_blocks(self, client, stack):
        response = client.beta.messages.create(**_connector_kwargs(stack))

        assert [block.type for block in response.content] == [
            "text",
            "mcp_tool_use",
            "mcp_tool_result",
            "text",
        ]
        tool_use, tool_result = response.content[1], response.content[2]
        assert tool_use.name == "get_weather"
        assert tool_use.server_name == "weather"
        assert tool_use.input == {"city": "Paris"}
        assert tool_result.tool_use_id == tool_use.id
        assert tool_result.is_error is False
        assert tool_result.content[0].text == weather_result({"city": "Paris"})
        assert response.content[-1].text == FINAL_TEXT
        assert response.stop_reason == "end_turn"
        assert response.usage.input_tokens == 30
        assert response.usage.output_tokens == 12

        calls = stack["mcp"].calls("tools/call")
        assert len(calls) == 1
        assert calls[0]["params"]["name"] == "get_weather"
        assert calls[0]["params"]["arguments"] == {"city": "Paris"}

    def test_backend_never_sees_the_connector(self, client, stack):
        client.beta.messages.create(**_connector_kwargs(stack))

        first = stack["model"].requests[0]
        assert "mcp_servers" not in first["body"]
        assert [tool["name"] for tool in first["body"]["tools"]] == ["weather__get_weather", "weather__delete_city"]
        assert "mcp-client" not in first["headers"].get("anthropic-beta", "")
        second = stack["model"].requests[1]["body"]
        assert second["messages"][-1]["content"][0]["type"] == "tool_result"

    def test_toolset_allowlist_limits_the_tools_sent(self, client, stack):
        toolset = {
            "type": "mcp_toolset",
            "mcp_server_name": "weather",
            "default_config": {"enabled": False},
            "configs": {"get_weather": {"enabled": True}},
        }
        client.beta.messages.create(**_connector_kwargs(stack, toolset))

        tools = stack["model"].requests[0]["body"]["tools"]
        assert [tool["name"] for tool in tools] == ["weather__get_weather"]
        assert tools[0]["input_schema"]["required"] == ["city"]

    def test_replayed_mcp_blocks_continue_the_conversation(self, client, stack):
        kwargs = _connector_kwargs(stack)
        first = client.beta.messages.create(**kwargs)
        stack["model"].requests.clear()

        history = [block.model_dump(exclude_none=True) for block in first.content]
        kwargs["messages"] = [
            *kwargs["messages"],
            {"role": "assistant", "content": history},
            {"role": "user", "content": "Thanks! Anything else?"},
        ]
        second = client.beta.messages.create(**kwargs)

        assert second.content[-1].text == FINAL_TEXT
        sent = stack["model"].requests[0]["body"]
        assert [message["role"] for message in sent["messages"]] == [
            "user",
            "assistant",
            "user",
            "assistant",
            "user",
        ]
        assert sent["messages"][1]["content"][-1]["type"] == "tool_use"
        assert sent["messages"][2]["content"][0]["type"] == "tool_result"
        assert "mcp_tool_" not in json.dumps(sent)

    def test_unconfigured_server_is_rejected(self, client, stack):
        kwargs = _connector_kwargs(stack)
        kwargs["mcp_servers"] = [{"type": "url", "url": "https://unknown.example/mcp", "name": "weather"}]

        with pytest.raises(BadRequestError) as excinfo:
            client.beta.messages.create(**kwargs)

        assert "not an MCP server configured" in str(excinfo.value)
        assert stack["model"].requests == []

    def test_dangling_toolset_is_rejected(self, client, stack):
        kwargs = _connector_kwargs(stack)
        kwargs["tools"] = [{"type": "mcp_toolset", "mcp_server_name": "missing"}]

        with pytest.raises(BadRequestError) as excinfo:
            client.beta.messages.create(**kwargs)

        assert "does not match any mcp_servers entry" in str(excinfo.value)

    def test_sdk_streams_before_eof_and_composes_three_rounds(self, client, stack):
        model = stack["model"]
        model.release_first_round.clear()
        try:
            params = _connector_kwargs(stack)
            params["betas"] += ["compact-2026-01-12", "task-budgets-2026-03-13"]
            with client.beta.messages.stream(**params) as stream:
                events = []
                for event in stream:
                    events.append(event)
                    if event.type == "text" and not model.release_first_round.is_set():
                        assert event.text == "Checking."
                        assert stack["mcp"].calls("tools/call") == []
                        model.release_first_round.set()
                message = stream.get_final_message()
        finally:
            model.release_first_round.set()

        kinds = [event.type for event in events]
        assert kinds.count("message_start") == kinds.count("message_delta") == kinds.count("message_stop") == 1
        starts = [event.index for event in events if event.type == "content_block_start"]
        assert starts == list(range(10))
        assert message.id == "msg_0"
        assert message.stop_reason == "end_turn"
        assert [b.type for b in message.content] == [
            "text", "mcp_tool_use", "mcp_tool_use", "compaction", "mcp_tool_result", "mcp_tool_result",
            "text", "mcp_tool_use", "mcp_tool_result", "text"
        ]
        for call_idx, result_idx, city in [(1, 4, "Paris"), (2, 5, "Lyon"), (7, 8, "Nice")]:
            call, result = message.content[call_idx], message.content[result_idx]
            assert call.name == "get_weather" and call.server_name == "weather"
            assert call.input == {"city": city}
            assert result.tool_use_id == call.id and result.is_error is False
            assert result.content[0].text == weather_result(call.input)
        compaction = message.content[3]
        assert (compaction.content, compaction.encrypted_content) == ("Weather checks in progress.", "opaque")
        history = model.requests[1]["body"]["messages"][-2]["content"]
        assert history[-1] == compaction.model_dump(exclude_none=True)
        assert message.context_management.applied_edits == []
        assert message.input_transformations == []
        assert message.usage.iterations[0].type == "message"
        assert message.content[-1].text == FINAL_TEXT
        assert message.usage.input_tokens == 30
        assert message.usage.output_tokens == 15
        assert len(model.requests) == 3 and all(req["body"]["stream"] for req in model.requests)
        calls = stack["mcp"].calls("tools/call")
        assert sorted(call["params"]["arguments"]["city"] for call in calls) == ["Lyon", "Nice", "Paris"]

    def test_mixed_stream_replays_in_the_next_request(self, client, stack):
        params = _connector_kwargs(stack)
        params["messages"][0]["content"] = "mixed end turn"
        params["tools"].append({"name": "local", "input_schema": {"type": "object"}})
        stack["model"].release_first_round.set()

        with client.beta.messages.stream(**params) as stream:
            mixed = stream.get_final_message()
        assert mixed.stop_reason == "tool_use"
        client_tool = next(block for block in mixed.content if block.type == "tool_use")
        params["messages"].extend([
            {"role": "assistant", "content": [block.model_dump(exclude_none=True) for block in mixed.content]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": client_tool.id,
                                          "content": "client result"}]},
        ])
        client.beta.messages.create(**params)
        replay = stack["model"].requests[1]["body"]["messages"]
        use_ids = [b["id"] for m in replay if isinstance(m["content"], list)
                   for b in m["content"] if b["type"] == "tool_use"]
        result_ids = [b["tool_use_id"] for m in replay if isinstance(m["content"], list)
                      for b in m["content"] if b["type"] == "tool_result"]
        assert set(use_ids) == set(result_ids)
        assert len(use_ids) == 3 and client_tool.id in result_ids

    @pytest.mark.parametrize("prompt", ["HTML upstream error", "Messages upstream error"])
    def test_first_http_error_uses_messages_envelope(self, client, stack, prompt):
        params = _connector_kwargs(stack)
        params["messages"][0]["content"] = prompt
        with pytest.raises(APIStatusError) as failure:
            with client.beta.messages.stream(**params) as stream:
                list(stream)
        assert failure.value.status_code == 503
        error = failure.value.response.json()
        assert error["type"] == "error"
        if prompt == "Messages upstream error":
            assert error["error"]["message"] == "provider detail"
        else:
            assert "<html>" not in failure.value.response.text

    def test_sdk_receives_translated_call_before_arguments_finish(self, client, stack):
        model = stack["model"]
        model.release_first_round.clear()
        params = {**_connector_kwargs(stack), "model": "Qwen/Qwen3-8B"}
        try:
            with client.beta.messages.stream(**params) as stream:
                for event in stream:
                    if event.type == "content_block_start" and event.content_block.type == "mcp_tool_use":
                        assert stack["mcp"].calls("tools/call") == []
                        model.release_first_round.set()
                message = stream.get_final_message()
        finally:
            model.release_first_round.set()
        call, result, text = message.content
        assert (call.server_name, call.name, call.input) == ("weather", "get_weather", {"city": "Paris"})
        assert result.tool_use_id == call.id
        assert result.content[0].text == weather_result(call.input)
        assert text.text == FINAL_TEXT and message.stop_reason == "end_turn"
        assert len(model.requests) == 2 and len(stack["mcp"].calls("tools/call")) == 1

    def test_encoded_first_model_round_returns_a_messages_http_error(self, client, stack):
        params = _connector_kwargs(stack)
        params["messages"][0]["content"] = "compressed model response"
        with pytest.raises(InternalServerError) as failure:
            with client.beta.messages.stream(**params) as stream:
                list(stream)
        assert failure.value.status_code == 502
        assert failure.value.response.headers["content-type"] == "application/json"
        assert failure.value.response.json()["error"]["type"] == "api_error"
        assert stack["model"].requests[0]["headers"]["accept-encoding"] == "identity"
        assert stack["mcp"].calls("tools/call") == []

    @pytest.mark.parametrize("stack", [{"max_state_bytes": 8000}], indirect=True)
    def test_oversize_mixed_results_end_the_message_with_an_error(self, client, stack, monkeypatch):
        monkeypatch.setattr("mcp_stub.weather_result", lambda _arguments: "x" * 6000)
        stack["model"].release_first_round.set()
        params = _connector_kwargs(stack)
        params["tools"].append({"name": "local", "input_schema": {"type": "object"}})
        blocks = []
        with pytest.raises(APIStatusError, match="retained-state limit"):
            with client.beta.messages.stream(**params) as stream:
                for event in stream:
                    if event.type == "content_block_start":
                        blocks.append(event.content_block.type)
        assert blocks.count("mcp_tool_use") == 2 and "tool_use" in blocks
        assert len(stack["mcp"].calls("tools/call")) == 2
        assert len(stack["model"].requests) == 1

    @pytest.mark.parametrize("stack", [{"max_state_bytes": 8000}], indirect=True)
    def test_current_headers_and_round_history_share_the_router_budget(self, client, stack):
        stack["model"].release_first_round.set()
        params = _connector_kwargs(stack)
        params["messages"][0]["content"] = "large round headers"
        seen = []
        with pytest.raises(APIStatusError, match="retained-state limit") as failure:
            with client.beta.messages.stream(**params) as stream:
                seen.extend(event.type for event in stream)
        assert failure.value.status_code == 200 and seen.count("message_start") == 1
        assert len(stack["model"].requests) == 1 and not stack["mcp"].calls("tools/call")

    @pytest.mark.parametrize("stack", [{"outbound_header": ("X-MCP-Client", "praxis-ai-gateway")}], indirect=True)
    def test_outbound_chain_runs_on_every_mcp_exchange(self, client, stack):
        response = client.beta.messages.create(**_connector_kwargs(stack))

        assert [block.type for block in response.content][-1] == "text"
        methods = [message.get("method") for message in stack["mcp"].requests]
        assert "tools/list" in methods and "tools/call" in methods, methods
        assert stack["mcp"].headers, "the MCP server received no requests"
        assert all(h.get("x-mcp-client") == "praxis-ai-gateway" for h in stack["mcp"].headers), (
            "every MCP request passes through the bound outbound chain"
        )

    @pytest.mark.parametrize("stack", [{"connector_max_body_bytes": 2048}], indirect=True)
    @pytest.mark.parametrize("prompt", ["truncated HTTP error", "oversized HTTP error"])
    def test_partial_http_error_ends_as_a_transport_failure(self, stack, prompt):
        """Preserve incomplete chunked responses under RFC 9112 Sections 7.1 and 8.

        https://datatracker.ietf.org/doc/html/rfc9112#section-8
        """
        params = _connector_kwargs(stack)
        params.pop("betas")
        params["stream"] = True
        params["messages"][0]["content"] = prompt
        gate = stack["model"].release_first_round
        gate.clear()
        conn = HTTPConnection("127.0.0.1", stack["proxy_port"], timeout=4)
        try:
            conn.request("POST", "/v1/messages", json.dumps(params), {
                "content-type": "application/json", "anthropic-beta": BETA,
            })
            response = conn.getresponse()
            assert response.status == 503
            prefix = b'{"type":"error",'
            assert response.read(len(prefix)) == prefix
            gate.set()
            with pytest.raises(IncompleteRead) as failure:
                response.read()
            assert failure.value.partial == b""
        finally:
            gate.set()
            conn.close()

    @pytest.mark.parametrize("model_name,rounds,calls", [(MODEL, 3, 3), ("Qwen/Qwen3-8B", 2, 1)])
    def test_message_stop_completes_each_round_before_backend_trailers(
        self, stack, client, model_name, rounds, calls
    ):
        params = {**_connector_kwargs(stack), "model": model_name}
        params["messages"][0]["content"] = "hold after message stop"
        model = stack["model"]
        model.release_first_round.set()
        model.release_message_eof.clear()
        try:
            with client.with_options(timeout=4).beta.messages.stream(**params) as stream:
                message = stream.get_final_message()
            assert message.stop_reason == "end_turn" and message.content[-1].text == FINAL_TEXT
            assert len(model.requests) == rounds and len(stack["mcp"].calls("tools/call")) == calls
        finally:
            model.release_message_eof.set()

    def test_provider_error_closes_client_response_before_upstream_eof(self, stack):
        params = _connector_kwargs(stack)
        params.pop("betas")
        params["stream"] = True
        params["messages"][0]["content"] = "hold after error"
        gate = stack["model"].release_first_round
        gate.clear()
        conn = HTTPConnection("127.0.0.1", stack["proxy_port"], timeout=4)
        try:
            conn.request("POST", "/v1/messages", json.dumps(params), {
                "content-type": "application/json", "anthropic-beta": BETA,
            })
            response = conn.getresponse()
            assert response.status == 200
            body = response.read()
            assert body.count(b"event: error") == 1 and b"model interrupted" in body
            assert b"event: message_start" in body and b"event: message_stop" not in body
        finally:
            gate.set()
            conn.close()

    @pytest.mark.parametrize("stack", [{"step_timeout_ms": 1500}], indirect=True)
    def test_step_timeout_during_mcp_call_terminates_the_open_message(self, client, stack, monkeypatch):
        gate = threading.Event()

        def held_result(arguments):
            gate.wait(timeout=10)
            return weather_result(arguments)

        monkeypatch.setattr("mcp_stub.weather_result", held_result)
        stack["model"].release_first_round.set()
        seen = []
        try:
            with pytest.raises(APIStatusError, match="MCP tool execution") as error:
                with client.beta.messages.stream(**_connector_kwargs(stack)) as stream:
                    seen.extend(event.type for event in stream)
            assert error.value.status_code == 200
        finally:
            gate.set()
        assert seen.count("message_start") == 1 and "message_stop" not in seen
        assert stack["mcp"].calls("tools/call")
        assert len(stack["model"].requests) == 1


# ---------------------------------------------------------------------------
# Broker chain (anthropic/mcp-broker-chain.yaml)
# ---------------------------------------------------------------------------

BROKER_CONFIG_PATH = "examples/configs/anthropic/mcp-broker-chain.yaml"
BROKER_TOKEN = "sdk-broker-token"
BROKER_ALLOWED = "tools__weather_get_weather"
BROKER_DENIED = "tools__weather_delete_forecast"


class _BrokerModelHandler(BaseHTTPRequestHandler):
    """Ask for the allowed and the denied broker tool, then answer."""

    protocol_version = "HTTP/1.1"
    tool_names = (BROKER_ALLOWED, BROKER_DENIED)

    def do_POST(self):  # noqa: N802 (http.server API)
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) or b"{}"
        request = json.loads(raw)
        self.server.captured.append({"raw": raw.decode(), "headers": dict(self.headers.items())})
        if _has_tool_result(request):
            content, stop = [{"type": "text", "text": FINAL_TEXT}], "end_turn"
        else:
            content = [
                {"type": "tool_use", "id": f"toolu_{index}", "name": name, "input": {"city": "Paris"}}
                for index, name in enumerate(self.tool_names)
            ]
            stop = "tool_use"
        if request.get("stream"):
            self._stream(content, stop)
            return
        body = _message(content, stop, (10, 5))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _stream(self, content, stop):
        events = [{"type": "message_start", "message": json.loads(_message([], None, (10, 0)))}]
        for index, block in enumerate(content):
            if block["type"] == "text":
                events += [
                    {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": block["text"]}},
                ]
            else:
                events += [
                    {"type": "content_block_start", "index": index, "content_block": {**block, "input": {}}},
                    {"type": "content_block_delta", "index": index,
                     "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}},
                ]
            events.append({"type": "content_block_stop", "index": index})
        events += [
            {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 5}},
            {"type": "message_stop"},
        ]
        body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


@pytest.fixture(scope="module")
def broker_stack(request):
    """Start the model and MCP stubs and a proxy on the broker-chain example."""
    try:
        binary = _find_binary()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))

    model_port = _free_port()
    model = ThreadingHTTPServer(("127.0.0.1", model_port), _BrokerModelHandler)
    model.captured = []
    threading.Thread(target=model.serve_forever, daemon=True).start()
    outage = getattr(request, "param", None)
    mcp = McpStub(fail_discovery=outage is not None).start()
    proxy_port = _free_port()
    with open(BROKER_CONFIG_PATH) as f:
        config = f.read()
    anchor = "                    - filter: load_balancer\n"
    assert config.count(anchor) == 1
    if outage == "full":
        before, tools = config.split("                          tools:\n", 1)
        _, after = tools.split(anchor, 1)
        config = before + "                          discover: true\n\n" + anchor + after
    elif outage == "partial":
        config = config.replace(
            anchor,
            "                        - name: unavailable\n"
            "                          cluster: weather-mcp\n"
            "                          path: /mcp\n"
            "                          discover: true\n\n"
            + anchor,
        )
    for old, new in [
        ("127.0.0.1:8080", f"127.0.0.1:{proxy_port}"),
        ('endpoints: ["127.0.0.1:3001"]', f'endpoints: ["127.0.0.1:{model_port}"]'),
        ('endpoints: ["127.0.0.1:8001"]', f'endpoints: ["127.0.0.1:{mcp.port}"]'),
    ]:
        replaced = config.replace(old, new)
        assert replaced != config, f"example drift: {old!r} not found"
        config = replaced
    fd, config_path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        f.write(config)
    log_fd, log_path = tempfile.mkstemp(suffix=".log")
    log_file = os.fdopen(log_fd, "w")
    proc = subprocess.Popen(
        [binary, "-c", config_path],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env={**os.environ, "RUST_LOG": "info,praxis_ai_apis::mcp_client=debug"},
    )
    started = False
    try:
        _wait_for_proxy(proxy_port)
        started = True
        yield {"proxy_port": proxy_port, "model": model, "mcp": mcp, "log": Path(log_path)}
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        model.shutdown()
        model.server_close()
        mcp.stop()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(f"\n=== Praxis logs ===\n{f.read()}", file=sys.stderr)
        os.unlink(config_path)
        os.unlink(log_path)


@pytest.fixture
def broker_client(broker_stack):
    broker_stack["model"].captured.clear()
    broker_stack["mcp"].requests.clear()
    broker_stack["mcp"].headers.clear()
    broker_stack["mcp"].deletes.clear()
    return Anthropic(
        base_url=f"http://127.0.0.1:{broker_stack['proxy_port']}",
        api_key="test-anthropic-key",
        max_retries=0,
        timeout=60,
    )


def _broker_kwargs(name: str = "tools") -> dict:
    return {
        "model": MODEL,
        "max_tokens": 512,
        "betas": [BETA],
        "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
        # The url is required by the Messages API; a broker connector never dials it.
        "mcp_servers": [{
            "type": "url", "url": "https://unused.example/mcp", "name": name, "authorization_token": BROKER_TOKEN,
        }],
        "tools": [{"type": "mcp_toolset", "mcp_server_name": name}],
    }


def _assert_broker_round(response, broker_stack):
    uses = [block for block in response.content if block.type == "mcp_tool_use"]
    results = [block for block in response.content if block.type == "mcp_tool_result"]
    assert [block.name for block in uses] == ["weather_get_weather", "weather_delete_forecast"]
    assert all(block.server_name == "tools" for block in uses)
    assert results[0].is_error is False
    assert results[0].content[0].text == weather_result({"city": "Paris"})
    assert results[1].is_error is True, "policy denies weather_delete_forecast"
    assert response.content[-1].text == FINAL_TEXT

    mcp = broker_stack["mcp"]
    assert len(mcp.calls("initialize")) == 1, "only the broker's backend session reaches the server"
    assert mcp.calls("tools/list") == [], "the broker answers the connector's tools/list"
    assert [(call["params"]["name"], call["params"]["arguments"]) for call in mcp.calls("tools/call")] == [
        ("get_weather", {"city": "Paris"})
    ]
    call_headers = [h for h, r in zip(mcp.headers, mcp.requests) if r.get("method") == "tools/call"]
    assert call_headers[0].get("authorization") == f"Bearer {BROKER_TOKEN}"
    for captured in broker_stack["model"].captured:
        assert BROKER_TOKEN not in captured["raw"] and BROKER_TOKEN not in json.dumps(captured["headers"])
    deadline = time.monotonic() + 5
    while not mcp.deletes and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(mcp.deletes) == 1, "the server receives the backend session DELETE when the request ends"


class TestAnthropicMcpBrokerChain:
    @pytest.mark.parametrize("broker_stack", ["full"], indirect=True)
    def test_discovery_failure_returns_messages_error(self, broker_client, broker_stack):
        with pytest.raises(InternalServerError) as failure:
            broker_client.beta.messages.create(**_broker_kwargs())

        assert failure.value.status_code == 502
        assert failure.value.response.json() == {
            "type": "error",
            "request_id": None,
            "error": {
                "type": "api_error",
                "message": "mcp_servers[0]: the MCP server could not list its tools",
            },
        }
        assert len(broker_stack["mcp"].calls("tools/list")) == 1
        assert broker_stack["mcp"].calls("tools/call") == []
        assert broker_stack["model"].captured == []

    @pytest.mark.parametrize("broker_stack", ["partial"], indirect=True)
    def test_partial_discovery_keeps_tools_and_reports_failed_server(self, broker_client, broker_stack):
        response = broker_client.beta.messages.create(**_broker_kwargs())

        assert response.content[-1].text == FINAL_TEXT
        assert len(broker_stack["mcp"].calls("tools/list")) == 1
        assert [call["params"]["name"] for call in broker_stack["mcp"].calls("tools/call")] == ["get_weather"]
        logs = re.sub(r"\x1b\[[0-9;]*m", "", broker_stack["log"].read_text())
        assert any(
            "MCP broker discovery incomplete" in line
            and "server=unavailable" in line
            and "reason=json_rpc_error" in line
            for line in logs.splitlines()
        )
        assert "stub discovery failed" not in logs

    def test_sdk_runs_tools_through_the_broker(self, broker_client, broker_stack):
        response = broker_client.beta.messages.create(**_broker_kwargs())
        _assert_broker_round(response, broker_stack)

    def test_sdk_stream_runs_tools_through_the_broker(self, broker_client, broker_stack):
        with broker_client.beta.messages.stream(**_broker_kwargs()) as stream:
            response = stream.get_final_message()
        _assert_broker_round(response, broker_stack)

    def test_unknown_server_name_is_rejected_without_dialing(self, broker_client, broker_stack):
        with pytest.raises(BadRequestError):
            broker_client.beta.messages.create(**_broker_kwargs("other"))
        assert broker_stack["mcp"].requests == []
        assert broker_stack["model"].captured == []



class _TwoServerModelHandler(_BrokerModelHandler):
    """Ask for one tool on each server, then answer."""

    tool_names = ("tools__weather_get_weather", "tools__clock_get_time")


@pytest.fixture(scope="module")
def two_server_stack(request):
    """Start the model stub, two real MCP servers, and a proxy on the broker example."""
    try:
        binary = _find_binary()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))

    weather = McpSdkServer("weather")
    request.addfinalizer(weather.stop)
    clock = McpSdkServer("clock")
    request.addfinalizer(clock.stop)
    model = ThreadingHTTPServer(("127.0.0.1", 0), _TwoServerModelHandler)
    model.captured = []
    threading.Thread(target=model.serve_forever, daemon=True).start()
    request.addfinalizer(model.server_close)
    request.addfinalizer(model.shutdown)
    proxy_port = _free_port()
    config = two_server_broker_config(Path(BROKER_CONFIG_PATH).read_text(), weather.port, clock.port)
    for old, new in [
        ("127.0.0.1:8080", f"127.0.0.1:{proxy_port}"),
        ('endpoints: ["127.0.0.1:3001"]', f'endpoints: ["127.0.0.1:{model.server_port}"]'),
    ]:
        assert old in config, f"example drift: {old!r} not found"
        config = config.replace(old, new)
    with tempfile.TemporaryDirectory() as directory:
        config_path, log_path = Path(directory) / "praxis.yaml", Path(directory) / "praxis.log"
        config_path.write_text(config)
        started = False
        with log_path.open("w") as log_file:
            proc = subprocess.Popen([binary, "-c", str(config_path)], stdout=log_file, stderr=subprocess.STDOUT)
            try:
                _wait_for_proxy(proxy_port)
                started = True
                yield {"proxy_port": proxy_port, "model": model, "weather": weather, "clock": clock}
            finally:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                if not started or request.session.testsfailed > 0:
                    print(f"\n=== Praxis logs ===\n{log_path.read_text()}", file=sys.stderr)


class TestAnthropicMcpBrokerTwoServers:
    @pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
    def test_sdk_lists_and_calls_tools_on_both_servers(self, two_server_stack, streaming):
        model, weather, clock = (two_server_stack[name] for name in ("model", "weather", "clock"))
        model.captured.clear()
        weather.clear()
        clock.clear()
        with Anthropic(
            base_url=f"http://127.0.0.1:{two_server_stack['proxy_port']}",
            api_key="test-anthropic-key",
            max_retries=0,
            timeout=60,
        ) as client:
            if streaming:
                with client.beta.messages.stream(**_broker_kwargs()) as stream:
                    response = stream.get_final_message()
            else:
                response = client.beta.messages.create(**_broker_kwargs())

        assert {tool["name"] for tool in json.loads(model.captured[0]["raw"])["tools"]} == {
            "tools__weather_get_weather",
            "tools__weather_get_weather_map",
            "tools__weather_get_report",
            "tools__weather_get_temperature",
            "tools__weather_get_summary",
            "tools__clock_get_time",
            "tools__clock_get_timezone",
        }
        uses = [block.name for block in response.content if block.type == "mcp_tool_use"]
        results = [block for block in response.content if block.type == "mcp_tool_result"]
        assert uses == ["weather_get_weather", "clock_get_time"]
        assert [block.is_error for block in results] == [False, False], results
        assert results[0].content[0].text == "72F and sunny in Paris"
        assert "12:00 PM in Paris" in results[1].content[0].text
        assert response.content[-1].text == FINAL_TEXT
        for server, tool in ((weather, "get_weather"), (clock, "get_time")):
            assert [call["params"]["name"] for call in server.calls("tools/call")] == [tool]
            assert set(server.header_values("authorization")) == {f"Bearer {BROKER_TOKEN}"}


REQUEST_NAMED_CONFIG_PATH = "examples/configs/anthropic/mcp-request-named-servers.yaml"
REQUEST_NAMED_TOKEN = "sdk-calendar-token"
REQUEST_NAMED_TOOL = "calendar__get_weather"
AMBIENT_KEY = "sdk-ambient-key"
AMBIENT_ASSERTION = "sdk-ambient-assertion"


class _RequestNamedModelHandler(BaseHTTPRequestHandler):
    """Ask for the request-named server's tool, then answer."""

    protocol_version = "HTTP/1.1"

    def do_POST(self):  # noqa: N802 (http.server API)
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) or b"{}"
        request = json.loads(raw)
        self.server.captured.append({"raw": raw.decode(), "headers": dict(self.headers.items())})
        if _has_tool_result(request):
            content, stop = [{"type": "text", "text": FINAL_TEXT}], "end_turn"
        else:
            content = [{"type": "tool_use", "id": "toolu_1", "name": REQUEST_NAMED_TOOL, "input": {"city": "Paris"}}]
            stop = "tool_use"
        body = _message(content, stop, (10, 5))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


@pytest.fixture(scope="module")
def request_named_stack(request):
    """Start the model and MCP stubs and a proxy on the request-named example."""
    try:
        binary = _find_binary()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))

    model_port = _free_port()
    model = ThreadingHTTPServer(("127.0.0.1", model_port), _RequestNamedModelHandler)
    model.captured = []
    threading.Thread(target=model.serve_forever, daemon=True).start()
    mcp = McpStub().start()
    proxy_port = _free_port()
    with open(REQUEST_NAMED_CONFIG_PATH) as f:
        config = f.read()
    for old, new in [
        ("127.0.0.1:8080", f"127.0.0.1:{proxy_port}"),
        ('endpoints: ["127.0.0.1:3001"]', f'endpoints: ["127.0.0.1:{model_port}"]'),
    ]:
        replaced = config.replace(old, new)
        assert replaced != config, f"example drift: {old!r} not found"
        config = replaced
    fd, config_path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        f.write(config)
    log_fd, log_path = tempfile.mkstemp(suffix=".log")
    log_file = os.fdopen(log_fd, "w")
    proc = subprocess.Popen([binary, "-c", config_path], stdout=log_file, stderr=subprocess.STDOUT)
    started = False
    try:
        _wait_for_proxy(proxy_port)
        started = True
        yield {"proxy_port": proxy_port, "model": model, "mcp": mcp}
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_file.close()
        model.shutdown()
        model.server_close()
        mcp.stop()
        if not started or request.session.testsfailed > 0:
            with open(log_path) as f:
                print(f"\n=== Praxis logs ===\n{f.read()}", file=sys.stderr)
        os.unlink(config_path)
        os.unlink(log_path)


@pytest.fixture
def request_named_client(request_named_stack):
    request_named_stack["model"].captured.clear()
    request_named_stack["mcp"].requests.clear()
    request_named_stack["mcp"].headers.clear()
    return Anthropic(
        base_url=f"http://127.0.0.1:{request_named_stack['proxy_port']}",
        api_key="test-anthropic-key",
        max_retries=0,
        timeout=60,
        # Headers sent to Praxis itself, which a request-named server must not receive.
        default_headers={
            "x-user-mcp-key": AMBIENT_KEY,
            "x-mcp-authorized": AMBIENT_ASSERTION,
            "x-tenant-id": "acme",
        },
    )


def _request_named_kwargs(url: str) -> dict:
    return {
        "model": MODEL,
        "max_tokens": 512,
        "betas": [BETA],
        "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
        "mcp_servers": [{
            "type": "url", "url": url, "name": "calendar", "authorization_token": REQUEST_NAMED_TOKEN,
        }],
        "tools": [{"type": "mcp_toolset", "mcp_server_name": "calendar"}],
    }


class TestAnthropicMcpRequestNamedServers:
    def test_sdk_runs_a_request_named_server_with_only_its_own_credential(
        self, request_named_client, request_named_stack
    ):
        mcp = request_named_stack["mcp"]
        response = request_named_client.beta.messages.create(
            **_request_named_kwargs(f"http://localhost:{mcp.port}/mcp")
        )

        results = [block for block in response.content if block.type == "mcp_tool_result"]
        assert [block.is_error for block in results] == [False]
        assert results[0].content[0].text == weather_result({"city": "Paris"})
        assert response.content[-1].text == FINAL_TEXT
        assert mcp.headers, "the request-named server is dialed"
        for headers in mcp.headers:
            assert headers.get("authorization") == f"Bearer {REQUEST_NAMED_TOKEN}"
            assert headers.get("host") == f"localhost:{mcp.port}"
            for name in ("x-user-mcp-key", "x-mcp-authorized", "x-tenant-id"):
                assert name not in headers, f"{name} must not reach a request-named server"
            assert AMBIENT_KEY not in json.dumps(headers) and AMBIENT_ASSERTION not in json.dumps(headers)

    def test_policy_denies_a_request_named_server_by_host(self, request_named_client, request_named_stack):
        mcp = request_named_stack["mcp"]
        # Same server, addressed by a host the example policy does not admit.
        with pytest.raises(APIStatusError):
            request_named_client.beta.messages.create(**_request_named_kwargs(f"http://127.0.0.1:{mcp.port}/mcp"))
        assert mcp.requests == []
        assert request_named_stack["model"].captured == []

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"] + sys.argv[1:]))
