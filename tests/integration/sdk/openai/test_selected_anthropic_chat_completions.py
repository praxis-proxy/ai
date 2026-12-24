#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["openai>=2.0,<4", "pytest>=8.0"]
# ///
"""Official OpenAI-client coverage for selected Anthropic Messages providers."""

import json
import os
import signal
import errno
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from openai import APIStatusError, OpenAI

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tests/integration/fixtures/inference/routing/openai-to-anthropic.json"
FAILOVER_EXAMPLE = ROOT / "examples/configs/inference/fallback-with-provider-translation.yaml"
MODEL = "fixture-openai-model"


def _ports(count: int) -> tuple[int, ...]:
    # Keep every socket bound until the whole group is chosen: releasing one
    # before choosing the next allows the OS to return the same port twice.
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(count)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return tuple(sock.getsockname()[1] for sock in sockets)


@pytest.mark.parametrize("count", [2, 3])
def test_port_group_prevents_immediate_reuse(monkeypatch, count):
    """An allocator that immediately reuses released ports must stay distinct."""
    socket_type = socket.socket
    with socket_type() as probe:
        probe.bind(("127.0.0.1", 0))
        preferred_port = probe.getsockname()[1]

    class ReusingSocket(socket_type):
        def bind(self, address):
            # Emulate a kernel preferring the last released port. If the
            # group still owns it, a real bind fails and we choose another.
            try:
                super().bind((address[0], preferred_port))
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
                super().bind(address)

    monkeypatch.setattr(socket, "socket", ReusingSocket)
    ports = _ports(count)
    assert len(set(ports)) == count, "proxy and mock backends must never share a port"


def _binary() -> str:
    configured = os.environ.get("PRAXIS_AI_BIN")
    if configured:
        return configured
    for candidate in ("target/debug/praxis-ai", "target/release/praxis-ai"):
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError("build praxis-ai-proxy or set PRAXIS_AI_BIN")


class _BackendState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.scripted: deque[tuple[int, str, bytes]] = deque()
        self.requests: list[tuple[str, dict[str, str], dict]] = []

    def script(self, status: int, content_type: str, body: dict | str) -> None:
        encoded = json.dumps(body).encode() if isinstance(body, dict) else body.encode()
        with self.lock:
            self.scripted.append((status, content_type, encoded))

    def take(self, path: str, headers: dict[str, str], body: bytes) -> tuple[int, str, bytes]:
        with self.lock:
            self.requests.append((path, headers, json.loads(body)))
            return self.scripted.popleft()


STATE = _BackendState()


@pytest.fixture(autouse=True)
def reset_backend_state():
    with STATE.lock:
        STATE.scripted.clear()
        STATE.requests.clear()


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers["content-length"])
        headers = {key.lower(): value for key, value in self.headers.items()}
        status, content_type, body = STATE.take(self.path, headers, self.rfile.read(length))
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        pass


def _message(content: list[dict], usage: dict, stop_reason: str = "end_turn") -> dict:
    return {
        "type": "message",
        "id": "msg_sdk",
        "role": "assistant",
        "model": "claude-fixture-model",
        "content": content,
        "stop_reason": stop_reason,
        "usage": usage,
    }


def _config(proxy_port: int, backend_port: int) -> dict:
    return {
        "listeners": [{"name": "proxy", "address": f"127.0.0.1:{proxy_port}", "filter_chains": ["main"]}],
        "filter_chains": [{
            "name": "main",
            "filters": [
                {"filter": "model_to_header", "header": "X-Model"},
                {"filter": "intelligent_route", "overlay_file": str(OVERLAY), "model_header": "X-Model",
                 "clusters": ["anthropic-backend"], "reload": {"enabled": False}},
                {"filter": "openai_chat_completions_to_anthropic_stream", "max_partial_event_bytes": 1048576,
                 "max_tool_blocks": 256},
                {"filter": "openai_chat_completions_to_anthropic",
                 "max_request_body_bytes": 2097152, "max_response_body_bytes": 1048576},
                {"filter": "credential_inject", "credentials": [{
                    "name": "anthropic-fixture-secret", "namespace": "grid-fixture", "key": "api-key",
                    "strategy": "apikey", "header": "x-api-key", "value": "fixture-only-dummy-token"}]},
                {"filter": "load_balancer", "clusters": [{
                    "name": "anthropic-backend", "endpoints": [f"127.0.0.1:{backend_port}"]}]},
            ],
        }],
        "admin": {},
        "shutdown_timeout_secs": 5,
        "insecure_options": {"allow_private_endpoints": True},
    }


def _failover_config(proxy_port: int, primary_port: int, fallback_port: int) -> str:
    """Render the checked-in cross-provider failover example for local SDK backends."""
    return (
        FAILOVER_EXAMPLE.read_text()
        .replace("127.0.0.1:8080", f"127.0.0.1:{proxy_port}")
        .replace("127.0.0.1:3001", f"127.0.0.1:{primary_port}")
        .replace("127.0.0.1:3002", f"127.0.0.1:{fallback_port}")
        .replace("tests/integration/fixtures/inference/routing/openai-to-anthropic.json", str(OVERLAY))
    )


@pytest.fixture(scope="module", params=["2023-06-01", "2026-10-21"])
def api_version(request):
    """Expose the selected contract independently of the SDK client."""
    return request.param


@pytest.fixture(scope="module")
def client(api_version):
    yield from _versioned_client(api_version)


@pytest.fixture(params=[
    ("2023-06-01", "2026-10-21", True),
    ("2023-06-01", "2026-10-21", False),
    ("2026-10-21", "2023-06-01", True),
    ("2026-10-21", "2023-06-01", False),
])
def protocol_client(request):
    """Exercise conflicting native defaults in either filter order."""
    version, default, first = request.param
    for sdk in _versioned_client(version, default, first):
        yield sdk, version


def _versioned_client(version, protocol_version=None, protocol_first=True, *, allow_lossy_features=()):
    """Run a translated route with an optional native protocol filter."""
    proxy_port, backend_port = _ports(2)
    backend = ThreadingHTTPServer(("127.0.0.1", backend_port), _Handler)
    thread = threading.Thread(target=backend.serve_forever, daemon=True)
    thread.start()
    with tempfile.TemporaryDirectory() as directory:
        config = Path(directory) / "praxis.yaml"
        settings = _config(proxy_port, backend_port)
        filters = settings["filter_chains"][0]["filters"]
        translator = next(f for f in filters if f["filter"] == "openai_chat_completions_to_anthropic")
        translator["api_version"] = version
        if allow_lossy_features:
            translator["allow_lossy_features"] = list(allow_lossy_features)
        if protocol_version is not None:
            protocol = {"filter": "anthropic_messages_protocol", "default_version": protocol_version}
            position = filters.index(translator) + (0 if protocol_first else 1)
            filters.insert(position, protocol)
        config.write_text(json.dumps(settings))
        proc = subprocess.Popen([_binary(), "-c", str(config)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                try:
                    with socket.create_connection(("127.0.0.1", proxy_port), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("Praxis did not start")
            with OpenAI(api_key="caller-only", base_url=f"http://127.0.0.1:{proxy_port}/v1",
                        max_retries=0, timeout=10) as sdk:
                yield sdk
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    backend.shutdown()
    thread.join(timeout=5)


@pytest.fixture
def translation_disabled_client():
    """OpenAI client for verifying the disabled server-side translation policy."""
    proxy_port, backend_port = _ports(2)
    with tempfile.TemporaryDirectory() as directory:
        config = Path(directory) / "praxis.yaml"
        config.write_text(json.dumps(_config(proxy_port, backend_port, api_translation_enabled=False)))
        proc = subprocess.Popen([_binary(), "-c", str(config)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                try:
                    with socket.create_connection(("127.0.0.1", proxy_port), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("Praxis did not start")
            with OpenAI(api_key="caller-only", base_url=f"http://127.0.0.1:{proxy_port}/v1",
                        max_retries=0, timeout=10) as sdk:
                yield sdk
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


@pytest.fixture
def failover_client():
    """OpenAI SDK client backed by the checked-in cross-provider failover example."""
    proxy_port, primary_port, fallback_port = _ports(3)
    primary = ThreadingHTTPServer(("127.0.0.1", primary_port), _Handler)
    fallback = ThreadingHTTPServer(("127.0.0.1", fallback_port), _Handler)
    primary_thread = threading.Thread(target=primary.serve_forever, daemon=True)
    fallback_thread = threading.Thread(target=fallback.serve_forever, daemon=True)
    primary_thread.start()
    fallback_thread.start()
    try:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "praxis.yaml"
            log = Path(directory) / "praxis.log"
            config.write_text(_failover_config(proxy_port, primary_port, fallback_port))
            with log.open("w") as log_file:
                proc = subprocess.Popen([_binary(), "-c", str(config)], stdout=subprocess.DEVNULL, stderr=log_file)
                try:
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        try:
                            with socket.create_connection(("127.0.0.1", proxy_port), timeout=0.2):
                                break
                        except OSError:
                            time.sleep(0.1)
                    else:
                        raise TimeoutError(f"Praxis did not start:\n{log.read_text()}")
                    with OpenAI(api_key="caller-only", base_url=f"http://127.0.0.1:{proxy_port}/v1",
                                max_retries=0, timeout=10) as sdk:
                        yield sdk
                finally:
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
    finally:
        primary.shutdown()
        fallback.shutdown()
        primary_thread.join(timeout=5)
        fallback_thread.join(timeout=5)


def test_json_and_cached_usage(client: OpenAI) -> None:
    STATE.script(200, "application/json", _message(
        [{"type": "text", "text": "hello"}],
        {"input_tokens": 10, "cache_read_input_tokens": 1000,
         "cache_creation_input_tokens": 50, "output_tokens": 4},
    ))
    response = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "hi"}], max_tokens=16)
    assert response.choices[0].message.content == "hello", "Anthropic text must reach the OpenAI message"
    assert response.usage.prompt_tokens == 1060, "cache tokens must count toward prompt usage"
    assert response.usage.completion_tokens == 4, "Anthropic output tokens must become completion tokens"
    assert response.usage.total_tokens == 1064, "total tokens must include cache and output tokens"
    path, _headers, upstream = STATE.requests[-1]
    assert path == "/v1/messages", "selected Anthropic requests must use the Messages path"
    assert upstream["model"] == "claude-fixture-model", "selected target model must reach Anthropic"


def test_anthropic_backend_wire_headers(client: OpenAI, api_version) -> None:
    STATE.script(200, "application/json", _message(
        [{"type": "text", "text": "hello"}],
        {"input_tokens": 10, "output_tokens": 4},
    ))
    client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": "hi"}], max_tokens=16,
        extra_headers={"anthropic-version": "caller-version"},
    )
    path, headers, _upstream = STATE.requests[-1]
    assert path == "/v1/messages", "selected Anthropic requests must use the Messages path"
    assert headers.get("anthropic-version") == api_version, (
        "the selected Anthropic route must pin the API version on the backend request"
    )
    assert headers.get("x-api-key") == "fixture-only-dummy-token", (
        "the injected provider credential must travel in x-api-key"
    )
    assert "authorization" not in headers, (
        "the caller's OpenAI authorization header must not leak to the Anthropic backend"
    )


@pytest.fixture(scope="module")
def single_choice_fallback_client(api_version):
    yield from _versioned_client(api_version, allow_lossy_features=("multiple_choices",))


@pytest.mark.parametrize("stream", [False, True])
def test_multiple_choices_rejected_before_provider_contact(client: OpenAI, stream: bool) -> None:
    STATE.script(200, "application/json", _message(
        [{"type": "text", "text": "one"}], {"input_tokens": 1, "output_tokens": 1},
    ))
    with pytest.raises(APIStatusError) as caught:
        client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "hi"}], n=2, stream=stream)
    assert caught.value.status_code == 400
    assert "administrator" in caught.value.message
    assert STATE.requests == []


def test_multiple_choices_opt_in_returns_one_choice(single_choice_fallback_client: OpenAI) -> None:
    STATE.script(200, "application/json", _message(
        [{"type": "text", "text": "single choice"}], {"input_tokens": 1, "output_tokens": 1},
    ))
    response = single_choice_fallback_client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": "hi"}], n=2,
    )
    choice, = response.choices
    assert choice.message.content == "single choice"
    (path, _, upstream), = STATE.requests
    assert path == "/v1/messages"
    assert "n" not in upstream


def test_legacy_omitted_tokens_and_ignored_openai_options(client: OpenAI) -> None:
    STATE.script(200, "application/json", _message(
        [{"type": "text", "text": "compatibility"}], {"input_tokens": 1, "output_tokens": 1},
    ))
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "hello"}],
        user="customer-42",
        n=1,
        seed=17,
        parallel_tool_calls=True,
    )
    assert response.choices[0].message.content == "compatibility", "accepted compatibility options must preserve the translated response"
    assert len(response.choices) == 1, "n=1 requests one completion"
    _, _headers, upstream = STATE.requests[-1]
    assert upstream["max_tokens"] == 4096, "omitted token limits must use the compatibility default"
    assert upstream["model"] == "claude-fixture-model", "the selected provider model must replace the client model"
    for field in ("user", "n", "seed", "parallel_tool_calls"):
        assert field not in upstream, f"legacy compatibility field {field} must not leak into Anthropic JSON"


def test_data_and_remote_image_urls_are_translated_without_fetching(client: OpenAI) -> None:
    STATE.script(200, "application/json", _message(
        [{"type": "text", "text": "image received"}], {"input_tokens": 2, "output_tokens": 2},
    ))
    client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": "before"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC", "detail": "high"}},
            {"type": "text", "text": "after"},
            {"type": "image_url", "image_url": {"url": "https://images.example.test/image.png"}},
        ]}],
        max_tokens=16,
    )
    path, _headers, upstream = STATE.requests[-1]
    assert path == "/v1/messages", "image requests must use the Anthropic Messages endpoint"
    content = upstream["messages"][0]["content"]
    assert [block["type"] for block in content] == ["text", "image", "text", "image"], "conversion must preserve text and image ordering"
    assert content[1]["source"] == {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"}, "inline images must retain their original base64 data and media type"
    assert content[3]["source"] == {"type": "url", "url": "https://images.example.test/image.png"}, "remote images must remain URL references"


def test_assistant_image_is_rejected_before_provider_contact(client: OpenAI) -> None:
    with pytest.raises(APIStatusError) as caught:
        client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": [
                    {"type": "image_url", "image_url": {"url": "https://images.example.test/image.png"}},
                ]},
            ],
            max_tokens=16,
        )
    assert caught.value.status_code == 400, "unsupported or malformed images must return a client error"
    assert "Move the image to a user message or replace it with text" in caught.value.response.json()["error"]["message"]
    assert not STATE.requests, "unsupported image roles must be rejected before provider contact"


def test_unsupported_message_role_gets_role_guidance(client: OpenAI) -> None:
    with pytest.raises(APIStatusError) as caught:
        client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "function", "name": "lookup", "content": "hello"}],
            max_tokens=16,
        )
    assert caught.value.status_code == 400
    error = caught.value.response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert "unsupported Chat Completions message role" in error["message"]
    assert "Use `system`, `developer`, `user`, `assistant`, or `tool`." in error["message"]
    assert not STATE.requests, "unsupported roles must be rejected before provider contact"


def test_malformed_image_is_rejected_before_provider_contact(client: OpenAI) -> None:
    with pytest.raises(APIStatusError) as caught:
        client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,%%%"}},
            ]}],
            max_tokens=16,
        )
    assert caught.value.status_code == 400, "unsupported or malformed images must return a client error"
    assert not STATE.requests, "malformed image data must be rejected before contacting the provider"


def test_null_cache_usage(client: OpenAI) -> None:
    STATE.script(200, "application/json", _message(
        [{"type": "text", "text": "hello"}],
        {"input_tokens": 10, "cache_read_input_tokens": None,
         "cache_creation_input_tokens": None, "output_tokens": 4},
    ))
    response = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "hi"}], max_tokens=16)
    assert response.choices[0].message.content == "hello", "nullable Anthropic usage must not discard translated text"
    assert response.usage.prompt_tokens == 10, "null cache counters must add no prompt tokens"
    assert response.usage.total_tokens == 14, "null cache counters must add no total tokens"


def _anthropic_events() -> str:
    return (
        'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_sdk",'
        '"usage":{"input_tokens":10,"cache_read_input_tokens":1000,'
        '"cache_creation_input_tokens":50}}}\n\n'
        'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
        '"content_block":{"type":"text","text":""}}\n\n'
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        '"delta":{"type":"text_delta","text":"hello"}}\n\n'
        'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
        'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        '"usage":{"output_tokens":4}}\n\n'
        'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    )


def test_empty_stream_response_rejected_502(client: OpenAI, api_version) -> None:
    """Reject an empty provider SSE response before starting the OpenAI stream."""
    STATE.script(200, "text/event-stream", "")
    with pytest.raises(APIStatusError) as caught:
        client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": "hi"}],
            stream=True, max_tokens=16,
        )

    expected = {
        "message": (
            "Anthropic provider stream ended before delivering any content. "
            "Ask your platform administrator to verify that the upstream is "
            "configured for Anthropic Messages-format streaming."
        ),
        "type": "server_error",
        "code": "internal_error",
        "param": None,
    }
    error = caught.value
    assert error.status_code == 502
    assert error.response.headers["content-type"].startswith("application/json")
    assert error.response.json() == {"error": expected}, "wire response must use the OpenAI envelope"
    assert error.body == expected, "the SDK unwraps the wire envelope's error object"
    [(path, headers, upstream)] = STATE.requests
    assert path == "/v1/messages"
    assert headers["anthropic-version"] == api_version
    assert upstream["stream"] is True


def test_streaming_and_terminal_usage(client: OpenAI) -> None:
    events = _anthropic_events()
    STATE.script(200, "text/event-stream", events)
    chunks = list(client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": "hi"}], stream=True,
        stream_options={"include_usage": True}, max_tokens=16,
    ))
    assert any(chunk.choices and chunk.choices[0].delta.content == "hello" for chunk in chunks), "Anthropic SSE text must reach OpenAI chunks"
    assert chunks[-1].usage.prompt_tokens == 1060, "SSE cache tokens must count toward prompt usage"
    assert chunks[-1].usage.total_tokens == 1064, "SSE total usage must include cache and output tokens"


@pytest.mark.parametrize("stream", [False, True])
def test_failover_example_supports_explicit_stream_modes(failover_client: OpenAI, stream: bool) -> None:
    """The SDK must receive translated fallback responses in both IRR transport modes."""
    STATE.script(503, "application/json", {"error": "primary unavailable"})
    if stream:
        events = (
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_failover_stream",'
            '"usage":{"input_tokens":3,"output_tokens":0}}}\n\n'
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
            '"content_block":{"type":"text","text":""}}\n\n'
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
            '"delta":{"type":"text_delta","text":"failover"}}\n\n'
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
            '"usage":{"output_tokens":2}}\n\n'
            'event: message_stop\ndata: {"type":"message_stop"}\n\n'
        )
        STATE.script(200, "text/event-stream", events)
        chunks = list(failover_client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": "hi"}], stream=True, max_tokens=16,
        ))
        assert any(
            chunk.choices and chunk.choices[0].delta.content == "failover" for chunk in chunks
        ), "translated fallback SSE must reach the OpenAI client"
    else:
        STATE.script(200, "application/json", _message(
            [{"type": "text", "text": "failover"}], {"input_tokens": 3, "output_tokens": 2},
        ))
        response = failover_client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": "hi"}], stream=False, max_tokens=16,
        )
        assert response.choices[0].message.content == "failover", "translated fallback JSON must reach the OpenAI client"

    assert [path for path, _, _ in STATE.requests] == ["/v1/chat/completions", "/v1/messages"]
    assert STATE.requests[0][2]["stream"] is stream, "primary must receive the SDK stream selection"


@pytest.mark.parametrize(("selection", "expected"), [
    ({}, {"type": "auto", "disable_parallel_tool_use": True}),
    ({"tool_choice": "auto"}, {"type": "auto", "disable_parallel_tool_use": True}),
    ({"tool_choice": "required"}, {"type": "any", "disable_parallel_tool_use": True}),
    ({"tool_choice": {"type": "function", "function": {"name": "weather"}}},
     {"type": "tool", "name": "weather", "disable_parallel_tool_use": True}),
    ({"tool_choice": "none"}, {"type": "none"}),
])
def test_sequential_tool_selection(client: OpenAI, selection, expected) -> None:
    if expected["type"] in ("any", "tool"):
        content = [{"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {}}]
        stop_reason = "tool_use"
    else:
        content = [{"type": "text", "text": "sunny"}]
        stop_reason = "end_turn"
    STATE.script(200, "application/json", _message(content, {"input_tokens": 4, "output_tokens": 2}, stop_reason))
    client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": "weather?"}],
        tools=[{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}],
        parallel_tool_calls=False, **selection,
    )
    path, _headers, body = STATE.requests[-1]
    assert path == "/v1/messages"
    assert body["tool_choice"] == expected
    assert "parallel_tool_calls" not in body


def test_tool_call_and_result_round_trip(client: OpenAI) -> None:
    STATE.script(200, "application/json", _message(
        [{"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Oslo"}}],
        {"input_tokens": 3, "output_tokens": 2}, "tool_use",
    ))
    tools = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]
    first = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": "weather?"}], tools=tools, max_tokens=16,
    )
    call = first.choices[0].message.tool_calls[0]
    assert call.function.name == "weather", "Anthropic tool use must become an OpenAI function call"
    assert json.loads(call.function.arguments) == {"city": "Oslo"}, "tool arguments must retain the provider input"
    STATE.script(200, "application/json", _message(
        [{"type": "text", "text": "sunny"}], {"input_tokens": 4, "output_tokens": 2},
    ))
    second = client.chat.completions.create(model=MODEL, messages=[
        {"role": "user", "content": "weather?"},
        first.choices[0].message.model_dump(exclude_none=True),
        {"role": "tool", "tool_call_id": call.id, "content": "sunny"},
    ], tools=tools, max_tokens=16)
    assert second.choices[0].message.content == "sunny", "tool-result round trip must return translated text"
    assert STATE.requests[-1][2]["messages"][-1]["content"][0]["type"] == "tool_result", "OpenAI tool results must become Anthropic tool_result blocks"


@pytest.mark.parametrize("status", [429, 529])
def test_provider_error_preserves_status(client: OpenAI, status: int) -> None:
    STATE.script(status, "application/json", {"type": "error", "error": {"message": "busy"}})
    with pytest.raises(APIStatusError) as caught:
        client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "hi"}], max_tokens=16)
    assert caught.value.status_code == status, "provider HTTP status must survive translation"
    body = caught.value.response.json()
    assert body["error"]["code"] == ("rate_limit_exceeded" if status == 429 else "internal_error"), \
        "OpenAI error code must be the shared table's string code"
    assert body["error"]["param"] is None, "the shared envelope carries a null param"
    assert body["error"]["type"] == ("rate_limit_error" if status == 429 else "server_error"), "OpenAI error type must match provider status"


@pytest.mark.parametrize("field,value", [
    ("temperature", 0), ("temperature", 1), ("temperature", 0.5),
    ("top_p", 1), ("top_p", 0.9),
])
@pytest.mark.parametrize("stream", [False, True])
def test_sampling_reaches_upstream_unchanged(client: OpenAI, api_version, field, value, stream) -> None:
    """Both configured versions forward defaults and non-defaults unchanged."""
    if stream:
        STATE.script(200, "text/event-stream", _anthropic_events())
    else:
        STATE.script(200, "application/json", _message(
            [{"type": "text", "text": "hello"}], {"input_tokens": 1, "output_tokens": 1},
        ))
    response = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": "hi"}],
        max_tokens=16, stream=stream, extra_body={field: value},
    )
    if stream:
        assert list(response), "streaming sampling requests must reach the backend"
    else:
        assert response.choices[0].message.content == "hello"
    assert STATE.requests[-1][2][field] == value, "sampling must not change"
    assert STATE.requests[-1][1]["anthropic-version"] == api_version


@pytest.mark.parametrize("stream", [False, True])
def test_sampling_rejection_comes_from_upstream(client: OpenAI, api_version, stream) -> None:
    """The backend owns sampling validation; its error reaches the OpenAI client."""
    STATE.script(400, "application/json", {
        "type": "error", "error": {"type": "invalid_request_error", "message": "fixture backend rejected sampling"},
    })
    with pytest.raises(APIStatusError) as exc:
        client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": "hi"}],
            max_tokens=16, stream=stream, extra_body={"temperature": 0.5, "top_p": 0.9},
        )
    assert exc.value.status_code == 400
    assert exc.value.response.json()["error"] == {
        "code": "invalid_request", "type": "invalid_request_error",
        "message": "fixture backend rejected sampling", "param": None,
    }
    assert len(STATE.requests) == 1, "sampling must reach the backend before rejection"
    _, headers, body = STATE.requests[0]
    assert headers["anthropic-version"] == api_version
    assert body["temperature"] == 0.5 and body["top_p"] == 0.9


@pytest.mark.parametrize("caller_version", [None, "caller-version"])
def test_protocol_default_cannot_override_translation(protocol_client, caller_version):
    """The translator selects the wire version without changing sampling."""
    sdk, version = protocol_client
    headers = {} if caller_version is None else {"anthropic-version": caller_version}
    sampling = {"temperature": 0.5}
    STATE.script(200, "application/json", _message(
        [{"type": "text", "text": "hello"}], {"input_tokens": 1, "output_tokens": 1},
    ))
    sdk.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": "hi"}], max_tokens=16,
        extra_headers=headers, extra_body=sampling,
    )
    _path, wire_headers, body = STATE.requests[-1]
    assert wire_headers["anthropic-version"] == version, "translator must own the wire contract"
    if sampling:
        assert body["temperature"] == 0.5, "sampling must survive a conflicting native default"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
