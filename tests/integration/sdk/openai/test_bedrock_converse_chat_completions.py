#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "httpx>=0.27,<1",
#     "openai>=2.0,<3",
#     "pytest>=8.0,<9",
# ]
# ///
"""OpenAI Python SDK tests for the Bedrock Converse translation example.

The test starts a strict local Bedrock Runtime simulator and Praxis with
``examples/configs/bedrock/chat-completions-to-converse.yaml``. It verifies
that official OpenAI SDK calls work for finite and streaming completions.

Usage:
    cargo build -p praxis-ai-proxy
    uv run tests/integration/sdk/openai/test_bedrock_converse_chat_completions.py -s
"""

import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from openai import BadRequestError, OpenAI

MODEL = "anthropic.claude-3-haiku-20240307-v1:0"
CONFIG_PATH = "examples/configs/bedrock/chat-completions-to-converse.yaml"

# Translated shape of the multi-turn tool history in
# test_multi_turn_tool_history_reaches_bedrock. The backend rejects anything
# else, so the assertion proves the request translation.
MULTI_TURN_MESSAGES = [
    {"role": "user", "content": [{"text": "Which city is the capital of France?"}]},
    {
        "role": "assistant",
        "content": [
            {"text": "Let me look that up."},
            {
                "toolUse": {
                    "toolUseId": "call_1",
                    "name": "lookup",
                    "input": {"field": "capital", "country": "France"},
                }
            },
        ],
    },
    {
        "role": "user",
        "content": [
            {"toolResult": {"toolUseId": "call_1", "content": [{"text": "Paris"}]}}
        ],
    },
    {"role": "assistant", "content": [{"text": "Paris is the capital of France."}]},
]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _find_binary() -> str:
    configured = os.environ.get("PRAXIS_AI_BIN")
    if configured:
        if os.path.isfile(configured):
            return configured
        raise FileNotFoundError(f"PRAXIS_AI_BIN={configured!r} not found")
    for candidate in ["target/debug/praxis-ai", "target/release/praxis-ai"]:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        "praxis-ai binary not found — run `cargo build -p praxis-ai-proxy` first"
    )


def _eventstream_frame(event_type: str, payload: dict) -> bytes:
    headers = b"".join(
        _eventstream_string_header(name, value)
        for name, value in [
            (":message-type", "event"),
            (":event-type", event_type),
            (":content-type", "application/json"),
        ]
    )
    payload_bytes = json.dumps(payload, separators=(",", ":")).encode()
    total_length = 16 + len(headers) + len(payload_bytes)
    prelude = struct.pack(">II", total_length, len(headers))
    prelude_with_crc = prelude + struct.pack(">I", zlib.crc32(prelude))
    message = prelude_with_crc + headers + payload_bytes
    return message + struct.pack(">I", zlib.crc32(message))


def _eventstream_string_header(name: str, value: str) -> bytes:
    name_bytes = name.encode()
    value_bytes = value.encode()
    return (
        bytes([len(name_bytes)])
        + name_bytes
        + b"\x07"
        + struct.pack(">H", len(value_bytes))
        + value_bytes
    )


def _stream_body() -> bytes:
    events = [
        ("messageStart", {"role": "assistant"}),
        (
            "contentBlockDelta",
            {
                "contentBlockIndex": 0,
                "delta": {"reasoningContent": {"text": "Thinking"}},
            },
        ),
        (
            "contentBlockDelta",
            {
                "contentBlockIndex": 0,
                "delta": {"reasoningContent": {"signature": "opaque"}},
            },
        ),
        ("contentBlockStop", {"contentBlockIndex": 0}),
        ("contentBlockStart", {"contentBlockIndex": 1, "start": {}}),
        (
            "contentBlockDelta",
            {
                "contentBlockIndex": 1,
                "delta": {"text": "Paris is the capital of France."},
            },
        ),
        ("contentBlockStop", {"contentBlockIndex": 1}),
        ("messageStop", {"stopReason": "end_turn"}),
        (
            "metadata",
            {
                "usage": {"inputTokens": 12, "outputTokens": 7, "totalTokens": 19},
                "metrics": {"latencyMs": 1},
            },
        ),
    ]
    return b"".join(_eventstream_frame(event_type, payload) for event_type, payload in events)


class BedrockSimulatorHandler(BaseHTTPRequestHandler):
    server_version = "StrictBedrockSimulator/1.0"

    def do_POST(self) -> None:
        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length)
        try:
            request = json.loads(body)
            self._validate_request(request)
        except (AssertionError, json.JSONDecodeError) as exc:
            self._send_json(400, {"message": f"invalid Converse request: {exc}"})
            return

        if self.path.endswith("/converse-stream"):
            response = _stream_body()
            self.send_response(200)
            self.send_header("Content-Type", "application/vnd.amazon.eventstream")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            for offset in range(0, len(response), 17):
                self.wfile.write(response[offset : offset + 17])
                self.wfile.flush()
            return

        assert self.path.endswith("/converse"), self.path
        self._send_json(
            200,
            {
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "reasoningContent": {
                                    "reasoningText": {
                                        "text": "Thinking",
                                        "signature": "opaque",
                                    }
                                }
                            },
                            {"text": "Paris is the capital of France."},
                        ],
                    }
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 12, "outputTokens": 7, "totalTokens": 19},
                "metrics": {"latencyMs": 1},
            },
        )

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _validate_request(self, request: dict) -> None:
        expected_base = f"/model/{MODEL}/"
        assert self.path in {
            f"{expected_base}converse",
            f"{expected_base}converse-stream",
        }, self.path
        assert self.headers.get("Authorization", "").startswith("AWS4-HMAC-SHA256 ")
        assert self.headers.get("X-Amz-Date")
        assert self.headers.get("X-Amz-Content-Sha256")
        assert "model" not in request
        messages = request["messages"]
        if len(messages) > 1:
            assert messages == MULTI_TURN_MESSAGES, messages
            assert request["toolConfig"]["tools"][0]["toolSpec"]["name"] == "lookup"
            return
        assert messages == [
            {
                "role": "user",
                "content": [{"text": "What is the capital of France?"}],
            }
        ]


def _write_config(proxy_port: int, backend_port: int, *, allow_message_metadata: bool = False) -> str:
    with open(CONFIG_PATH, encoding="utf-8") as config_file:
        config = config_file.read()
    config = config.replace("0.0.0.0:8080", f"127.0.0.1:{proxy_port}")
    config = config.replace("127.0.0.1:3000", f"127.0.0.1:{backend_port}")
    if allow_message_metadata:
        marker = "# allow_lossy_features: [message_metadata]"
        assert marker in config
        config = config.replace(marker, "allow_lossy_features: [message_metadata]")
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w", encoding="utf-8") as config_file:
        config_file.write(config)
    return path


def _wait_for_proxy(port: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f"proxy did not start within {timeout}s")


def _launch_gateway(*, allow_message_metadata: bool = False):
    """Run the example config against a strict local Bedrock simulator."""
    backend = ThreadingHTTPServer(("127.0.0.1", 0), BedrockSimulatorHandler)
    backend_thread = threading.Thread(target=backend.serve_forever, daemon=True)
    backend_thread.start()

    proxy_port = _free_port()
    config_path = _write_config(
        proxy_port, backend.server_port, allow_message_metadata=allow_message_metadata
    )
    log_file = tempfile.NamedTemporaryFile(prefix="praxis-bedrock-", suffix=".log")
    env = os.environ.copy()
    env["AWS_ACCESS_KEY_ID"] = "TESTACCESSKEY"
    env["AWS_SECRET_ACCESS_KEY"] = "test-secret-key"
    proc = subprocess.Popen(
        [_find_binary(), "-c", config_path],
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_proxy(proxy_port)
        yield proxy_port
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        backend.shutdown()
        backend.server_close()
        backend_thread.join(timeout=5)
        os.unlink(config_path)
        log_file.close()


@pytest.fixture(scope="session")
def bedrock_gateway():
    yield from _launch_gateway()


@pytest.fixture(scope="session")
def bedrock_lossy_gateway():
    yield from _launch_gateway(allow_message_metadata=True)


@pytest.fixture(scope="session")
def openai_client(bedrock_gateway):
    return OpenAI(
        api_key="client-key-must-not-reach-bedrock",
        base_url=f"http://127.0.0.1:{bedrock_gateway}/v1",
        max_retries=0,
        timeout=10.0,
    )


@pytest.fixture(scope="session")
def lossy_openai_client(bedrock_lossy_gateway):
    return OpenAI(
        api_key="client-key-must-not-reach-bedrock",
        base_url=f"http://127.0.0.1:{bedrock_lossy_gateway}/v1",
        max_retries=0,
        timeout=10.0,
    )


def test_image_rejection_explains_how_to_change_the_request(openai_client: OpenAI) -> None:
    with pytest.raises(BadRequestError) as raised:
        openai_client.chat.completions.create(
            model=MODEL,
            messages=[{
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "https://example.test/image.png"}}],
            }],
        )
    assert raised.value.status_code == 400
    error = raised.value.response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "invalid_request"
    assert "Remove the image or replace it with a text description" in error["message"]
    assert "ask your platform administrator for an endpoint that supports it" in error["message"]


def test_unsupported_message_field_is_rejected_by_name(openai_client: OpenAI) -> None:
    with pytest.raises(BadRequestError) as raised:
        openai_client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Hello", "name": "alice"}],
        )

    assert raised.value.status_code == 400
    error = raised.value.response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert "`messages[].name`" in error["message"]
    assert (
        "ask your administrator to enable lossy translation for message metadata"
        in error["message"]
    )


def test_non_function_tool_call_type_is_rejected(openai_client: OpenAI) -> None:
    with pytest.raises(BadRequestError) as raised:
        openai_client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "user", "content": "Find a hotel."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "custom",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ],
                },
            ],
        )

    assert raised.value.status_code == 400
    error = raised.value.response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert "`messages[].tool_calls[].type`" in error["message"]


def test_message_metadata_opt_in_discards_metadata(
    lossy_openai_client: OpenAI,
) -> None:
    """With `allow_lossy_features: [message_metadata]`, metadata is dropped.

    The simulator asserts the exact translated upstream shape, so a 200 here
    also proves `messages[].name` never reached Bedrock.
    """
    response = lossy_openai_client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": "What is the capital of France?",
                "name": "alice",
            }
        ],
    )

    assert response.choices[0].message.content == "Paris is the capital of France."


def test_non_function_tool_call_type_is_rejected_even_with_opt_in(
    lossy_openai_client: OpenAI,
) -> None:
    """The metadata opt-in must not admit an unrepresentable tool-call type."""
    with pytest.raises(BadRequestError) as raised:
        lossy_openai_client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "user", "content": "Find a hotel."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "custom",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ],
                },
            ],
        )

    assert raised.value.status_code == 400
    error = raised.value.response.json()["error"]
    assert "`messages[].tool_calls[].type`" in error["message"]


def test_multi_turn_tool_history_reaches_bedrock(openai_client: OpenAI) -> None:
    response = openai_client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": "Which city is the capital of France?"},
            {
                "role": "assistant",
                "content": "Let me look that up.",
                "refusal": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"field": "capital", "country": "France"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "Paris"},
            {"role": "assistant", "content": "Paris is the capital of France."},
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {"type": "object"},
                },
            }
        ],
    )

    assert response.choices[0].message.content == "Paris is the capital of France."


def test_finite_chat_completion(openai_client: OpenAI) -> None:
    response = openai_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "What is the capital of France?"}],
    )

    assert response.object == "chat.completion"
    assert response.model == MODEL
    assert response.choices[0].message.content == "Paris is the capital of France."
    assert getattr(response.choices[0].message, "reasoning", None) == "Thinking"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage is not None
    assert response.usage.total_tokens == 19


def test_streaming_chat_completion(openai_client: OpenAI) -> None:
    stream = openai_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    chunks = list(stream)

    text = "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)
    finish_reasons = [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices]
    reasoning = "".join(
        getattr(chunk.choices[0].delta, "reasoning", None) or ""
        for chunk in chunks
        if chunk.choices
    )
    usage = [chunk.usage for chunk in chunks if chunk.usage is not None]
    assert text == "Paris is the capital of France."
    assert reasoning == "Thinking"
    assert "stop" in finish_reasons
    assert usage[-1].total_tokens == 19


def test_streaming_chat_completion_without_usage(openai_client: OpenAI) -> None:
    stream = openai_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        stream=True,
    )
    chunks = list(stream)

    text = "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)
    finish_reasons = [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices]
    usage = [chunk.usage for chunk in chunks if chunk.usage is not None]
    assert text == "Paris is the capital of France."
    assert "stop" in finish_reasons
    assert usage == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"] + sys.argv[1:]))
