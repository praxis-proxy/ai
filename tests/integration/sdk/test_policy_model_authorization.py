#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["anthropic>=1.17,<3", "openai>=3.26,<4", "pytest>=8.0", "pyyaml>=6.0"]
# ///
"""Exercise PPE model authorization through both official clients.

Boots Praxis with the policy-model-authorization example. Each provider
cluster points at a small local server that records the model it received and
answers with a minimal provider response. Allowed models must reach their
provider; denied models must raise each client's permission-denied error from
the example's single denial body without reaching any provider.

Usage:
    cargo build -p praxis-ai-proxy
    uv run tests/integration/sdk/test_policy_model_authorization.py -v
"""

import json
import signal
import subprocess
import sys
import threading
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import anthropic
import openai
import pytest
import yaml
from conftest import find_binary, free_port, wait_for_proxy

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "examples/configs/policy-model-authorization.yaml"

OPENAI_COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1735000000,
    "model": "gpt-4o-mini-2024-07-18",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hello"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
ANTHROPIC_MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-4-5-20250929",
    "content": [{"type": "text", "text": "hello"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


def provider_server(stack, reply, seen):
    """Answer every POST with ``reply`` and append the received model to ``seen``."""
    body = json.dumps(reply).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            seen.append(json.loads(self.rfile.read(length)).get("model"))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), Handler))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    stack.callback(thread.join)
    stack.callback(server.shutdown)
    return f"127.0.0.1:{server.server_port}"


@pytest.fixture(scope="module")
def gateway(tmp_path_factory):
    config = yaml.safe_load(EXAMPLE.read_text())
    config["shutdown_timeout_secs"] = 5
    seen = {"openai": [], "anthropic": []}
    with ExitStack() as stack:
        endpoints = {
            "openai": provider_server(stack, OPENAI_COMPLETION, seen["openai"]),
            "anthropic": provider_server(stack, ANTHROPIC_MESSAGE, seen["anthropic"]),
        }
        for chain in config["filter_chains"]:
            for entry in chain["filters"]:
                if entry["filter"] == "policy":
                    entry["config_path"] = str(ROOT / entry["config_path"])
                for cluster in entry.get("clusters", []):
                    cluster["endpoints"] = [endpoints[cluster["name"]]]
        port = free_port()
        config["listeners"][0]["address"] = f"127.0.0.1:{port}"
        path = tmp_path_factory.mktemp("policy-model-authorization") / "proxy.yaml"
        path.write_text(yaml.safe_dump(config))
        with subprocess.Popen([find_binary(), "-c", str(path)]) as proxy:
            try:
                wait_for_proxy(port)
                yield f"http://127.0.0.1:{port}", seen
            finally:
                proxy.send_signal(signal.SIGINT)
                try:
                    proxy.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proxy.kill()


@pytest.fixture
def seen(gateway):
    """Provider request log, cleared before each test."""
    _, log = gateway
    for models in log.values():
        models.clear()
    return log


@pytest.fixture(autouse=True, scope="module")
def _sanitize_sdk_headers():
    """Keep configured SDK headers out of the local gateway requests."""
    with pytest.MonkeyPatch.context() as env:
        env.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
        env.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
        yield


@pytest.fixture(scope="module")
def openai_client(gateway):
    url, _ = gateway
    with openai.OpenAI(api_key="unused", base_url=f"{url}/v1", max_retries=0, timeout=10) as client:
        yield client


@pytest.fixture(scope="module")
def anthropic_client(gateway):
    url, _ = gateway
    with anthropic.Anthropic(api_key="unused", base_url=url, max_retries=0, timeout=10) as client:
        yield client


MESSAGES = [{"role": "user", "content": "hello"}]


def assert_openai_denial(err):
    assert err.status_code == 403
    assert err.type == "permission_error"
    assert err.code == "model_not_allowed"
    assert err.param == "model"
    assert "not available" in err.message


def assert_anthropic_denial(err):
    assert err.status_code == 403
    assert err.body["type"] == "error"
    assert err.body["error"]["type"] == "permission_error"
    assert "not available" in err.body["error"]["message"]


class TestOpenAIClient:
    def test_allowed_model_reaches_provider(self, openai_client, seen):
        completion = openai_client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES)
        assert completion.choices[0].message.content == "hello"
        assert seen == {"openai": ["gpt-4o-mini-2024-07-18"], "anthropic": []}

    def test_denied_chat_completion_raises_permission_denied(self, openai_client, seen):
        with pytest.raises(openai.PermissionDeniedError) as denied:
            openai_client.chat.completions.create(model="gpt-4o", messages=MESSAGES)
        assert_openai_denial(denied.value)
        assert seen == {"openai": [], "anthropic": []}

    def test_denied_streaming_chat_completion_raises_permission_denied(self, openai_client, seen):
        with pytest.raises(openai.PermissionDeniedError) as denied:
            openai_client.chat.completions.create(model="gpt-4o", messages=MESSAGES, stream=True)
        assert_openai_denial(denied.value)
        assert seen == {"openai": [], "anthropic": []}

    def test_denied_response_raises_permission_denied(self, openai_client, seen):
        with pytest.raises(openai.PermissionDeniedError) as denied:
            openai_client.responses.create(model="gpt-4o", input="hello")
        assert_openai_denial(denied.value)
        assert seen == {"openai": [], "anthropic": []}


class TestAnthropicClient:
    def test_allowed_model_reaches_provider(self, anthropic_client, seen):
        message = anthropic_client.messages.create(model="claude-sonnet-4-5", max_tokens=16, messages=MESSAGES)
        assert message.content[0].text == "hello"
        assert seen == {"openai": [], "anthropic": ["claude-sonnet-4-5-20250929"]}

    def test_denied_message_raises_permission_denied(self, anthropic_client, seen):
        with pytest.raises(anthropic.PermissionDeniedError) as denied:
            anthropic_client.messages.create(model="claude-opus-4-1", max_tokens=16, messages=MESSAGES)
        assert_anthropic_denial(denied.value)
        assert seen == {"openai": [], "anthropic": []}

    def test_denied_streaming_message_raises_permission_denied(self, anthropic_client, seen):
        with pytest.raises(anthropic.PermissionDeniedError) as denied:
            anthropic_client.messages.create(
                model="claude-opus-4-1", max_tokens=16, messages=MESSAGES, stream=True
            )
        assert_anthropic_denial(denied.value)
        assert seen == {"openai": [], "anthropic": []}

    def test_openai_model_is_denied_on_messages(self, anthropic_client, seen):
        with pytest.raises(anthropic.PermissionDeniedError) as denied:
            anthropic_client.messages.create(model="gpt-4o-mini", max_tokens=16, messages=MESSAGES)
        assert_anthropic_denial(denied.value)
        assert seen == {"openai": [], "anthropic": []}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
