#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["anthropic>=1.17,<3", "openai>=3.26,<4", "pytest>=8.0", "pyyaml>=6.0"]
# ///
"""Exercise the principal-aware model catalog through both official clients.

Boots Praxis with the model-catalog example. Each upstream cluster points at a
small local server that only answers GET /v1/models, so the catalog is built
from discovered model lists and any forwarded catalog request would fail. The
openai server rejects a model list request without the key the example's
model_discovery chain injects, and the anthropic server rejects one without the
`anthropic-version` header that chain adds.

Usage:
    cargo build -p praxis-ai-proxy --features basic-auth-filter,model-catalog-filter
    uv run tests/integration/sdk/test_model_catalog.py -v
"""

import base64
import json
import re
import signal
import subprocess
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
EXAMPLE = ROOT / "examples/configs/model-catalog.yaml"

OPENAI_MODELS = {
    "object": "list",
    "data": [
        {"id": "gpt-4o", "object": "model", "created": 1715367049, "owned_by": "system"},
        {"id": "gpt-4o-mini", "object": "model", "created": 1721172741, "owned_by": "system"},
    ],
}
VLLM_MODELS = {
    "object": "list",
    "data": [
        {"id": "meta-llama/Llama-3.1-70B-Instruct", "object": "model", "created": 1735000000, "owned_by": "vllm"},
    ],
}
ANTHROPIC_MODELS = {
    "data": [
        {
            "id": "claude-sonnet-4-5",
            "type": "model",
            "display_name": "Claude Sonnet 4.5",
            "created_at": "2025-09-29T00:00:00Z",
            "capabilities": {
                "batch": {"supported": True},
                "citations": {"supported": True},
                "code_execution": {"supported": False},
                "context_management": {
                    "supported": True,
                    "clear_thinking_20251015": {"supported": True},
                    "clear_tool_uses_20250919": {"supported": True},
                    "compact_20260112": None,
                },
                "effort": {
                    "supported": True,
                    "low": {"supported": True},
                    "medium": {"supported": True},
                    "high": {"supported": True},
                    "max": {"supported": False},
                    "xhigh": None,
                },
                "image_input": {"supported": True},
                "pdf_input": {"supported": True},
                "structured_outputs": {"supported": True},
                "thinking": {
                    "supported": True,
                    "types": {"enabled": {"supported": True}, "adaptive": {"supported": False}},
                },
            },
            "max_input_tokens": 200000,
            "max_tokens": 64000,
        }
    ],
    "has_more": False,
    "first_id": "claude-sonnet-4-5",
    "last_id": "claude-sonnet-4-5",
}


def model_list_server(stack, listing, required_headers=None):
    """Serve ``listing`` from GET /v1/models, requiring ``required_headers``."""
    body = json.dumps(listing).encode()
    required = required_headers or {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/v1/models":
                self.send_error(404)
                return
            if any(self.headers.get(name) != value for name, value in required.items()):
                self.send_error(401)
                return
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


def discovery_headers(config, cluster):
    """Headers the example's model_discovery chain injects for ``cluster``."""
    chain = next(c for c in config["filter_chains"] if c["name"] == "model_discovery")
    return {
        rule["header"]: f"{rule.get('header_prefix', '')}{rule['value']}"
        for rule in chain["filters"][0]["clusters"]
        if rule["name"] == cluster
    }


@pytest.fixture(scope="module")
def gateway(tmp_path_factory):
    config = yaml.safe_load(EXAMPLE.read_text())
    config["shutdown_timeout_secs"] = 5
    with ExitStack() as stack:
        endpoints = {
            "openai": model_list_server(stack, OPENAI_MODELS, discovery_headers(config, "openai")),
            "vllm": model_list_server(stack, VLLM_MODELS),
            "anthropic": model_list_server(stack, ANTHROPIC_MODELS, discovery_headers(config, "anthropic")),
        }
        for cluster in config["clusters"]:
            cluster["endpoints"] = [endpoints[cluster["name"]]]
        port = free_port()
        config["listeners"][0]["address"] = f"127.0.0.1:{port}"
        path = tmp_path_factory.mktemp("model-catalog") / "proxy.yaml"
        path.write_text(yaml.safe_dump(config))
        with subprocess.Popen([find_binary(), "-c", str(path)]) as proxy:
            try:
                wait_for_proxy(port)
                yield f"http://127.0.0.1:{port}"
            finally:
                proxy.send_signal(signal.SIGINT)
                try:
                    proxy.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proxy.kill()


def basic_auth(username):
    match = re.search(r'password:\s*"([^"]+)"', EXAMPLE.read_text())
    assert match, "model-catalog.yaml must declare a Basic Auth password"
    token = base64.b64encode(f"{username}:{match.group(1)}".encode()).decode()
    return f"Basic {token}"


@pytest.fixture(scope="module")
def openai_client(gateway):
    def make(username):
        return openai.OpenAI(
            api_key="unused",
            base_url=f"{gateway}/v1",
            default_headers={"Authorization": basic_auth(username)},
            max_retries=0,
            timeout=10,
        )

    return make


@pytest.fixture(scope="module")
def anthropic_client(gateway):
    def make(username):
        return anthropic.Anthropic(
            api_key="unused",
            base_url=gateway,
            default_headers={"Authorization": basic_auth(username)},
            max_retries=0,
            timeout=10,
        )

    return make


class TestOpenAIClient:
    def test_list_is_filtered_per_principal(self, openai_client):
        with openai_client("viewer") as viewer, openai_client("ml-engineer") as engineer:
            assert [m.id for m in viewer.models.list()] == ["gpt-4o", "gpt4o", "gpt-4o-mini", "claude-sonnet-4-5"]
            assert [m.id for m in engineer.models.list()] == [
                "gpt-4o",
                "gpt4o",
                "gpt-4o-mini",
                "llama-70b",
                "claude-sonnet-4-5",
            ]

    def test_upstream_metadata_is_preserved(self, openai_client):
        with openai_client("viewer") as client:
            gpt = client.models.retrieve("gpt-4o")
            assert (gpt.created, gpt.owned_by) == (1715367049, "system")
            assert (gpt.model_extra or {})["praxis"] == {"aliases": ["gpt4o"]}, "no metadata comes from config"
            claude = client.models.retrieve("claude-sonnet-4-5")
            assert claude.created == 1759104000, "Anthropic created_at maps to created"
            assert (claude.model_extra or {})["praxis"]["display_name"] == "Claude Sonnet 4.5"

    def test_alias_and_upstream_id(self, openai_client):
        with openai_client("ml-engineer") as client:
            assert (client.models.retrieve("gpt4o").model_extra or {})["praxis"]["alias_of"] == "gpt-4o"
            assert client.models.retrieve("llama-70b").owned_by == "vllm"
            with pytest.raises(openai.NotFoundError):
                client.models.retrieve("meta-llama/Llama-3.1-70B-Instruct")

    def test_hidden_model_looks_unknown(self, openai_client):
        with openai_client("viewer") as client:
            with pytest.raises(openai.NotFoundError) as hidden:
                client.models.retrieve("llama-70b")
            with pytest.raises(openai.NotFoundError) as unknown:
                client.models.retrieve("no-such-model")
        assert hidden.value.code == unknown.value.code == "model_not_found"
        assert hidden.value.type == unknown.value.type == "invalid_request_error"


class TestAnthropicClient:
    def test_list_paginates_per_principal(self, anthropic_client):
        with anthropic_client("ml-engineer") as client:
            page = client.models.list(limit=2)
            assert [m.id for m in page.data] == ["claude-sonnet-4-5", "llama-70b"], "newest first"
            assert page.has_more and page.last_id == "llama-70b"
            assert [m.id for m in client.models.list(limit=10)] == [
                "claude-sonnet-4-5",
                "llama-70b",
                "gpt-4o-mini",
                "gpt-4o",
                "gpt4o",
            ]
            everything = [m.id for m in client.models.list(limit=1)]
            assert everything[-1] == "gpt4o", "auto-pagination follows after_id"
        with anthropic_client("viewer") as client:
            assert "llama-70b" not in [m.id for m in client.models.list()]

    def test_unknown_cursor_is_rejected(self, anthropic_client):
        with anthropic_client("viewer") as client:
            with pytest.raises(anthropic.BadRequestError) as unknown:
                client.models.list(limit=1, after_id="no-such-model")
            with pytest.raises(anthropic.BadRequestError) as hidden:
                client.models.list(limit=1, after_id="llama-70b")
        assert unknown.value.status_code == hidden.value.status_code == 400
        assert str(unknown.value) == str(hidden.value), "a hidden cursor looks unknown"
        assert "after_id: no model in this list has this ID" in str(unknown.value)

    def test_retrieve_maps_upstream_metadata(self, anthropic_client):
        with anthropic_client("viewer") as client:
            claude = client.models.retrieve("claude-sonnet-4-5")
            assert claude.type == "model"
            assert claude.display_name == "Claude Sonnet 4.5"
            assert claude.created_at.isoformat() == "2025-09-29T00:00:00+00:00"
            assert claude.max_input_tokens == 200000
            assert claude.max_tokens == 64000
            assert claude.capabilities.thinking.types.enabled.supported is True
            assert claude.capabilities.thinking.types.adaptive.supported is False
            gpt = client.models.retrieve("gpt-4o")
            assert gpt.display_name == "gpt-4o", "an unknown display_name falls back to the ID"
            assert gpt.created_at.isoformat() == "2024-05-10T18:50:49+00:00", "OpenAI created maps to created_at"
            assert gpt.capabilities is None, "the Anthropic schema requires capabilities, null when unknown"
            assert (gpt.max_input_tokens, gpt.max_tokens) == (None, None)

    def test_hidden_model_looks_unknown(self, anthropic_client):
        with anthropic_client("viewer") as client:
            with pytest.raises(anthropic.NotFoundError) as hidden:
                client.models.retrieve("llama-70b")
            with pytest.raises(anthropic.NotFoundError) as unknown:
                client.models.retrieve("no-such-model")
        assert hidden.value.body["error"]["type"] == unknown.value.body["error"]["type"] == "not_found_error"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
