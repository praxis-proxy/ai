# /// script
# requires-python = ">=3.11"
# dependencies = ["openai==3.49.0", "pytest==8.4.2", "httpx>=0.27,<1", "pyyaml>=6"]
# ///
"""Exercise the cloud routes against controlled tenant-specific upstreams."""

from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
import yaml

from test_cloud_chat_completions_live import gateway_config, wait_for_gateway


@contextmanager
def capture_upstream(responses=None):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers, body))
            if responses is None:
                status, code = 429, "RESOURCE_EXHAUSTED"
            else:
                status, code = responses[len(requests) - 1]
            response = json.dumps({"error": {"code": code, "message": "fixture"}}).encode()
            self.send_response(status)
            if status == 429:
                self.send_header("Retry-After", "7")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server.server_port, requests
        finally:
            server.shutdown()
            thread.join()


def tenant_config(provider, tenant, port, backend_port):
    standard_embeddings = provider == "standard-embeddings"
    if provider == "messages-to-openai":
        fixture = Path(__file__).resolve().parents[2] / "fixtures/anthropic/messages-to-openai-live.yaml"
        config = yaml.safe_load(fixture.read_text())
    else:
        config = gateway_config("azure-embeddings" if standard_embeddings else provider, "fixture-model", port)
    listener, = config["listeners"]
    listener["address"] = f"127.0.0.1:{port}"
    listener["name"] = tenant
    listener["filter_chains"] = [tenant]
    chain, = config["filter_chains"]
    chain["name"] = tenant
    filters = chain["filters"]
    if standard_embeddings:
        # Official OpenAI and vLLM use the same path and Bearer credential.
        filters.pop(0)
        filters[-2]["clusters"][0].update(header="Authorization", header_prefix="Bearer ")
    filters.insert(0, {
        "filter": "basic_auth",
        "strip_authorization": True,
        "credentials": [{"username": tenant, "password": "fixture"}],
    })
    cluster, = filters[-1]["clusters"]
    filters[-1]["clusters"] = [{"name": cluster["name"],
                                "endpoints": [f"127.0.0.1:{backend_port}"]}]
    credential, = filters[-2]["clusters"]
    credential.pop("env_var")
    credential["value"] = f"upstream-{tenant}"
    return config


@pytest.mark.parametrize(("provider", "path", "upstream_path"), [
    ("azure", "/v1/chat/completions", "/openai/deployments/fixture-model/chat/completions"),
    ("vertex", "/v1/chat/completions",
     "/v1/projects/fixture-project/locations/global/publishers/google/models/fixture-model:generateContent"),
    ("azure-embeddings", "/v1/embeddings", "/openai/v1/embeddings"),
    ("standard-embeddings", "/v1/embeddings", "/v1/embeddings"),
    ("messages-to-openai", "/v1/messages", "/v1/chat/completions"),
])
def test_cloud_route_tenant_admission(tmp_path, monkeypatch, provider, path, upstream_path):
    monkeypatch.setenv("AZURE_OPENAI_RESOURCE", "fixture-resource")
    monkeypatch.setenv("VERTEX_AI_PROJECT", "fixture-project")
    binary = Path(os.getenv("PRAXIS_TEST_BINARY", "target/debug/praxis-ai")).resolve()
    tenants = ("alpha", "beta")

    with ExitStack() as stack:
        upstreams = [stack.enter_context(capture_upstream()) for _ in tenants]
        sockets = [stack.enter_context(socket.socket()) for _ in tenants]
        for listener in sockets:
            listener.bind(("127.0.0.1", 0))
        ports = [listener.getsockname()[1] for listener in sockets]
        config = {"listeners": [], "filter_chains": [], "shutdown_timeout_secs": 1,
                  "insecure_options": {"allow_private_endpoints": True}}
        for tenant, port, (upstream_port, _) in zip(tenants, ports, upstreams, strict=True):
            tenant_route = tenant_config(provider, tenant, port, upstream_port)
            for field in ("listeners", "filter_chains"):
                config[field].extend(tenant_route[field])

        config_file = tmp_path / "gateway.json"
        config_file.write_text(json.dumps(config))
        for listener in sockets:
            listener.close()
        gateway = stack.enter_context(subprocess.Popen([str(binary), "-c", str(config_file)]))
        stack.callback(gateway.terminate)
        client = stack.enter_context(httpx.Client(timeout=10, trust_env=False))
        body = {"model": "fixture-model"}
        if provider.endswith("embeddings"):
            body["input"] = ["hello"]
        else:
            body["messages"] = [{"role": "user", "content": "hello"}]

        headers = {"api-key": "caller-key"}
        if provider == "messages-to-openai":
            headers = {"anthropic-version": "2023-06-01", "x-api-key": "caller-key"}
            body.update(system="Use a short answer.", max_tokens=16)

        for i, (tenant, port, (_, captured)) in enumerate(zip(tenants, ports, upstreams, strict=True)):
            wait_for_gateway(gateway, port)
            url = f"http://127.0.0.1:{port}{path}"
            for auth in (None, (tenant, "wrong"), (tenants[1 - i], "fixture")):
                assert client.post(url, json=body, headers=headers, auth=auth).status_code == 401
            assert not captured

            response = client.post(url, json=body, headers=headers, auth=(tenant, "fixture"))
            assert response.status_code == 429
            (target, upstream_headers, upstream_body), = captured
            assert urlsplit(target).path == upstream_path
            if provider in {"vertex", "standard-embeddings", "messages-to-openai"}:
                assert upstream_headers.get_all("Authorization") == [f"Bearer upstream-{tenant}"]
            else:
                assert upstream_headers.get_all("api-key") == [f"upstream-{tenant}"]
                assert upstream_headers.get("Authorization") is None
            if provider == "messages-to-openai":
                assert upstream_headers.get("x-api-key") is None
                assert upstream_body["messages"] == [
                    {"role": "system", "content": body["system"]}, *body["messages"]
                ]
            if provider == "azure":
                assert parse_qs(urlsplit(target).query) == {"api-version": ["2024-10-21"]}
            if provider.endswith("embeddings"):
                assert upstream_body == body

        assert [len(captured) for _, captured in upstreams] == [1, 1]


@pytest.mark.parametrize("azure", [False, True], ids=["standard", "azure"])
def test_embeddings_preserves_provider_errors(tmp_path, monkeypatch, azure):
    monkeypatch.setenv("AZURE_OPENAI_RESOURCE", "fixture-resource")
    binary = Path(os.getenv("PRAXIS_TEST_BINARY", "target/debug/praxis-ai")).resolve()
    cases = [
        ({"model": "fixture-model", "input": []}, 400, "invalid_input"),
        ({"model": "fixture-model", "input": ["a", "b", "c"]}, 400, "batch_limit"),
        ({"model": "fixture-model", "input": ["a"], "dimensions": -1}, 400, "invalid_dimensions"),
        ({"model": "fixture-model", "input": ["a"]}, 429, "rate_limit"),
        ({"model": "fixture-model", "input": ["a"]}, 503, "upstream_unavailable"),
    ]
    with ExitStack() as stack:
        upstream_port, captured = stack.enter_context(capture_upstream([
            (status, code) for _, status, code in cases
        ]))
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        provider = "azure-embeddings" if azure else "standard-embeddings"
        config = tenant_config(provider, "alpha", port, upstream_port)
        config["insecure_options"] = {"allow_private_endpoints": True}
        config_file = tmp_path / "gateway.json"
        config_file.write_text(json.dumps(config))
        gateway = stack.enter_context(subprocess.Popen([str(binary), "-c", str(config_file)]))
        stack.callback(gateway.terminate)
        wait_for_gateway(gateway, port)
        client = stack.enter_context(httpx.Client(timeout=10, trust_env=False))
        for body, status, code in cases:
            response = client.post(f"http://127.0.0.1:{port}/v1/embeddings",
                                   json=body, auth=("alpha", "fixture"))
            assert response.status_code == status
            assert response.json() == {"error": {"code": code, "message": "fixture"}}
            if status == 429:
                assert response.headers["Retry-After"] == "7"

        expected_path = "/openai/v1/embeddings" if azure else "/v1/embeddings"
        assert [(path, body) for path, _, body in captured] == [
            (expected_path, body) for body, _, _ in cases
        ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
