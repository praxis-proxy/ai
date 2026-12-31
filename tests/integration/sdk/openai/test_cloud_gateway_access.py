# /// script
# requires-python = ">=3.11"
# dependencies = ["openai==3.49.0", "pytest==8.4.2", "httpx>=0.27,<1", "pyyaml>=6", "botocore==1.44.20"]
# ///
"""Exercise the cloud routes against controlled tenant-specific upstreams."""

from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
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
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials

from test_cloud_chat_completions_live import gateway_config, wait_for_gateway


@contextmanager
def capture_upstream(responses=None):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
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


def tenant_config(provider, tenant, port, backend_port, tmp_path):
    standard_embeddings = provider == "standard-embeddings"
    fixture_names = {
        "responses-to-chat": "openai/responses-to-chat-live.yaml",
        "native-responses": "openai/chat-completions-live.yaml",
        "messages-to-openai": "anthropic/messages-to-openai-live.yaml",
        "bedrock": "bedrock/runtime-chat-live.yaml",
        "chat-to-anthropic": "anthropic/chat-to-anthropic-live.yaml",
    }
    if provider in fixture_names:
        fixture = Path(__file__).resolve().parents[2] / "fixtures" / fixture_names[provider]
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
    if provider == "responses-to-chat":
        router = next(item for item in filters if item["filter"] == "iterative_request_router")
        step, = router["steps"]
        filters = step["filters"]
    by_name = {item["filter"]: item for item in filters}
    balancer = by_name["load_balancer"]
    cluster, = balancer["clusters"]
    balancer["clusters"] = [{"name": cluster["name"], "endpoints": [f"127.0.0.1:{backend_port}"]}]
    if provider == "native-responses":
        filters.insert(filters.index(balancer), {
            "filter": "credential_injection",
            "clusters": [{
                "name": cluster["name"],
                "header": "Authorization",
                "header_prefix": "Bearer ",
                "value": f"upstream-{tenant}",
            }],
        })
        return config

    if provider == "chat-to-anthropic":
        mount = tmp_path / tenant
        key = mount / "grid-fixture/anthropic-fixture-secret/api-key"
        key.parent.mkdir(parents=True)
        key.write_text(f"upstream-{tenant}")
        fixtures = Path(__file__).resolve().parents[2] / "fixtures"
        policy = yaml.safe_load((fixtures / "anthropic/chat-to-anthropic-live.ppe.yaml").read_text())
        policy["secrets"]["providers"]["mounts"]["base_dir"] = str(mount)
        policy_file = mount / "policy.yaml"
        policy_file.write_text(json.dumps(policy))
        by_name["policy"]["config_path"] = str(policy_file)
        return config

    if provider == "bedrock":
        signer = by_name["aws_sigv4_sign"]
        for field in ("access_key_env_var", "secret_key_env_var", "session_token_env_var"):
            signer[field] = f"TEST_{tenant.upper()}_{signer[field]}"
        return config

    credential, = by_name["credential_injection"]["clusters"]
    credential.pop("env_var")
    credential["value"] = f"upstream-{tenant}"
    return config


def assert_bedrock_signature(tenant, path, headers, body):
    host = "bedrock-runtime.us-east-1.amazonaws.com"
    timestamp = headers["x-amz-date"]
    credentials = Credentials(f"access-{tenant}", f"secret-{tenant}", f"token-{tenant}")
    assert headers.get_all("host") == [host]
    assert headers.get_all("x-amz-security-token") == [credentials.token]
    assert headers.get_all("x-amz-content-sha256") == [hashlib.sha256(body).hexdigest()]
    authorization, = headers.get_all("Authorization")
    scheme, fields = authorization.split(" ", 1)
    assert scheme == "AWS4-HMAC-SHA256"
    fields = dict(part.strip().split("=", 1) for part in fields.split(","))
    assert fields["Credential"] == f"{credentials.access_key}/{timestamp[:8]}/us-east-1/bedrock/aws4_request"
    signed = fields["SignedHeaders"].split(";")
    assert {"host", "x-amz-date", "x-amz-security-token", "x-amz-content-sha256"} <= set(signed)
    request = AWSRequest(method="POST", url=f"https://{host}{path}", data=body,
                         headers={name: headers[name] for name in signed})
    request.context["timestamp"] = timestamp
    signer = SigV4Auth(credentials, "bedrock", "us-east-1")
    string_to_sign = signer.string_to_sign(request, signer.canonical_request(request))
    assert fields["Signature"] == signer.signature(string_to_sign, request)


@pytest.mark.parametrize(("provider", "path", "upstream_path"), [
    pytest.param(
        "responses-to-chat", "/v1/responses", "/v1/chat/completions", id="responses-to-chat",
        marks=pytest.mark.skipif(os.getenv("PRAXIS_TEST_RESPONSES_ONLY") != "1",
                                 reason="requires a Responses-enabled binary"),
    ),
    ("native-responses", "/v1/responses", "/v1/responses"),
    ("azure", "/v1/chat/completions", "/openai/deployments/fixture-model/chat/completions"),
    ("vertex", "/v1/chat/completions",
     "/v1/projects/fixture-project/locations/global/publishers/google/models/fixture-model:generateContent"),
    ("azure-embeddings", "/v1/embeddings", "/openai/v1/embeddings"),
    ("standard-embeddings", "/v1/embeddings", "/v1/embeddings"),
    ("messages-to-openai", "/v1/messages", "/v1/chat/completions"),
    ("bedrock", "/v1/chat/completions", "/openai/v1/chat/completions"),
    ("chat-to-anthropic", "/v1/chat/completions", "/v1/messages"),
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
            if provider == "bedrock":
                monkeypatch.setenv(f"TEST_{tenant.upper()}_AWS_ACCESS_KEY_ID", f"access-{tenant}")
                monkeypatch.setenv(f"TEST_{tenant.upper()}_AWS_SECRET_ACCESS_KEY", f"secret-{tenant}")
                monkeypatch.setenv(f"TEST_{tenant.upper()}_AWS_SESSION_TOKEN", f"token-{tenant}")
            tenant_route = tenant_config(provider, tenant, port, upstream_port, tmp_path)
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
        if provider in {"native-responses", "responses-to-chat"}:
            body.update(input="hello", store=False)
        elif provider.endswith("embeddings"):
            body["input"] = ["hello"]
        else:
            body["messages"] = [{"role": "user", "content": "hello"}]

        headers = {"api-key": "caller-key"}
        if provider in {"bedrock", "native-responses", "responses-to-chat"}:
            headers = {}
        elif provider == "chat-to-anthropic":
            headers = {"x-api-key": "caller-key"}
            body.update(model="claude-haiku-4-5-20251001", max_completion_tokens=16)
        elif provider == "messages-to-openai":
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
            if provider == "responses-to-chat":
                assert upstream_headers.get_all("Authorization") == [f"Bearer upstream-{tenant}"]
                translated = json.loads(upstream_body)
                assert translated["model"] == body["model"]
                assert translated["messages"] == [{"role": "user", "content": body["input"]}]
                assert "input" not in translated
            elif provider == "native-responses":
                assert upstream_headers.get_all("Authorization") == [f"Bearer upstream-{tenant}"]
                assert json.loads(upstream_body) == body
            elif provider == "bedrock":
                assert json.loads(upstream_body) == body
                assert_bedrock_signature(tenant, target, upstream_headers, upstream_body)
            elif provider == "chat-to-anthropic":
                assert upstream_headers.get_all("x-api-key") == [f"upstream-{tenant}"]
                assert upstream_headers.get("Authorization") is None
                assert upstream_headers["anthropic-version"] == "2023-06-01"
                translated = json.loads(upstream_body)
                assert translated["model"] == body["model"]
                assert translated["max_tokens"] == body["max_completion_tokens"]
                assert "max_completion_tokens" not in translated
            elif provider in {"vertex", "standard-embeddings", "messages-to-openai"}:
                assert upstream_headers.get_all("Authorization") == [f"Bearer upstream-{tenant}"]
            else:
                assert upstream_headers.get_all("api-key") == [f"upstream-{tenant}"]
                assert upstream_headers.get("Authorization") is None
            if provider == "messages-to-openai":
                assert upstream_headers.get("x-api-key") is None
                assert json.loads(upstream_body)["messages"] == [
                    {"role": "system", "content": body["system"]}, *body["messages"]
                ]
            if provider == "azure":
                assert parse_qs(urlsplit(target).query) == {"api-version": ["2024-10-21"]}
            if provider.endswith("embeddings"):
                assert json.loads(upstream_body) == body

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
        config = tenant_config(provider, "alpha", port, upstream_port, tmp_path)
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
        assert [(path, json.loads(body)) for path, _, body in captured] == [
            (expected_path, body) for body, _, _ in cases
        ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
