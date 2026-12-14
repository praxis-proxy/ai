#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "httpx>=0.27",
#     "openai>=2.0,<4",
#     "pytest>=8.0",
# ]
# ///
"""
OpenAI SDK compatibility tests for Conversations and Files downloads.

Starts a Praxis proxy with a file-backed SQLite conversations store,
then exercises the Conversations API using the official OpenAI Python
SDK to verify wire-format compatibility. Files downloads use a proxy fixture
with a seeded file.

Usage:
    cargo build -p praxis-ai-proxy --features full,openai-all,store-sqlite
    cargo build -p praxis-test-utils --example conversations_tenant_proxy \
        --features full,openai-all,store-sqlite
    cargo build -p praxis-test-utils --example files_download_proxy \
        --features openai-files
    PRAXIS_AI_BIN=target/debug/praxis-ai \
        uv run tests/integration/sdk/openai/test_openai_conversations.py -v

The Conversations builds opt into the experimental filters and `store-sqlite`.
"""

import base64
import http.server
import json
import os
from pathlib import Path
from queue import Queue
from typing import ClassVar
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

import httpx
import openai
import pytest
from openai import (
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    OpenAI,
)

# When set to a postgres:// URL (the vllm-responses-postgres CI job), the
# conversations store runs against PostgreSQL instead of the default file-backed
# SQLite, so this suite exercises the backend compiled into that job.
DATABASE_URL = os.environ.get("DATABASE_URL", "")
OWNER_HEADER = "x-authenticated-state-owner"
PROXY_STARTUP_TIMEOUT = 30.0


def _owner_assertion(subject: str, tenant: str = "sdk-tenant") -> str:
    payload = json.dumps(
        [tenant, "urn:praxis:sdk-test", subject], separators=(",", ":")
    ).encode()
    return "v1." + base64.urlsafe_b64encode(payload).decode().rstrip("=")


def _reasoning_effort(item) -> object:
    """Read ``reasoning.effort`` across SDK lanes.

    The 2.x ``ConversationItem`` models keep the ``reasoning`` object as a
    plain dict while the 3.x lane types it. Normalize both so these tests
    assert the wire contract rather than an SDK typing detail.
    """
    reasoning = item.reasoning
    if isinstance(reasoning, dict):
        return reasoning.get("effort")
    return reasoning.effort

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class _ReservedPorts:
    """Hold distinct local TCP ports until the caller is ready to bind them.

    Sequential bind/close cycles can recycle the same port number, so a later
    readiness listener may collide with the proxy listener and surface
    ``missing_state_owner`` on ``/ready``. Keep the sockets open until
    ``release()`` immediately before ``Popen``.
    """

    def __init__(self, count: int) -> None:
        if count < 1:
            raise ValueError("count must be >= 1")
        self._sockets = [
            socket.socket(socket.AF_INET, socket.SOCK_STREAM) for _ in range(count)
        ]
        for sock in self._sockets:
            sock.bind(("127.0.0.1", 0))
        self.ports = tuple(sock.getsockname()[1] for sock in self._sockets)

    def release(self) -> None:
        while self._sockets:
            self._sockets.pop().close()


def _free_ports(count: int) -> tuple[int, ...]:
    reserved = _ReservedPorts(count)
    ports = reserved.ports
    reserved.release()
    return ports


def _free_port() -> int:
    return _free_ports(1)[0]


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
        "praxis-ai binary not found: run `cargo build -p praxis-ai-proxy --features full,openai-all,store-sqlite` first"
    )


def _find_tenant_binary() -> str:
    configured = os.environ.get("PRAXIS_TENANT_TEST_BIN")
    if configured:
        if os.path.isfile(configured):
            return configured
        raise FileNotFoundError(
            f"PRAXIS_TENANT_TEST_BIN={configured!r} not found"
        )
    candidate = "target/debug/examples/conversations_tenant_proxy"
    if os.path.isfile(candidate):
        return candidate
    pytest.skip(
        "tenant test proxy not found — run "
        "`cargo build -p praxis-test-utils --example conversations_tenant_proxy`"
    )


def _conversations_filter(table_prefix: str, db_path: str, ttl: str | None = None, sweep_interval: str | None = None) -> dict:
    """Build the conversations store for the backend configured by CI."""
    tables = {
        "conversations_table": f"{table_prefix}_conversations",
        "items_table": f"{table_prefix}_conversation_items",
    }
    if DATABASE_URL.startswith("postgres"):
        store = {
            "backend": "postgres",
            "database_url": DATABASE_URL,
            # Local CI postgres service is loopback + non-TLS.
            "allow_private_database_url": True,
            "ssl_mode": "disable",
        }
    else:
        store = {
            "backend": "sqlite",
            # File-backed, not `sqlite::memory:`. A private in-memory
            # database lives only as long as the single pooled connection
            # that created it: if that connection is ever replaced, or the
            # store is rebuilt on a runtime pipeline swap, the data vanishes
            # and a just-created conversation 404s on the very next request
            # (an intermittent, PR-independent flake in this session-scoped
            # suite). An on-disk file keeps state alive across connection and
            # store recreation.
            "database_url": f"sqlite://{db_path}?mode=rwc",
            "pool": {"max_connections": 1},
        }
    result = {
        "filter": "openai_conversations",
        **store,
        **tables,
    }
    if ttl is not None:
        result["ttl"] = ttl
    if sweep_interval is not None:
        result["sweep_interval"] = sweep_interval
    return result


def _write_config(
    port: int,
    db_path: str,
    include_operation_classifier: bool = True,
) -> str:
    filters = [
        {
            "filter": "state_owner",
            "mode": "trusted_owner",
            "header": OWNER_HEADER,
        },
    ]
    if include_operation_classifier:
        filters.append({"filter": "ai_operation"})
    conversations_filter = _conversations_filter(f"sdk_{port}", db_path)
    filters.append(conversations_filter)

    config = {
        "listeners": [
            {
                "name": "test",
                "address": f"127.0.0.1:{port}",
                "filter_chains": ["conversations-pipeline"],
            }
        ],
        "filter_chains": [
            {
                "name": "conversations-pipeline",
                "filters": filters,
            }
        ],
    }
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        json.dump(config, f)
    return path


def _write_tenant_config(port: int, db_path: str) -> str:
    # Keep the generated `{conversations}_unused_responses` identifier below
    # PostgreSQL's 45-byte validation limit while retaining per-process
    # isolation from the main SDK fixture.
    conversations_filter = _conversations_filter(f"t_{port}", db_path)
    config = {
        "listeners": [
            {
                "name": "tenant-test",
                "address": f"127.0.0.1:{port}",
                "filter_chains": ["tenant-conversations-pipeline"],
            }
        ],
        "filter_chains": [
            {
                "name": "tenant-conversations-pipeline",
                "filters": [
                    {"filter": "test_tenant_identity"},
                    {"filter": "ai_operation"},
                    conversations_filter,
                ],
            }
        ],
    }
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        json.dump(config, f)
    return path


DECIMAL_CREATED_AT_CASES = (
    (1_719_900_000, "resp_decimal_int"),
    (1_719_900_000.0, "resp_decimal_float0"),
    (1_719_900_000.5, "resp_decimal_frac"),
)


class _DecimalCreatedAtResponsesBackend(http.server.BaseHTTPRequestHandler):
    """Native Responses backend emitting a fixed decimal ``created_at`` per case."""

    protocol_version = "HTTP/1.1"
    created_at_stamp: ClassVar[float | int] = 1_719_900_000
    response_id: ClassVar[str] = "resp_decimal_int"

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        content_length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(content_length)
        body = json.dumps(
            {
                "id": type(self).response_id,
                "object": "response",
                "status": "completed",
                "created_at": type(self).created_at_stamp,
                "model": "gpt-4.1",
                "tools": [],
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "stored"}],
                    },
                ],
                "parallel_tool_calls": True,
                "metadata": {},
                "tool_choice": "auto",
                "temperature": 1.0,
                "top_p": 1.0,
            },
            separators=(",", ":"),
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def log_message(self, _format, *_args):
        return


class _ChunkedResponsesBackend(http.server.BaseHTTPRequestHandler):
    """Return a successful Responses JSON object in two HTTP chunks."""

    protocol_version = "HTTP/1.1"
    response_body = json.dumps(
        {
            "id": "resp_sdk_chunked",
            "created_at": 1000,
            "model": "gpt-4.1",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "chunked"},
                    ],
                },
            ],
        },
        separators=(",", ":"),
    ).encode()

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        content_length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(content_length) or b"{}")
        response_body = self.response_body
        if self.path == "/v1/responses/resp_sdk_chunked/cancel":
            response_body = json.dumps(
                dict(json.loads(response_body), status="cancelled", background=True)
            ).encode()
        elif request.get("background"):
            response_body = json.dumps(
                dict(json.loads(response_body), status="queued", background=True)
            ).encode()

        split_at = len(response_body) // 2
        chunks = (response_body[:split_at], response_body[split_at:])
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(f"{len(chunk):x}\r\n".encode())
            self.wfile.write(chunk)
            self.wfile.write(b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def log_message(self, _format, *_args):
        return


class _MalformedResponsesBackend(http.server.BaseHTTPRequestHandler):
    """Return a 200 application/json body that is not valid JSON."""

    protocol_version = "HTTP/1.1"
    response_body = b"not-json"

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        content_length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(content_length)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.response_body)))
        self.end_headers()
        self.wfile.write(self.response_body)
        self.wfile.flush()

    def log_message(self, _format, *_args):
        return


class _RecordingResponsesBackend(http.server.BaseHTTPRequestHandler):
    """Return a Responses object and record the request the proxy forwarded."""

    protocol_version = "HTTP/1.1"
    forwarded: list[dict] = []
    response_body = json.dumps(
        {
            "id": "resp_passthrough",
            "created_at": 1000,
            "model": "gpt-4.1",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "ok"}],
                },
            ],
        },
        separators=(",", ":"),
    ).encode()

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        content_length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(content_length)
        type(self).forwarded.append(
            {"path": self.path, "body": json.loads(raw) if raw else None}
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.response_body)))
        self.end_headers()
        self.wfile.write(self.response_body)
        self.wfile.flush()

    def log_message(self, _format, *_args):
        return


def _write_passthrough_config(port: int, backend_port: int) -> str:
    """Write a chain that classifies and routes but initializes no state."""
    config = {
        "listeners": [
            {
                "name": "passthrough",
                "address": f"127.0.0.1:{port}",
                "filter_chains": ["passthrough-pipeline"],
            }
        ],
        "filter_chains": [
            {
                "name": "passthrough-pipeline",
                "filters": [
                    {"filter": "ai_operation"},
                    {
                        "filter": "openai_responses_request",
                        "on_invalid": "continue",
                        "initialize_state": False,
                    },
                    {
                        "filter": "router",
                        "routes": [{"path_prefix": "/", "cluster": "backend"}],
                    },
                    {
                        "filter": "load_balancer",
                        "clusters": [
                            {
                                "name": "backend",
                                "endpoints": [f"127.0.0.1:{backend_port}"],
                            }
                        ],
                    },
                ],
            }
        ],
        "insecure_options": {"allow_private_endpoints": True},
    }
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        json.dump(config, f)
    return path


def _write_managed_state_config(port: int, backend_port: int) -> str:
    """Write a chain that initializes Responses state before routing.

    With state initialized, `input` is moved out of `request_body` (#1618) and the
    outbound request is rebuilt from the shared history, so this exercises that the
    backend still receives the client's input through the real SDK.
    """
    config = {
        "listeners": [
            {
                "name": "managed",
                "address": f"127.0.0.1:{port}",
                "filter_chains": ["managed-pipeline"],
            }
        ],
        "filter_chains": [
            {
                "name": "managed-pipeline",
                "filters": [
                    {"filter": "ai_operation"},
                    {"filter": "openai_responses_request", "on_invalid": "reject"},
                    {
                        "filter": "router",
                        "routes": [{"path_prefix": "/", "cluster": "backend"}],
                    },
                    {
                        "filter": "load_balancer",
                        "clusters": [
                            {
                                "name": "backend",
                                "endpoints": [f"127.0.0.1:{backend_port}"],
                            }
                        ],
                    },
                ],
            }
        ],
        "insecure_options": {"allow_private_endpoints": True},
    }
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        json.dump(config, f)
    return path


def _chunked_response_store_filters(db_path: str, port: int) -> tuple[dict, dict]:
    """Build matching filters for the listener-level regression test."""
    tables = {
        "conversations_table": f"chunked_{port}_conversations",
        "items_table": f"chunked_{port}_conversation_items",
    }
    if DATABASE_URL.startswith("postgres"):
        store = {
            "backend": "postgres",
            "database_url": DATABASE_URL,
            "allow_private_database_url": True,
            "ssl_mode": "disable",
        }
    else:
        store = {
            "backend": "sqlite",
            "database_url": f"sqlite://{db_path}?mode=rwc",
            "pool": {"max_connections": 1},
        }

    conversations = {"filter": "openai_conversations", **store, **tables}
    response_store = {
        "filter": "openai_responses_store",
        **store,
        "responses_table": f"chunked_{port}_responses",
        "conversations_table": tables["conversations_table"],
    }
    return conversations, response_store


def _write_chunked_response_config(
    port: int, backend_port: int, db_path: str, *, work_stealing: bool = True
) -> str:
    conversations_filter, response_store_filter = _chunked_response_store_filters(db_path, port)
    config = {
        "runtime": {"work_stealing": work_stealing},
        "listeners": [
            {
                "name": "responses-test",
                "address": f"127.0.0.1:{port}",
                "filter_chains": ["responses-test-pipeline"],
            }
        ],
        "filter_chains": [
            {
                "name": "responses-test-pipeline",
                "filters": [
                    {"filter": "ai_operation"},
                    {
                        "filter": "state_owner",
                        "mode": "trusted_owner",
                        "header": OWNER_HEADER,
                    },
                    conversations_filter,
                    {"filter": "openai_responses_request", "initialize_state": False},
                    response_store_filter,
                    {
                        "filter": "router",
                        "routes": [
                            {
                                "path_prefix": "/v1/responses",
                                "cluster": "responses-backend",
                            }
                        ],
                    },
                    {
                        "filter": "load_balancer",
                        "clusters": [
                            {
                                "name": "responses-backend",
                                "endpoints": [f"127.0.0.1:{backend_port}"],
                            }
                        ],
                    },
                ],
            }
        ],
        "insecure_options": {"allow_private_endpoints": True},
    }
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        json.dump(config, f)
    return path


def _write_append_back_config(port: int, backend_port: int, db_path: str) -> str:
    """Write a chain that arms conversation append-back against a backend.

    Unlike the chunked-response chain, `openai_responses_request` keeps its
    default `initialize_state`, so it publishes `responses.conversation_id` and
    captures the append owner — the two facts `should_append_back` requires.
    """
    conversations_filter, _ = _chunked_response_store_filters(db_path, port)
    config = {
        "listeners": [
            {
                "name": "append-back-test",
                "address": f"127.0.0.1:{port}",
                "filter_chains": ["append-back-pipeline"],
            }
        ],
        "filter_chains": [
            {
                "name": "append-back-pipeline",
                "filters": [
                    {"filter": "ai_operation"},
                    {
                        "filter": "state_owner",
                        "mode": "trusted_owner",
                        "header": OWNER_HEADER,
                    },
                    conversations_filter,
                    {"filter": "openai_responses_request"},
                    {
                        "filter": "router",
                        "routes": [
                            {"path": "/v1/responses", "cluster": "responses-backend"}
                        ],
                    },
                    {
                        "filter": "load_balancer",
                        "clusters": [
                            {
                                "name": "responses-backend",
                                "endpoints": [f"127.0.0.1:{backend_port}"],
                            }
                        ],
                    },
                ],
            }
        ],
        "insecure_options": {"allow_private_endpoints": True},
    }
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        json.dump(config, f)
    return path


def _wait_for_proxy(
    port: int,
    process: subprocess.Popen | None = None,
    timeout: float = PROXY_STARTUP_TIMEOUT,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            stderr = process.stderr.read().strip() if process.stderr is not None else ""
            raise RuntimeError(
                f"proxy exited with status {process.returncode} before binding: {stderr}"
            )
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(
        f"proxy did not start within {timeout}s"
        + (f" (process status: {process.poll()})" if process is not None else "")
    )


@pytest.fixture
def files_download_client(tmp_path):
    """Start the Files example proxy with response policies and a controllable read failure."""
    binary = os.environ.get(
        "PRAXIS_FILES_TEST_BIN", "target/debug/examples/files_download_proxy"
    )
    if not os.path.isfile(binary):
        if "PRAXIS_FILES_TEST_BIN" in os.environ:
            pytest.fail(f"PRAXIS_FILES_TEST_BIN={binary!r} not found")
        pytest.skip("build the files_download_proxy example with --features openai-files")

    port = _free_port()
    example = Path("examples/configs/openai/files/download.yaml").read_text()
    access_log = tmp_path / "files-access.jsonl"
    policies = f"""\
      - filter: access_log
        fields: [method, path, status, response_body_bytes]
        sink:
          type: file
          path: {json.dumps(str(access_log))}
      - filter: headers
        response_conditions:
          - when:
              headers_present: [content-disposition]
        response_set:
          - name: x-test-download-policy
            value: applied
      - filter: test_download_body_policy
        conditions:
          - when:
              headers:
                x-test-mask-download: "true"
"""
    config_path = tmp_path / "download.yaml"
    config_path.write_text(
        example.replace("127.0.0.1:8080", f"127.0.0.1:{port}").replace(
            "      - filter: openai_files\n", policies + "      - filter: openai_files\n"
        )
    )
    fail_read_signal = tmp_path / "fail-read"
    with subprocess.Popen(
        [binary, str(config_path), str(fail_read_signal)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            _wait_for_proxy(port, proc)
            with OpenAI(
                api_key="not-needed",
                base_url=f"http://127.0.0.1:{port}/v1",
                default_headers={OWNER_HEADER: _owner_assertion("alice")},
                max_retries=0,
                timeout=10.0,
            ) as client:
                yield client, fail_read_signal, access_log
        finally:
            proc.kill()


def test_files_download_streams_binary_for_the_authorized_tenant(files_download_client):
    """Exercise the example's Files filter through the OpenAI streaming client."""
    client, _, _ = files_download_client
    headers = {"Authorization": openai.Omit()}
    metadata = client.files.retrieve("file-download", extra_headers=headers)
    assert metadata.id == "file-download"
    assert metadata.bytes == 4
    assert metadata.filename == "COM¹.report?.bin"
    with client.files.with_streaming_response.content(
        "file-download", extra_headers=headers
    ) as response:
        assert response.headers["content-type"] == "application/octet-stream"
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["content-disposition"] == (
            "attachment; filename=\"_OM_.report_.bin\"; filename*=UTF-8''_OM%C2%B9.report_.bin"
        )
        assert b"".join(response.iter_bytes()) == b"a\x00\xffz"
    with pytest.raises(NotFoundError) as foreign:
        client.files.content(
            "file-download",
            extra_headers={
                **headers,
                OWNER_HEADER: _owner_assertion("alice", "other-tenant"),
            },
        )
    with pytest.raises(NotFoundError) as missing:
        client.files.content("file-missing", extra_headers=headers)
    assert foreign.value.body["type"] == missing.value.body["type"] == "invalid_request_error"
    assert "authorization" not in foreign.value.response.request.headers
    assert foreign.value.response.headers.get("cache-control") == "no-store"
    assert missing.value.response.headers.get("cache-control") == "no-store"
    assert "content-disposition" not in missing.value.response.headers
    assert "x-content-type-options" not in missing.value.response.headers


def test_files_download_applies_response_policies_and_logs_access(files_download_client):
    client, _, access_log = files_download_client
    with client.files.with_streaming_response.content(
        "file-download",
        extra_headers={"Authorization": openai.Omit(), "x-test-mask-download": "true"},
    ) as response:
        assert response.headers["x-test-download-policy"] == "applied"
        assert b"".join(response.iter_bytes()) == b"a\x00*z"

    # The access log sink writes asynchronously after the streamed reply.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        record, newline, _ = access_log.read_text().partition("\n")
        if newline:
            break
        time.sleep(0.01)
    else:
        pytest.fail("no access log record for the streamed download")
    entry = json.loads(record)
    assert entry["method"] == "GET"
    assert entry["path"] == "/v1/files/file-download/content"
    assert entry["status"] == "200"
    assert entry["response_body_bytes"] == "4"


def test_files_download_delivers_first_chunk_before_read_failure(files_download_client):
    client, fail_read_signal, _ = files_download_client
    with client.files.with_streaming_response.content(
        "file-download-fails", extra_headers={"Authorization": openai.Omit()}
    ) as response:
        # The SDK exposes the protocol error from its HTTP transport.
        if isinstance(response.http_response, httpx.Response):
            from httpx import RemoteProtocolError
        else:
            from httpx2 import RemoteProtocolError

        first_chunk = b"a\x00"
        chunks = response.iter_bytes(chunk_size=len(first_chunk))
        # The source stays paused until the SDK receives the first chunk.
        assert next(chunks) == first_chunk
        fail_read_signal.touch()
        with pytest.raises(RemoteProtocolError):
            next(chunks)


def _proxy_env(readiness_port: int) -> dict[str, str]:
    """Enable the store-readiness listener on a fixture-private port."""
    env = os.environ.copy()
    env["PRAXIS_STORE_READINESS_ADDR"] = f"127.0.0.1:{readiness_port}"
    return env


def _is_store_readiness_payload(body: str) -> bool:
    """True when the body matches the dedicated store readiness listener."""
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return False
    return isinstance(payload, dict) and "store" in payload and "clusters_ready" in payload


def _wait_for_store_ready(
    readiness_port: int,
    process: subprocess.Popen,
    timeout: float = PROXY_STARTUP_TIMEOUT,
) -> None:
    """Wait until asynchronous store provisioning has completed."""
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{readiness_port}/ready"
    last_unexpected: str | None = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            stderr = process.stderr.read().strip() if process.stderr is not None else ""
            raise RuntimeError(
                f"proxy exited with status {process.returncode} before becoming ready: {stderr}"
            )
        try:
            # trust_env=False so CI HTTP(S)_PROXY cannot divert loopback /ready
            # probes onto an authenticated gateway (missing_state_owner 401).
            response = httpx.get(url, timeout=0.5, trust_env=False)
        except httpx.HTTPError:
            time.sleep(0.1)
            continue
        if not _is_store_readiness_payload(response.text):
            last_unexpected = f"{response.status_code}: {response.text}"
            time.sleep(0.1)
            continue
        if response.status_code == 200:
            return
        if response.status_code != 503:
            raise RuntimeError(
                f"unexpected readiness response {response.status_code}: {response.text}"
            )
        time.sleep(0.1)
    detail = f" (last response {last_unexpected})" if last_unexpected else ""
    raise TimeoutError(
        f"store did not become ready within {timeout}s "
        f"(process status: {process.poll()}){detail}"
    )



def test_free_ports_reserves_distinct_local_ports():
    ports = _free_ports(3)
    assert len(ports) == 3
    assert len(set(ports)) == 3


def test_reserved_ports_stay_held_until_release():
    reserved = _ReservedPorts(2)
    try:
        assert len(set(reserved.ports)) == 2
        other = _ReservedPorts(1)
        try:
            assert other.ports[0] not in reserved.ports
        finally:
            other.release()
    finally:
        reserved.release()


def test_store_readiness_payload_rejects_filter_chain_errors():
    assert _is_store_readiness_payload(
        '{"status":"ready","store":"ready","clusters_ready":true}'
    )
    assert not _is_store_readiness_payload(
        '{"type":"error","error":{"type":"authentication_error",'
        '"code":"missing_state_owner",'
        '"message":"trusted state owner assertion is required"}}'
    )


@pytest.fixture(scope="session")
def praxis_proxy():
    """Start a Praxis proxy for the test session and tear it down after."""
    with tempfile.TemporaryDirectory() as db_dir:
        reserved_ports = _ReservedPorts(2)
        port, readiness_port = reserved_ports.ports
        db_path = os.path.join(db_dir, "conversations.db")
        config_path = _write_config(port, db_path)
        binary = _find_binary()

        reserved_ports.release()
        proc = subprocess.Popen(
            [binary, "-c", config_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=_proxy_env(readiness_port),
        )
        try:
            _wait_for_proxy(port, proc)
            _wait_for_store_ready(readiness_port, proc)
            yield port
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            os.unlink(config_path)


@pytest.fixture
def legacy_sqlite_record_clients():
    """Isolated SQLite store for tests that inject legacy database records."""
    with tempfile.TemporaryDirectory() as db_dir:
        reserved_ports = _ReservedPorts(2)
        port, readiness_port = reserved_ports.ports
        db_path = os.path.join(db_dir, "legacy.db")
        config_path = _write_config(port, db_path)
        reserved_ports.release()
        proc = subprocess.Popen(
            [_find_binary(), "-c", config_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=_proxy_env(readiness_port),
        )
        try:
            _wait_for_proxy(port, proc)
            _wait_for_store_ready(readiness_port, proc)
            with OpenAI(
                api_key="not-needed",
                base_url=f"http://127.0.0.1:{port}/v1",
                default_headers={OWNER_HEADER: _owner_assertion("alice")},
                max_retries=0,
                timeout=10.0,
            ) as alice:
                yield alice, db_path, f"sdk_{port}_conversation_items"
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if proc.stderr:
                proc.stderr.close()
            os.unlink(config_path)


@pytest.mark.skipif(bool(DATABASE_URL), reason="requires a legacy SQLite record")
def test_legacy_mcp_error_is_normalized_on_list_and_retrieve(legacy_sqlite_record_clients):
    """Legacy string MCP errors are repaired to objects at the read boundary."""
    alice, db_path, items_table = legacy_sqlite_record_clients
    conversation = alice.conversations.create(
        items=[
            {
                "type": "mcp_call",
                "id": "mcp_legacy",
                "status": "failed",
                "server_label": "weather",
                "name": "lookup",
                "arguments": "{}",
                "output": None,
                "error": {
                    "type": "mcp_tool_execution_error",
                    "content": "legacy failure",
                },
            }
        ]
    )
    with sqlite3.connect(db_path) as db:
        raw = db.execute(
            f'SELECT item_data FROM "{items_table}" WHERE item_id = ?',
            ("mcp_legacy",),
        ).fetchone()[0]
        item = json.loads(raw)
        item["error"] = "legacy failure"
        db.execute(
            f'UPDATE "{items_table}" SET item_data = ? WHERE item_id = ?',
            (json.dumps(item), "mcp_legacy"),
        )
    listed = alice.conversations.items.list(conversation.id).data[0]
    retrieved = alice.conversations.items.retrieve(
        "mcp_legacy", conversation_id=conversation.id
    )
    expected = {"type": "mcp_tool_execution_error", "content": "legacy failure"}
    assert listed.model_dump()["error"] == expected, "list must repair legacy string errors to objects"
    assert retrieved.model_dump()["error"] == expected, "retrieve must repair legacy string errors to objects"
    # Read-boundary repair must not mutate the historical database record.
    with sqlite3.connect(db_path) as db:
        raw = db.execute(
            f'SELECT item_data FROM "{items_table}" WHERE item_id = ?',
            ("mcp_legacy",),
        ).fetchone()[0]
    assert json.loads(raw)["error"] == "legacy failure", "repair must stay read-only over stored history"


@pytest.fixture(scope="session")
def classifier_missing_proxy():
    """Start Praxis with the Conversations dependency deliberately omitted."""
    with tempfile.TemporaryDirectory() as db_dir:
        reserved_ports = _ReservedPorts(2)
        port, readiness_port = reserved_ports.ports
        db_path = os.path.join(db_dir, "conversations.db")
        config_path = _write_config(port, db_path, include_operation_classifier=False)
        binary = _find_binary()

        reserved_ports.release()
        proc = subprocess.Popen(
            [binary, "-c", config_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=_proxy_env(readiness_port),
        )
        try:
            _wait_for_proxy(port, proc)
            _wait_for_store_ready(readiness_port, proc)
            yield port
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            os.unlink(config_path)


@pytest.fixture(scope="session")
def openai_client(praxis_proxy):
    """Return an OpenAI client pointed at the local Praxis proxy."""
    return OpenAI(
        api_key="not-needed",
        base_url=f"http://127.0.0.1:{praxis_proxy}/v1",
        default_headers={OWNER_HEADER: _owner_assertion("alice")},
        max_retries=0,
        timeout=10.0,
    )


@pytest.fixture
def passthrough_client():
    """Start a stateless passthrough proxy and a recording backend."""
    _RecordingResponsesBackend.forwarded = []
    backend = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), _RecordingResponsesBackend
    )
    threading.Thread(target=backend.serve_forever, daemon=True).start()

    port = _free_port()
    config_path = _write_passthrough_config(port, backend.server_address[1])
    proc = subprocess.Popen(
        [_find_binary(), "-c", config_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_proxy(port, proc)
        yield OpenAI(
            api_key="not-needed",
            base_url=f"http://127.0.0.1:{port}/v1",
            max_retries=0,
            timeout=10.0,
        )
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        backend.shutdown()
        os.unlink(config_path)


@pytest.fixture
def managed_state_client():
    """Start a state-initializing proxy and a recording backend."""
    _RecordingResponsesBackend.forwarded = []
    backend = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), _RecordingResponsesBackend
    )
    threading.Thread(target=backend.serve_forever, daemon=True).start()

    port = _free_port()
    config_path = _write_managed_state_config(port, backend.server_address[1])
    proc = subprocess.Popen(
        [_find_binary(), "-c", config_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_proxy(port, proc)
        yield OpenAI(
            api_key="not-needed",
            base_url=f"http://127.0.0.1:{port}/v1",
            max_retries=0,
            timeout=10.0,
        )
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        backend.shutdown()
        os.unlink(config_path)


@pytest.fixture(
    params=DECIMAL_CREATED_AT_CASES,
    ids=["integer", "integral_float", "fractional"],
)
def decimal_created_at_store(request):
    """Start a scripted native backend and response-store proxy for one stamp."""
    stamp, resp_id = request.param

    class Backend(_DecimalCreatedAtResponsesBackend):
        created_at_stamp = stamp
        response_id = resp_id

    backend = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Backend)
    backend_thread = threading.Thread(target=backend.serve_forever, daemon=True)
    backend_thread.start()

    with tempfile.TemporaryDirectory() as db_dir:
        reserved_ports = _ReservedPorts(2)
        proxy_port, readiness_port = reserved_ports.ports
        db_path = os.path.join(db_dir, "responses.db")
        config_path = _write_chunked_response_config(
            proxy_port, backend.server_port, db_path
        )
        binary = _find_binary()
        reserved_ports.release()
        proc = subprocess.Popen(
            [binary, "-c", config_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=_proxy_env(readiness_port),
        )
        try:
            _wait_for_proxy(proxy_port, proc)
            _wait_for_store_ready(readiness_port, proc)
            client = OpenAI(
                api_key="not-needed",
                base_url=f"http://127.0.0.1:{proxy_port}/v1",
                default_headers={OWNER_HEADER: _owner_assertion("alice")},
                max_retries=0,
                timeout=10.0,
            )
            yield client, stamp, resp_id
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            os.unlink(config_path)
            backend.shutdown()
            backend.server_close()
            backend_thread.join(timeout=5)


@pytest.fixture
def chunked_response_store(request):
    """Start a composed response-store/Conversations proxy and chunked backend."""
    backend = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), _ChunkedResponsesBackend
    )
    backend_thread = threading.Thread(target=backend.serve_forever, daemon=True)
    backend_thread.start()

    with tempfile.TemporaryDirectory() as db_dir:
        reserved_ports = _ReservedPorts(2)
        proxy_port, readiness_port = reserved_ports.ports
        db_path = os.path.join(db_dir, "responses.db")
        config_path = _write_chunked_response_config(
            proxy_port, backend.server_port, db_path,
            work_stealing=getattr(request, "param", True),
        )
        binary = _find_binary()
        reserved_ports.release()
        proc = subprocess.Popen(
            [binary, "-c", config_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=_proxy_env(readiness_port),
        )
        try:
            _wait_for_proxy(proxy_port, proc)
            _wait_for_store_ready(readiness_port, proc)
            client = OpenAI(
                api_key="not-needed",
                base_url=f"http://127.0.0.1:{proxy_port}/v1",
                default_headers={OWNER_HEADER: _owner_assertion("alice")},
                max_retries=0,
                timeout=10.0,
            )
            yield client, db_path, f"chunked_{proxy_port}_responses"
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            os.unlink(config_path)
            backend.shutdown()
            backend.server_close()
            backend_thread.join(timeout=5)


def test_provider_owned_cancel_reaches_backend(chunked_response_store):
    client, _, _ = chunked_response_store
    response = client.responses.create(
        model="gpt-4.1", input="hello", background=True, store=True
    )
    assert response.status == "queued"

    cancelled = client.responses.cancel(response.id)
    assert cancelled.id == response.id
    assert cancelled.status == "cancelled"


@pytest.fixture
def chunked_response_client(chunked_response_store):
    """Return the SDK client from the composed response-store fixture."""
    client, _, _ = chunked_response_store
    return client


@pytest.fixture
def malformed_response_client():
    """Start an append-back proxy whose backend returns a malformed 200 body."""
    backend = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), _MalformedResponsesBackend
    )
    backend_thread = threading.Thread(target=backend.serve_forever, daemon=True)
    backend_thread.start()

    with tempfile.TemporaryDirectory() as db_dir:
        reserved_ports = _ReservedPorts(2)
        proxy_port, readiness_port = reserved_ports.ports
        db_path = os.path.join(db_dir, "append_back.db")
        config_path = _write_append_back_config(
            proxy_port, backend.server_port, db_path
        )
        binary = _find_binary()
        reserved_ports.release()
        proc = subprocess.Popen(
            [binary, "-c", config_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=_proxy_env(readiness_port),
        )
        try:
            _wait_for_proxy(proxy_port, proc)
            _wait_for_store_ready(readiness_port, proc)
            yield OpenAI(
                api_key="not-needed",
                base_url=f"http://127.0.0.1:{proxy_port}/v1",
                default_headers={OWNER_HEADER: _owner_assertion("alice")},
                max_retries=0,
                timeout=10.0,
            )
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            os.unlink(config_path)
            backend.shutdown()
            backend.server_close()
            backend_thread.join(timeout=5)


@pytest.fixture(scope="session")
def other_owner_client(praxis_proxy):
    """Return a same-tenant client with a distinct immutable subject."""
    return OpenAI(
        api_key="not-needed",
        base_url=f"http://127.0.0.1:{praxis_proxy}/v1",
        default_headers={OWNER_HEADER: _owner_assertion("bob")},
        max_retries=0,
        timeout=10.0,
    )


@pytest.fixture(scope="session")
def tenant_praxis_proxy():
    """Start Praxis with deterministic test credentials mapped to tenants."""
    binary = _find_tenant_binary()
    with tempfile.TemporaryDirectory() as db_dir:
        reserved_ports = _ReservedPorts(2)
        port, readiness_port = reserved_ports.ports
        db_path = os.path.join(db_dir, "conversations.db")
        config_path = _write_tenant_config(port, db_path)

        reserved_ports.release()
        proc = subprocess.Popen(
            [binary, "-c", config_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=_proxy_env(readiness_port),
        )
        try:
            _wait_for_proxy(port, proc)
            _wait_for_store_ready(readiness_port, proc)
            yield port
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            os.unlink(config_path)


@pytest.fixture(scope="session")
def tenant_clients(tenant_praxis_proxy):
    """Return two official SDK clients sharing a store but not a tenant."""
    base_url = f"http://127.0.0.1:{tenant_praxis_proxy}/v1"
    options = {"base_url": base_url, "max_retries": 0, "timeout": 10.0}
    return (
        OpenAI(api_key="tenant-a-token", **options),
        OpenAI(api_key="tenant-b-token", **options),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    DATABASE_URL.startswith("postgres"),
    reason="cold-start lock regression uses SQLite file locking",
)
def test_cold_start_returns_503_until_store_is_ready():
    """The listener binds promptly but gates requests while SQLite is locked."""
    with tempfile.TemporaryDirectory() as db_dir:
        port = _free_port()
        db_path = os.path.join(db_dir, "cold-start.db")
        lock = sqlite3.connect(db_path)
        lock.execute("CREATE TABLE lock_holder (id INTEGER)")
        lock.commit()
        lock.execute("BEGIN EXCLUSIVE")
        lock_released = False
        config_path = _write_config(port, db_path)
        proc = subprocess.Popen(
            [_find_binary(), "-c", config_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        client = OpenAI(
            api_key="not-needed",
            base_url=f"http://127.0.0.1:{port}/v1",
            default_headers={OWNER_HEADER: _owner_assertion("cold-start")},
            max_retries=0,
            timeout=2.0,
        )
        try:
            _wait_for_proxy(port, proc)
            with pytest.raises(InternalServerError) as pending:
                client.conversations.retrieve("not-created")
            assert pending.value.status_code == 503, "cold-start must surface a 503 while the store is locked"

            lock.commit()
            lock.close()
            lock_released = True
            deadline = time.monotonic() + PROXY_STARTUP_TIMEOUT
            while True:
                try:
                    client.conversations.retrieve("not-created")
                except NotFoundError:
                    break
                except InternalServerError as error:
                    assert error.status_code == 503, "store warm-up must only surface 503 until ready"
                    if time.monotonic() >= deadline:
                        raise TimeoutError("store did not become ready after releasing SQLite lock")
                    time.sleep(0.1)
        finally:
            if not lock_released:
                if lock.in_transaction:
                    lock.rollback()
                lock.close()
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            os.unlink(config_path)


def _message_items(prefix: str, count: int) -> list[dict]:
    return [
        {
            "id": f"{prefix}_{index}",
            "type": "message",
            "role": "user",
            "content": f"message {index}",
        }
        for index in range(count)
    ]


class TestOpenAIConversations:
    """Wire-format compatibility tests for conversation CRUD."""

    def test_conversation_create(self, openai_client):
        conversation = openai_client.conversations.create(
            metadata={"topic": "demo"},
        )

        assert conversation.id.startswith("conv_")
        assert conversation.object == "conversation"
        assert conversation.metadata["topic"] == "demo"
        assert isinstance(conversation.created_at, int)
        assert conversation.created_at > 0

    def test_passthrough_chain_forwards_create_without_initializing_state(
        self, passthrough_client
    ):
        """A chain with initialize_state disabled still classifies and routes.

        The request reaches the backend unchanged and its response reaches the
        client, so disabling state costs nothing a passthrough chain uses.
        """
        response = passthrough_client.responses.create(
            model="gpt-4.1",
            input="Hello",
        )

        assert response.id == "resp_passthrough", "the backend response must reach the client unaltered"
        assert response.status == "completed", "the passthrough chain must not rewrite the response status"

        forwarded = _RecordingResponsesBackend.forwarded
        assert len(forwarded) == 1, "exactly one request should reach the backend"
        assert forwarded[0]["path"] == "/v1/responses", "the create path must be forwarded unchanged"
        assert forwarded[0]["body"]["model"] == "gpt-4.1", "the forwarded body must preserve the requested model"
        assert forwarded[0]["body"]["input"] == "Hello", "the forwarded body must preserve the request input"

    def test_managed_create_forwards_input_rebuilt_from_state(self, managed_state_client):
        """A managed create still forwards input after #1618 strips it internally.

        With state initialized, `input` is moved out of `request_body` and the
        outbound request is rebuilt from the shared history. The backend must still
        receive the client's array input, proving the move did not drop it.
        """
        input_items = [
            {"role": "user", "content": [{"type": "input_text", "text": "What is 2+2?"}]}
        ]
        response = managed_state_client.responses.create(
            model="gpt-4.1",
            input=input_items,
        )

        assert response.status == "completed", "the backend response must reach the client"

        forwarded = _RecordingResponsesBackend.forwarded
        assert len(forwarded) == 1, "exactly one request should reach the backend"
        assert forwarded[0]["path"] == "/v1/responses"
        assert forwarded[0]["body"]["input"] == input_items, (
            "the outbound body must carry the input rebuilt from state, "
            "not the input-stripped request_body"
        )

    @pytest.mark.skipif(
        os.environ.get("PRAXIS_TEST_RESPONSES_ONLY") != "1",
        reason="requires the Responses-only build from make test-responses-features",
    )
    def test_agentic_loop_requires_separate_feature(self, tmp_path):
        """Responses-only builds must reject agent orchestration at startup."""
        config = {
            "listeners": [{
                "name": "test",
                "address": f"127.0.0.1:{_free_port()}",
                "filter_chains": ["agent"],
            }],
            "filter_chains": [{
                "name": "agent",
                "filters": [{"filter": "openai_agentic_loop"}],
            }],
        }
        config_path = tmp_path / "agent.yaml"
        config_path.write_text(json.dumps(config))
        proc = subprocess.Popen(
            [_find_binary(), "-c", str(config_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            output, _ = proc.communicate(timeout=PROXY_STARTUP_TIMEOUT)
            assert proc.returncode != 0, "an unavailable agent must fail startup"
            assert "openai_agentic_loop" in output, output
            assert "unknown filter" in output.lower(), output
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    @pytest.mark.parametrize("chunked_response_store", [True, False], indirect=True)
    def test_chunked_response_is_retrievable_with_composed_filters(
        self, chunked_response_client
    ):
        """The response hook must finish the write on either runtime before returning."""
        response = chunked_response_client.responses.create(
            model="gpt-4.1",
            input="Hello",
        )

        assert response.id == "resp_sdk_chunked"
        retrieved = chunked_response_client.responses.retrieve(response.id)
        assert retrieved.id == response.id
        assert retrieved.status == "completed"
        assert retrieved.output_text == "chunked"

    def test_decimal_created_at_persists_and_retrieves_through_sdk(
        self, decimal_created_at_store
    ):
        """Buffered store must persist finite JSON numbers in ``created_at`` (#2181)."""
        client, stamp, response_id = decimal_created_at_store
        response = client.responses.create(
            model="gpt-4.1",
            input="timestamp",
            store=True,
        )

        assert response.status == "completed"
        assert response.id == response_id
        assert response.created_at == stamp

        retrieved = client.responses.retrieve(response.id)
        assert retrieved.id == response_id
        assert retrieved.status == "completed"
        assert retrieved.created_at == stamp

    @pytest.mark.skipif(
        DATABASE_URL.startswith("postgres"),
        reason="deterministic response-store outage uses a temporary SQLite table",
    )
    def test_response_delete_store_failure_returns_server_error_envelope(
        self, chunked_response_store
    ):
        """DELETE maps a live store failure to the Responses error envelope."""
        client, db_path, responses_table = chunked_response_store
        database = sqlite3.connect(db_path)
        try:
            database.execute(f'DROP TABLE "{responses_table}"')
            database.commit()
        finally:
            database.close()

        with pytest.raises(InternalServerError) as exc_info:
            client.responses.delete("resp_delete_store_failure")

        error = exc_info.value
        assert error.status_code == 500, (
            "a DELETE store failure must return HTTP 500"
        )
        assert error.response.headers["content-type"].startswith(
            "application/json"
        ), "a DELETE store failure must return a JSON response"
        assert error.response.json() == {
            "error": {
                "code": "server_error",
                "message": "Internal server error.",
                "param": None,
                "type": "server_error",
            }
        }, "a DELETE store failure must return the standard server_error envelope"

    def test_malformed_response_body_never_releases_a_lost_turn(
        self, malformed_response_client
    ):
        """A malformed 2xx body must fail closed instead of silently dropping the turn.

        The backend returns `200 application/json` with an unparseable body, so
        append-back cannot recover the turn. Releasing that body would report
        success to the client while the conversation history is lost (#950);
        under the default `failure_mode: closed` the proxy withholds it instead.
        """
        conversation = malformed_response_client.conversations.create()

        # An `APIError` means the proxy withheld the turn. A released malformed
        # body instead surfaces as a bare `JSONDecodeError` from the SDK's own
        # parse — the client believing it got a successful response.
        with pytest.raises(openai.APIError):
            malformed_response_client.responses.create(
                model="gpt-4.1",
                input="Hello",
                extra_body={"conversation": conversation.id},
            )

        # The SDK raises for both a withheld 5xx and an unparseable 200, so the
        # status code is asserted over raw HTTP. Pingora may also reset the
        # connection rather than emit a status once bytes are committed.
        base_url = str(malformed_response_client.base_url).rstrip("/")
        try:
            raw = httpx.post(
                f"{base_url}/responses",
                json={
                    "model": "gpt-4.1",
                    "input": "Hello",
                    "conversation": conversation.id,
                },
                headers={OWNER_HEADER: _owner_assertion("alice")},
                timeout=10.0,
            )
        except httpx.HTTPError:
            pass  # A reset connection is the committed-bytes form of fail-closed.
        else:
            assert raw.status_code >= 500, (
                "a malformed upstream body must not be released as a success: "
                f"got {raw.status_code} with body {raw.text!r}"
            )

        page = malformed_response_client.conversations.items.list(conversation.id)
        assert page.data == [], (
            "a turn the proxy could not persist must leave no partial history"
        )

        malformed_response_client.conversations.delete(conversation.id)

    @staticmethod
    def _set_stored_status(db_path, table, response_id, status):
        """Overwrite the stored response object's status directly in SQLite.

        Marks the record as a background response, which the OpenAI cancel
        contract requires, alongside the requested status.
        """
        database = sqlite3.connect(db_path)
        try:
            row = database.execute(
                f'SELECT response_object FROM "{table}" WHERE id = ?',
                (response_id,),
            ).fetchone()
            assert row is not None, "the created response must be persisted"
            stored = json.loads(row[0])
            stored["background"] = True
            stored["status"] = status
            stored["_praxis_provenance"] = "gateway_managed"
            database.execute(
                f'UPDATE "{table}" SET response_object = ? WHERE id = ?',
                (json.dumps(stored, separators=(",", ":")), response_id),
            )
            database.commit()
        finally:
            database.close()

    @pytest.mark.skipif(
        DATABASE_URL.startswith("postgres"),
        reason="queued-status seeding rewrites the SQLite row directly",
    )
    def test_response_cancel_transitions_queued_to_cancelled(
        self, chunked_response_store
    ):
        """Cancelling a queued response atomically transitions it."""
        client, db_path, table = chunked_response_store
        response = client.responses.create(model="gpt-4.1", input="Hello")
        self._set_stored_status(db_path, table, response.id, "queued")

        cancelled = client.responses.cancel(response.id)

        assert cancelled.id == response.id
        assert cancelled.status == "cancelled", (
            "cancel must return the response object with status cancelled"
        )
        retrieved = client.responses.retrieve(response.id)
        assert retrieved.status == "cancelled", (
            "polling must observe the cancelled status"
        )

    @pytest.mark.skipif(
        DATABASE_URL.startswith("postgres"),
        reason="queued-status seeding rewrites the SQLite row directly",
    )
    def test_response_cancel_is_idempotent(self, chunked_response_store):
        """Repeated cancellation returns the stored response unchanged."""
        client, db_path, table = chunked_response_store
        response = client.responses.create(model="gpt-4.1", input="Hello")
        self._set_stored_status(db_path, table, response.id, "queued")

        first = client.responses.cancel(response.id)
        second = client.responses.cancel(response.id)

        assert first.status == "cancelled"
        assert second.status == "cancelled", (
            "a second cancel must return the stored response, not an error"
        )

    def test_response_cancel_completed_returns_400(self, chunked_response_store):
        """A terminal response can no longer be cancelled."""
        client, _, _ = chunked_response_store
        response = client.responses.create(model="gpt-4.1", input="Hello")
        assert response.status == "completed"

        with pytest.raises(BadRequestError) as exc_info:
            client.responses.cancel(response.id)

        assert exc_info.value.status_code == 400
        message = exc_info.value.response.json()["error"]["message"]
        assert "Cannot cancel a response with status of 'completed'" in message
        retrieved = client.responses.retrieve(response.id)
        assert retrieved.status == "completed", (
            "a rejected cancel must not modify the stored response"
        )

    def test_response_cancel_unknown_id_returns_404(self, chunked_response_client):
        """Cancelling a missing response is indistinguishable from no access."""
        with pytest.raises(NotFoundError) as exc_info:
            chunked_response_client.responses.cancel("resp_cancel_missing")

        assert exc_info.value.status_code == 404

    def test_conversation_create_no_metadata(self, openai_client):
        conversation = openai_client.conversations.create()

        assert conversation.object == "conversation"
        assert conversation.metadata == {}

        openai_client.conversations.delete(conversation.id)

    def test_conversation_retrieve(self, openai_client):
        conversation = openai_client.conversations.create(
            metadata={"topic": "demo"},
        )

        retrieved = openai_client.conversations.retrieve(conversation.id)

        assert retrieved.id == conversation.id
        assert retrieved.object == "conversation"
        assert retrieved.metadata["topic"] == "demo"
        assert retrieved.created_at == conversation.created_at

    def test_bodyless_retrieve_ignores_invalid_json_bytes(self, openai_client):
        conversation = openai_client.conversations.create()
        response = httpx.request(
            "GET",
            f"{str(openai_client.base_url).rstrip('/')}"
            f"/conversations/{conversation.id}",
            headers={
                "Authorization": "Bearer not-needed",
                OWNER_HEADER: _owner_assertion("alice"),
                "Content-Type": "application/json",
            },
            content=b"not valid json",
            timeout=10,
        )

        assert response.status_code == 200
        assert response.json()["id"] == conversation.id

    def test_missing_operation_classifier_fails_closed(self, classifier_missing_proxy):
        response = httpx.get(
            f"http://127.0.0.1:{classifier_missing_proxy}/v1/conversations/conv_unclassified",
            headers={
                "Authorization": "Bearer not-needed",
                OWNER_HEADER: _owner_assertion("alice"),
            },
            timeout=10,
        )

        assert response.status_code == 500, "missing operation classifier must fail closed with 500"
        assert response.json()["error"]["type"] == "server_error", "fail-closed error envelope type must be server_error"

    def test_upgrade_on_conversation_route_fails_closed(self, openai_client):
        response = httpx.get(
            f"{str(openai_client.base_url).rstrip('/')}/conversations/conv_upgrade",
            headers={
                "Authorization": "Bearer not-needed",
                OWNER_HEADER: _owner_assertion("alice"),
                "Connection": "Upgrade",
                "Upgrade": "websocket",
                "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==",
                "Sec-WebSocket-Version": "13",
            },
            timeout=10,
        )

        assert response.status_code == 500, "upgrade on conversation route must fail closed with 500"
        assert response.json()["error"]["type"] == "server_error", "fail-closed error envelope type must be server_error"

    def test_conversation_retrieve_nonexistent(self, openai_client):
        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.retrieve("conv_nonexistent")
        assert exc_info.value.status_code == 404, "missing conversation must return 404"

    def test_conversation_update(self, openai_client):
        conversation = openai_client.conversations.create(
            metadata={"topic": "demo"},
        )

        updated = openai_client.conversations.update(
            conversation.id,
            metadata={"topic": "project-x"},
        )

        assert updated.id == conversation.id
        assert updated.metadata["topic"] == "project-x"
        assert updated.created_at == conversation.created_at

    def test_conversation_update_nonexistent(self, openai_client):
        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.update(
                "conv_nonexistent",
                metadata={"topic": "nope"},
            )
        assert exc_info.value.status_code == 404, "updating a missing conversation must return 404"

    def test_conversation_update_preserves_items(self, openai_client):
        # End-to-end smoke check that a metadata update coexists with existing
        # conversation history: after appending a second item and updating the
        # metadata, both items are still listable and the metadata took effect.
        #
        # This is a sequential flow, so it does NOT reproduce the #1144 race
        # (a concurrent append committing between the update handler's read and
        # its write). It also lists via the normalized items table, whereas
        # #1144 clobbered only the denormalized `messages` cache. The actual
        # race regression guard is the deterministic Rust test
        # `update_conversation_metadata_does_not_clobber_concurrent_append` in
        # apis/src/openai/conversations/tests.rs, which injects an append during
        # the handler's read and asserts on the messages cache directly.
        conversation = openai_client.conversations.create(
            metadata={"topic": "demo"},
            items=[
                {"type": "message", "role": "user", "content": "first"},
            ],
        )
        openai_client.conversations.items.create(
            conversation.id,
            items=[
                {"type": "message", "role": "assistant", "content": "second"},
            ],
        )

        updated = openai_client.conversations.update(
            conversation.id,
            metadata={"topic": "project-x"},
        )
        assert updated.metadata["topic"] == "project-x"

        page = openai_client.conversations.items.list(conversation.id, order="asc")
        texts = [item.content[0].text for item in page.data]
        assert texts == ["first", "second"], (
            "metadata update must not drop conversation items"
        )

    def test_conversation_delete(self, openai_client):
        conversation = openai_client.conversations.create(
            metadata={"topic": "demo"},
        )

        deleted = openai_client.conversations.delete(conversation.id)

        assert deleted.id == conversation.id
        assert deleted.object == "conversation.deleted"
        assert deleted.deleted is True

    def test_deleted_conversation_not_retrievable(self, openai_client):
        conversation = openai_client.conversations.create()
        openai_client.conversations.delete(conversation.id)

        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.retrieve(conversation.id)
        assert exc_info.value.status_code == 404, "retrieving a deleted conversation must return 404"

    def test_deleted_conversation_hides_preserved_item_rows(self, openai_client):
        conversation = openai_client.conversations.create(
            items=[
                {
                    "id": "item_keep",
                    "type": "message",
                    "role": "user",
                    "content": "keep me",
                },
            ],
        )
        openai_client.conversations.delete(conversation.id)

        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.items.retrieve(
                "item_keep",
                conversation_id=conversation.id,
            )
        assert exc_info.value.status_code == 404, "deleted conversation must hide preserved item rows with 404"

        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.items.create(
                conversation.id,
                items=[{"type": "message", "role": "user", "content": "too late"}],
            )
        assert exc_info.value.status_code == 404

        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.items.create(conversation.id, items=[])
        assert exc_info.value.status_code == 404, (
            "an empty item batch must not bypass the missing-parent check"
        )

        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.items.delete(
                "item_keep",
                conversation_id=conversation.id,
            )
        assert exc_info.value.status_code == 404

    def test_same_tenant_other_owner_cannot_access_state(
        self, openai_client, other_owner_client
    ):
        conversation = openai_client.conversations.create(
            metadata={"visibility": "private"},
            items=[
                {
                    "id": "item_owner_private",
                    "type": "message",
                    "role": "user",
                    "content": "secret",
                }
            ],
        )

        with pytest.raises(NotFoundError):
            other_owner_client.conversations.retrieve(conversation.id)
        with pytest.raises(NotFoundError):
            other_owner_client.conversations.items.list(conversation.id)
        with pytest.raises(NotFoundError):
            other_owner_client.conversations.items.retrieve(
                "item_owner_private", conversation_id=conversation.id
            )
        with pytest.raises(NotFoundError):
            other_owner_client.conversations.update(
                conversation.id, metadata={"visibility": "public"}
            )
        with pytest.raises(NotFoundError):
            other_owner_client.conversations.delete(conversation.id)

        retrieved = openai_client.conversations.retrieve(conversation.id)
        assert retrieved.metadata["visibility"] == "private", "owner must still see private state unchanged after denied cross-owner access"

    def test_empty_item_batch_preserves_existing_items(self, openai_client):
        conversation = openai_client.conversations.create(
            items=[
                {
                    "id": "item_empty_keep",
                    "type": "message",
                    "role": "user",
                    "content": "keep me",
                }
            ]
        )

        page = openai_client.conversations.items.create(conversation.id, items=[])
        assert page.object == "list", "an empty batch must return the list envelope"
        assert page.data == [], "an empty batch must not create items"

        remaining = openai_client.conversations.items.list(conversation.id)
        assert [item.id for item in remaining.data] == [
            "item_empty_keep"
        ], "an empty batch must leave existing items untouched"

    def test_empty_item_list_is_sdk_compatible(self, openai_client):
        conversation = openai_client.conversations.create()

        page = openai_client.conversations.items.list(conversation.id)

        assert page.object == "list"
        assert page.data == []
        assert page.first_id == ""
        assert page.last_id == ""
        assert page.has_more is False

    def test_conversation_delete_nonexistent(self, openai_client):
        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.delete("conv_nonexistent")
        assert exc_info.value.status_code == 404, "deleting a missing conversation must return 404"

    def test_initial_items_are_sdk_compatible(self, openai_client):
        conversation = openai_client.conversations.create(
            metadata={"topic": "items"},
            items=[
                {"type": "message", "role": "user", "content": "hello"},
            ],
        )

        page = openai_client.conversations.items.list(
            conversation.id,
            order="asc",
        )

        item = page.data[0]
        assert item.id.startswith("item_")
        assert item.type == "message"
        assert item.role == "user"
        assert item.status == "completed"
        assert item.content[0].type == "input_text"
        assert item.content[0].text == "hello"

    def test_configuration_update_item_round_trip(self, openai_client):
        conversation = openai_client.conversations.create()

        created = openai_client.conversations.items.create(
            conversation.id,
            items=[
                {
                    "type": "configuration_update",
                    "reasoning": {"effort": "high"},
                },
            ],
        )

        item = created.data[0]
        assert item.id.startswith("item_"), "create must assign a server item ID"
        assert item.type == "configuration_update", "create must echo the item type"
        assert _reasoning_effort(item) == "high", "create must echo the configured effort"

        page = openai_client.conversations.items.list(
            conversation.id,
            order="asc",
        )
        listed = page.data[0]
        assert listed.id == item.id, "list must return the created item"
        assert listed.type == "configuration_update", "list must preserve the item type"
        assert _reasoning_effort(listed) == "high", "list must preserve the configured effort"

        retrieved = openai_client.conversations.items.retrieve(
            item.id, conversation_id=conversation.id
        )
        assert retrieved.type == "configuration_update", "retrieve must preserve the item type"
        assert _reasoning_effort(retrieved) == "high", "retrieve must preserve the configured effort"

    def test_item_create_returns_all_items(self, openai_client):
        conversation = openai_client.conversations.create()

        created = openai_client.conversations.items.create(
            conversation.id,
            items=[
                {
                    "id": "item_batch_user",
                    "type": "message",
                    "role": "user",
                    "content": "question",
                },
                {
                    "id": "item_batch_assistant",
                    "type": "message",
                    "role": "assistant",
                    "content": "answer",
                },
            ],
        )

        assert created.object == "list"
        assert [item.id for item in created.data] == [
            "item_batch_user",
            "item_batch_assistant",
        ]
        assert created.first_id == "item_batch_user"
        assert created.last_id == "item_batch_assistant"
        assert created.has_more is False

    def test_item_list_cursor_pagination_and_order(self, openai_client):
        conversation = openai_client.conversations.create(
            items=[
                {
                    "id": f"item_page_{index}",
                    "type": "message",
                    "role": "user",
                    "content": f"message {index}",
                }
                for index in range(3)
            ],
        )

        first = openai_client.conversations.items.list(
            conversation.id,
            limit=2,
            order="asc",
        )
        assert [item.id for item in first.data] == [
            "item_page_0",
            "item_page_1",
        ]
        assert first.first_id == "item_page_0"
        assert first.last_id == "item_page_1"
        assert first.has_more is True

        second = openai_client.conversations.items.list(
            conversation.id,
            after=first.last_id,
            limit=2,
            order="asc",
        )
        assert [item.id for item in second.data] == ["item_page_2"]
        assert second.has_more is False

        descending = openai_client.conversations.items.list(
            conversation.id,
            order="desc",
        )
        assert [item.id for item in descending.data] == [
            "item_page_2",
            "item_page_1",
            "item_page_0",
        ]

    @pytest.mark.parametrize("order", ["asc", "desc"])
    def test_complete_history_order_after_deletes_and_appends(
        self, openai_client, order
    ):
        """#532: paging must preserve append order across deleted sequence gaps."""
        conversation = openai_client.conversations.create()
        try:
            expected = []
            for batch in range(6):
                items = _message_items(f"item_history_{order}_{batch}", 20)
                openai_client.conversations.items.create(conversation.id, items=items)
                expected.extend(item["id"] for item in items)

            # Remove the head, a page boundary, and the tail before appending.
            for item_id in [expected[0], expected[19], expected[-1]]:
                openai_client.conversations.items.delete(
                    item_id, conversation_id=conversation.id
                )
                expected.remove(item_id)
            appended = _message_items(f"item_history_{order}_final", 8)
            openai_client.conversations.items.create(conversation.id, items=appended)
            expected.extend(item["id"] for item in appended)

            seen = []
            after = None
            while True:
                page = openai_client.conversations.items.list(
                    conversation.id, order=order, limit=17, after=after
                )
                assert page.data, "nonterminal pagination must make progress"
                ids = [item.id for item in page.data]
                assert page.first_id == ids[0]
                assert page.last_id == ids[-1]
                assert not set(ids).intersection(seen), "cursor repeated history"
                seen.extend(ids)
                if not page.has_more:
                    break
                after = page.last_id

            assert seen == (expected if order == "asc" else expected[::-1])
        finally:
            openai_client.conversations.delete(conversation.id)

    def test_item_crud_is_sdk_compatible(self, openai_client):
        conversation = openai_client.conversations.create()

        created = openai_client.conversations.items.create(
            conversation.id,
            items=[
                {"type": "message", "role": "assistant", "content": "hi"},
            ],
        )
        item = created.data[0]
        assert item.id.startswith("item_")
        assert item.type == "message"
        assert item.role == "assistant"
        assert item.status == "completed"
        assert item.content[0].type == "output_text"
        assert item.content[0].text == "hi"
        assert item.content[0].annotations == []

        retrieved = openai_client.conversations.items.retrieve(
            item.id,
            conversation_id=conversation.id,
        )
        assert retrieved.id == item.id
        assert retrieved.status == "completed"
        assert retrieved.content[0].text == "hi"

        deleted = openai_client.conversations.items.delete(
            item.id,
            conversation_id=conversation.id,
        )
        assert deleted.id == conversation.id
        with pytest.raises(NotFoundError):
            openai_client.conversations.items.retrieve(
                item.id,
                conversation_id=conversation.id,
            )

    def test_default_item_projection_keeps_required_keys(self, openai_client):
        conversation = openai_client.conversations.create()
        try:
            created = openai_client.conversations.items.create(
                conversation.id,
                items=[
                    {"type": "message", "role": "assistant", "content": "hello"},
                    {
                        "type": "code_interpreter_call",
                        "id": "ci_fixture",
                        "code": None,
                        "status": "completed",
                        "container_id": "cntr_fixture",
                        "outputs": [{"type": "logs", "logs": "done"}],
                    },
                ],
            )
            listed = openai_client.conversations.items.list(conversation.id)
            message = next(row for row in created.data if row.type == "message")
            code = next(row for row in created.data if row.type == "code_interpreter_call")

            for source_name, rows in (
                ("create", created.data),
                ("list", listed.data),
            ):
                source_message = next(row for row in rows if row.type == "message")
                source_code = next(
                    row for row in rows if row.type == "code_interpreter_call"
                )
                # exclude_unset keeps SDK defaults out so omitted wire keys fail.
                message_json = source_message.model_dump(
                    mode="json", exclude_unset=True
                )
                code_json = source_code.model_dump(mode="json", exclude_unset=True)
                assert "logprobs" in message_json["content"][0], (
                    f"{source_name} must keep the required logprobs key on the wire"
                )
                assert message_json["content"][0]["logprobs"] == [], (
                    f"{source_name} must keep required empty logprobs"
                )
                assert "outputs" in code_json, (
                    f"{source_name} must keep the required outputs key on the wire"
                )
                assert code_json["outputs"] is None, (
                    f"{source_name} must keep required outputs as null when withheld"
                )

            retrieved_message = openai_client.conversations.items.retrieve(
                message.id,
                conversation_id=conversation.id,
            )
            retrieved_code = openai_client.conversations.items.retrieve(
                code.id,
                conversation_id=conversation.id,
            )
            retrieved_message_json = retrieved_message.model_dump(
                mode="json", exclude_unset=True
            )
            retrieved_code_json = retrieved_code.model_dump(
                mode="json", exclude_unset=True
            )
            assert "logprobs" in retrieved_message_json["content"][0]
            assert retrieved_message_json["content"][0]["logprobs"] == []
            assert "outputs" in retrieved_code_json
            assert retrieved_code_json["outputs"] is None

            included_code = openai_client.conversations.items.retrieve(
                code.id,
                conversation_id=conversation.id,
                include=["code_interpreter_call.outputs"],
            )
            included_code_json = included_code.model_dump(
                mode="json", exclude_unset=True
            )
            assert included_code_json["outputs"] == [
                {"type": "logs", "logs": "done"}
            ]
        finally:
            openai_client.conversations.delete(conversation.id)

    @pytest.mark.parametrize("initial_items", [True, False], ids=["create", "append"])
    @pytest.mark.parametrize("call_id", ["omitted", None, "call_preserved"])
    @pytest.mark.parametrize(
        "item_type,payload_field,payload",
        [
            ("tool_search_call", "arguments", {}),
            ("tool_search_output", "tools", []),
        ],
    )
    def test_tool_search_call_id_round_trip(
        self, openai_client, initial_items, call_id, item_type, payload_field, payload
    ):
        item = {"type": item_type, "execution": "server", payload_field: payload}
        if call_id != "omitted":
            item["call_id"] = call_id
        expected_call_id = None if call_id == "omitted" else call_id

        conversation = openai_client.conversations.create(
            items=[item] if initial_items else [],
        )
        try:
            if not initial_items:
                created = openai_client.conversations.items.create(
                    conversation.id, items=[item],
                )
                assert len(created.data) == 1, "append must return the created item"
                assert created.data[0].model_dump(exclude_unset=True)["call_id"] == expected_call_id

            page = openai_client.conversations.items.list(conversation.id)
            assert len(page.data) == 1, "the tool-search item must be stored"
            stored = page.data[0]
            stored_json = stored.model_dump(exclude_unset=True)
            assert stored_json["call_id"] == expected_call_id, "call_id must be present and preserve supplied values"
            assert stored.type == item_type, "normalization must preserve the tool-search type"
            assert stored.id.startswith("item_"), "omitted item IDs must still be generated"
            assert stored.status == "completed", "omitted status must still default to completed"
            assert stored_json[payload_field] == payload, "normalization must preserve the tool-search payload"

            retrieved = openai_client.conversations.items.retrieve(
                stored.id, conversation_id=conversation.id,
            )
            assert retrieved.model_dump(exclude_unset=True) == stored_json, (
                "list and retrieve must return the same item"
            )
        finally:
            openai_client.conversations.delete(conversation.id)

    def test_encoded_item_id_is_sdk_compatible(self, openai_client):
        conversation = openai_client.conversations.create()

        openai_client.conversations.items.create(
            conversation.id,
            items=[
                {
                    "id": "item with space",
                    "type": "message",
                    "role": "user",
                    "content": "encoded",
                },
            ],
        )

        retrieved = openai_client.conversations.items.retrieve(
            "item with space",
            conversation_id=conversation.id,
        )
        assert retrieved.id == "item with space"
        assert retrieved.content[0].text == "encoded"

        openai_client.conversations.items.create(
            conversation.id,
            items=[
                {
                    "id": "item_after_space",
                    "type": "message",
                    "role": "assistant",
                    "content": "after",
                },
            ],
        )

        page = openai_client.conversations.items.list(
            conversation.id,
            after="item with space",
            order="asc",
        )
        assert [item.id for item in page.data] == ["item_after_space"]

        openai_client.conversations.items.delete(
            "item with space",
            conversation_id=conversation.id,
        )
        with pytest.raises(NotFoundError):
            openai_client.conversations.items.retrieve(
                "item with space",
                conversation_id=conversation.id,
            )

    def test_item_operations_for_missing_resources(self, openai_client):
        missing_conversation = "conv_missing_sdk_integration"
        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.items.list(missing_conversation)
        assert exc_info.value.status_code == 404, "listing items on a missing conversation must return 404"

        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.items.create(
                missing_conversation,
                items=[
                    {
                        "type": "message",
                        "role": "user",
                        "content": "unreachable",
                    }
                ],
            )
        assert exc_info.value.status_code == 404, "creating items on a missing conversation must return 404"

        conversation = openai_client.conversations.create()
        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.items.retrieve(
                "item_missing_sdk_integration",
                conversation_id=conversation.id,
            )
        assert exc_info.value.status_code == 404, "retrieving a missing item must return 404"

        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.items.delete(
                "item_missing_sdk_integration",
                conversation_id=conversation.id,
            )
        assert exc_info.value.status_code == 404, "deleting a missing item must return 404"

    def test_duplicate_item_id_is_rejected(self, openai_client):
        conversation = openai_client.conversations.create(
            items=[
                {
                    "id": "item_duplicate",
                    "type": "message",
                    "role": "user",
                    "content": "first",
                }
            ],
        )

        with pytest.raises(BadRequestError) as exc_info:
            openai_client.conversations.items.create(
                conversation.id,
                items=[
                    {
                        "id": "item_duplicate",
                        "type": "message",
                        "role": "user",
                        "content": "second",
                    }
                ],
            )
        assert exc_info.value.status_code == 400, "duplicate item id must be rejected with 400"

    def test_owner_wide_item_id_conflict_is_rejected_atomically(
        self, openai_client, other_owner_client
    ):
        shared = {
            "id": "item_owner_wide_conflict",
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "original"}],
        }
        first = openai_client.conversations.create(items=[shared])
        second = openai_client.conversations.create()
        before = openai_client.conversations.items.list(first.id).model_dump()
        preceding = {**shared, "id": "item_before_owner_wide_conflict"}

        with pytest.raises(BadRequestError) as exc_info:
            openai_client.conversations.create(items=[preceding, shared])
        assert exc_info.value.status_code == 400, "an owner-wide item ID conflict on create must return 400"
        assert exc_info.value.body["type"] == "invalid_request_error", "create conflicts must use the invalid_request_error envelope"

        with pytest.raises(BadRequestError) as exc_info:
            openai_client.conversations.items.create(
                second.id, items=[preceding, shared]
            )
        assert exc_info.value.status_code == 400, "an owner-wide item ID conflict on append must return 400"
        assert exc_info.value.body["type"] == "invalid_request_error", "append conflicts must use the invalid_request_error envelope"
        assert openai_client.conversations.items.list(first.id).model_dump() == before, "the source conversation must be unchanged"
        assert openai_client.conversations.items.list(second.id).data == [], "the failed batch must not persist its preceding item"

        created = openai_client.conversations.items.create(
            second.id, items=[preceding]
        )
        assert [item.id for item in created.data] == [preceding["id"]]
        other = other_owner_client.conversations.create(items=[shared])
        assert [
            item.id for item in other_owner_client.conversations.items.list(other.id).data
        ] == [shared["id"]]

    @pytest.mark.parametrize(
        "query",
        ["limit=101", "limit=-1", "order=sideways", "after="],
    )
    def test_invalid_item_list_query_is_rejected(
        self,
        openai_client,
        query,
    ):
        conversation = openai_client.conversations.create()
        response = httpx.get(
            f"{str(openai_client.base_url).rstrip('/')}"
            f"/conversations/{conversation.id}/items?{query}",
            headers={
                "Authorization": "Bearer not-needed",
                OWNER_HEADER: _owner_assertion("alice"),
            },
            timeout=10,
        )
        assert response.status_code == 400, "invalid item list query must return 400"
        error = response.json()["error"]
        assert error["type"] == "invalid_request_error", "error envelope type must be invalid_request_error"
        assert error["message"], "error envelope must include a message"

    def test_conversation_invalid_metadata_type(self, openai_client):
        with pytest.raises(BadRequestError) as exc_info:
            openai_client.conversations.create(metadata="not-an-object")
        assert exc_info.value.status_code == 400, "non-object metadata must be rejected with 400"

    def test_conversation_metadata_too_many_keys(self, openai_client):
        metadata = {f"key{i}": f"val{i}" for i in range(17)}
        with pytest.raises(BadRequestError) as exc_info:
            openai_client.conversations.create(metadata=metadata)
        assert exc_info.value.status_code == 400, "too many metadata keys must be rejected with 400"

    def test_conversation_accepts_twenty_initial_items(self, openai_client):
        conversation = openai_client.conversations.create(
            items=_message_items("item_initial_limit", 20),
        )

        page = openai_client.conversations.items.list(
            conversation.id,
            limit=20,
            order="asc",
        )
        assert [item.id for item in page.data] == [
            f"item_initial_limit_{index}" for index in range(20)
        ]
        assert page.has_more is False

    def test_conversation_rejects_more_than_twenty_initial_items(
        self,
        openai_client,
    ):
        with pytest.raises(BadRequestError) as exc_info:
            openai_client.conversations.create(
                items=_message_items("item_initial_over_limit", 21),
            )
        assert exc_info.value.status_code == 400, "more than twenty initial items must be rejected with 400"

    def test_item_create_accepts_twenty_items(self, openai_client):
        conversation = openai_client.conversations.create()

        created = openai_client.conversations.items.create(
            conversation.id,
            items=_message_items("item_append_limit", 20),
        )

        assert [item.id for item in created.data] == [
            f"item_append_limit_{index}" for index in range(20)
        ]
        assert created.has_more is False

    def test_oversized_item_batch_is_rejected_atomically(self, openai_client):
        conversation = openai_client.conversations.create()

        with pytest.raises(BadRequestError) as exc_info:
            openai_client.conversations.items.create(
                conversation.id,
                items=_message_items("item_append_over_limit", 21),
            )
        assert exc_info.value.status_code == 400, "oversized item batch must be rejected with 400"

        page = openai_client.conversations.items.list(conversation.id)
        assert page.data == [], "rejected batch must not persist any items"

    @pytest.mark.parametrize(
        "key_character,value_character,key_length,value_length",
        [
            pytest.param("k", "v", 64, 512, id="ascii-boundary"),
            pytest.param("é", "界", 64, 512, id="unicode-boundary"),
            pytest.param("🦀", "😀", 64, 512, id="astral-boundary"),
            pytest.param("é", "界", 33, 171, id="unicode-byte-regression"),
        ],
    )
    def test_metadata_length_boundaries_are_accepted(
        self, openai_client, key_character, value_character, key_length, value_length
    ):
        boundary_metadata = {key_character * key_length: value_character * value_length}
        conversation = openai_client.conversations.create(
            metadata=boundary_metadata,
        )
        assert conversation.metadata == boundary_metadata
        assert openai_client.conversations.retrieve(conversation.id).metadata == boundary_metadata

        updated_metadata = {value_character * key_length: key_character * value_length}
        updated = openai_client.conversations.update(
            conversation.id,
            metadata=updated_metadata,
        )
        assert updated.metadata == updated_metadata
        assert openai_client.conversations.retrieve(conversation.id).metadata == updated_metadata

    @pytest.mark.parametrize(
        "metadata",
        [
            pytest.param({"k" * 65: "value"}, id="key-too-long"),
            pytest.param({"key": "v" * 513}, id="value-too-long"),
            pytest.param({"é" * 65: "value"}, id="unicode-key-too-long"),
            pytest.param({"key": "界" * 513}, id="unicode-value-too-long"),
            pytest.param({"🦀" * 65: "value"}, id="astral-key-too-long"),
            pytest.param({"key": "😀" * 513}, id="astral-value-too-long"),
            pytest.param({"key": 123}, id="non-string-value"),
        ],
    )
    def test_invalid_metadata_is_rejected_on_create(
        self,
        openai_client,
        metadata,
    ):
        with pytest.raises(BadRequestError) as exc_info:
            openai_client.conversations.create(metadata=metadata)
        assert exc_info.value.status_code == 400, "invalid metadata must be rejected on create with 400"

    @pytest.mark.parametrize(
        "metadata",
        [
            pytest.param({"k" * 65: "value"}, id="key-too-long"),
            pytest.param({"key": "v" * 513}, id="value-too-long"),
            pytest.param({"é" * 65: "value"}, id="unicode-key-too-long"),
            pytest.param({"key": "界" * 513}, id="unicode-value-too-long"),
            pytest.param({"🦀" * 65: "value"}, id="astral-key-too-long"),
            pytest.param({"key": "😀" * 513}, id="astral-value-too-long"),
            pytest.param({"key": 123}, id="non-string-value"),
        ],
    )
    def test_invalid_metadata_is_rejected_on_update(
        self,
        openai_client,
        metadata,
    ):
        original_metadata = {"topic": "unchanged"}
        conversation = openai_client.conversations.create(metadata=original_metadata)

        with pytest.raises(BadRequestError) as exc_info:
            openai_client.conversations.update(
                conversation.id,
                metadata=metadata,
            )
        assert exc_info.value.status_code == 400, "invalid metadata must be rejected on update with 400"
        assert openai_client.conversations.retrieve(conversation.id).metadata == original_metadata

    def test_conversation_update_replaces_and_clears_metadata(self, openai_client):
        conversation = openai_client.conversations.create(
            metadata={"old": "value", "keep": "original"},
        )

        replaced = openai_client.conversations.update(
            conversation.id,
            metadata={"keep": "replacement", "new": "value"},
        )
        assert replaced.metadata == {"keep": "replacement", "new": "value"}

        cleared = openai_client.conversations.update(
            conversation.id,
            metadata={},
        )
        assert cleared.metadata == {}

    def test_function_call_items_round_trip(self, openai_client):
        conversation = openai_client.conversations.create()
        call_id = "call_conversation_round_trip"

        created = openai_client.conversations.items.create(
            conversation.id,
            items=[
                {
                    "id": "item_function_call",
                    "type": "function_call",
                    "call_id": call_id,
                    "name": "get_weather",
                    "arguments": '{"city":"Paris"}',
                },
                {
                    "id": "item_function_call_output",
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": "sunny",
                },
            ],
        )

        function_call, function_output = created.data
        assert function_call.type == "function_call"
        assert function_call.call_id == call_id
        assert function_call.name == "get_weather"
        assert json.loads(function_call.arguments) == {"city": "Paris"}
        assert function_output.type == "function_call_output"
        assert function_output.call_id == call_id
        assert function_output.output == "sunny"

        page = openai_client.conversations.items.list(
            conversation.id,
            order="asc",
        )
        assert [item.id for item in page.data] == [
            "item_function_call",
            "item_function_call_output",
        ]

        retrieved = openai_client.conversations.items.retrieve(
            "item_function_call_output",
            conversation_id=conversation.id,
        )
        assert retrieved.call_id == call_id
        assert retrieved.output == "sunny"

    def test_duplicate_ids_in_one_batch_are_rejected_atomically(
        self,
        openai_client,
    ):
        conversation = openai_client.conversations.create()
        duplicate = {
            "id": "item_duplicate_in_batch",
            "type": "message",
            "role": "user",
            "content": "duplicate",
        }

        with pytest.raises(BadRequestError) as exc_info:
            openai_client.conversations.items.create(
                conversation.id,
                items=[duplicate, duplicate],
            )
        assert exc_info.value.status_code == 400, "duplicate ids in one batch must be rejected with 400"
        assert openai_client.conversations.items.list(conversation.id).data == [], "atomically rejected batch must not persist any items"

    def test_invalid_mixed_item_batch_is_rejected_atomically(self, openai_client):
        conversation = openai_client.conversations.create()

        with pytest.raises(BadRequestError) as exc_info:
            openai_client.conversations.items.create(
                conversation.id,
                items=[
                    {
                        "id": "item_valid_before_invalid",
                        "type": "message",
                        "role": "user",
                        "content": "valid",
                    },
                    {
                        "id": "item_invalid_in_batch",
                        "type": "unsupported_item_type",
                    },
                ],
            )
        assert exc_info.value.status_code == 400, "invalid mixed batch must be rejected with 400"
        assert openai_client.conversations.items.list(conversation.id).data == [], "atomically rejected batch must not persist any items"

    def test_item_cannot_be_accessed_through_another_conversation(
        self,
        openai_client,
    ):
        owner = openai_client.conversations.create(
            items=[
                {
                    "id": "item_parent_isolation",
                    "type": "message",
                    "role": "user",
                    "content": "private to its parent",
                }
            ],
        )
        other = openai_client.conversations.create()

        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.items.retrieve(
                "item_parent_isolation",
                conversation_id=other.id,
            )
        assert exc_info.value.status_code == 404, "item must not be retrievable through another conversation"

        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.items.delete(
                "item_parent_isolation",
                conversation_id=other.id,
            )
        assert exc_info.value.status_code == 404, "item must not be deletable through another conversation"

        item = openai_client.conversations.items.retrieve(
            "item_parent_isolation",
            conversation_id=owner.id,
        )
        assert item.content[0].text == "private to its parent", "item remains accessible through its real parent conversation"

    def test_descending_cursor_pagination_has_no_gaps_or_duplicates(
        self,
        openai_client,
    ):
        conversation = openai_client.conversations.create(
            items=_message_items("item_desc_page", 5),
        )

        seen = []
        after = None
        while True:
            page = openai_client.conversations.items.list(
                conversation.id,
                after=after,
                limit=2,
                order="desc",
            )
            seen.extend(item.id for item in page.data)
            if not page.has_more:
                break
            after = page.last_id

        assert seen == [f"item_desc_page_{index}" for index in range(4, -1, -1)]
        assert len(seen) == len(set(seen))

    def test_conversation_delete_is_not_repeatable(self, openai_client):
        conversation = openai_client.conversations.create()
        openai_client.conversations.delete(conversation.id)

        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.delete(conversation.id)
        assert exc_info.value.status_code == 404, "deleting an already-deleted conversation must return 404"

    def test_item_delete_updates_list_and_is_not_repeatable(self, openai_client):
        conversation = openai_client.conversations.create(
            metadata={"topic": "delete-item"},
            items=[
                {
                    "id": "item_delete_once",
                    "type": "message",
                    "role": "user",
                    "content": "delete me",
                },
                {
                    "id": "item_keep_after_delete",
                    "type": "message",
                    "role": "user",
                    "content": "keep me",
                },
            ],
        )

        conversation = openai_client.conversations.update(
            conversation.id, metadata={"topic": "committed-before-delete"},
        )

        updated = openai_client.conversations.items.delete(
            "item_delete_once",
            conversation_id=conversation.id,
        )
        assert updated.id == conversation.id
        assert updated.created_at == conversation.created_at
        assert updated.metadata == conversation.metadata

        page = openai_client.conversations.items.list(
            conversation.id,
            order="asc",
        )
        assert [item.id for item in page.data] == ["item_keep_after_delete"]

        with pytest.raises(NotFoundError) as exc_info:
            openai_client.conversations.items.delete(
                "item_delete_once",
                conversation_id=conversation.id,
            )
        assert exc_info.value.status_code == 404, "deleting an already-deleted item must return 404"

    def test_full_workflow(self, openai_client):
        conversation = openai_client.conversations.create(
            metadata={"topic": "workflow-test"},
        )
        assert conversation.id.startswith("conv_")

        updated = openai_client.conversations.update(
            conversation.id,
            metadata={"topic": "workflow-complete"},
        )
        assert updated.metadata["topic"] == "workflow-complete"
        assert updated.created_at == conversation.created_at

        deleted = openai_client.conversations.delete(conversation.id)
        assert deleted.deleted is True

        with pytest.raises(NotFoundError):
            openai_client.conversations.retrieve(conversation.id)


class TestConversationTenantIsolation:
    """Tenant isolation exercised through independently authenticated SDK clients."""

    def test_conversation_crud_is_tenant_scoped(self, tenant_clients):
        tenant_a, tenant_b = tenant_clients
        conversation = tenant_a.conversations.create(
            metadata={"owner": "tenant-a"},
        )

        with pytest.raises(NotFoundError) as exc_info:
            tenant_b.conversations.retrieve(conversation.id)
        assert exc_info.value.status_code == 404, "cross-tenant retrieve must return 404"

        with pytest.raises(NotFoundError) as exc_info:
            tenant_b.conversations.update(
                conversation.id,
                metadata={"owner": "tenant-b"},
            )
        assert exc_info.value.status_code == 404, "cross-tenant update must return 404"

        with pytest.raises(NotFoundError) as exc_info:
            tenant_b.conversations.delete(conversation.id)
        assert exc_info.value.status_code == 404, "cross-tenant delete must return 404"

        retrieved = tenant_a.conversations.retrieve(conversation.id)
        assert retrieved.metadata == {"owner": "tenant-a"}, "owner tenant must still read its own conversation after denied cross-tenant writes"

    def test_item_operations_are_tenant_scoped(self, tenant_clients):
        tenant_a, tenant_b = tenant_clients
        conversation = tenant_a.conversations.create(
            items=[
                {
                    "id": "item_tenant_private",
                    "type": "message",
                    "role": "user",
                    "content": "tenant-a secret",
                }
            ],
        )

        with pytest.raises(NotFoundError) as exc_info:
            tenant_b.conversations.items.list(conversation.id)
        assert exc_info.value.status_code == 404, "cross-tenant item list must return 404"

        with pytest.raises(NotFoundError) as exc_info:
            tenant_b.conversations.items.create(
                conversation.id,
                items=[
                    {
                        "type": "message",
                        "role": "user",
                        "content": "cross-tenant write",
                    }
                ],
            )
        assert exc_info.value.status_code == 404, "cross-tenant item write must return 404"

        with pytest.raises(NotFoundError) as exc_info:
            tenant_b.conversations.items.retrieve(
                "item_tenant_private",
                conversation_id=conversation.id,
            )
        assert exc_info.value.status_code == 404, "cross-tenant item retrieve must return 404"

        with pytest.raises(NotFoundError) as exc_info:
            tenant_b.conversations.items.delete(
                "item_tenant_private",
                conversation_id=conversation.id,
            )
        assert exc_info.value.status_code == 404, "cross-tenant item delete must return 404"

        page = tenant_a.conversations.items.list(conversation.id)
        assert [item.id for item in page.data] == ["item_tenant_private"], "owner tenant must still see only its own item after denied cross-tenant write"

    def test_same_item_id_is_isolated_between_tenants(self, tenant_clients):
        tenant_a, tenant_b = tenant_clients
        conversation_a = tenant_a.conversations.create(
            items=[
                {
                    "id": "item_shared_across_tenants",
                    "type": "message",
                    "role": "user",
                    "content": "tenant-a value",
                }
            ],
        )
        conversation_b = tenant_b.conversations.create(
            items=[
                {
                    "id": "item_shared_across_tenants",
                    "type": "message",
                    "role": "user",
                    "content": "tenant-b value",
                }
            ],
        )

        item_a = tenant_a.conversations.items.retrieve(
            "item_shared_across_tenants",
            conversation_id=conversation_a.id,
        )
        item_b = tenant_b.conversations.items.retrieve(
            "item_shared_across_tenants",
            conversation_id=conversation_b.id,
        )
        assert item_a.content[0].text == "tenant-a value", "shared item id must resolve to tenant-a's value"
        assert item_b.content[0].text == "tenant-b value", "shared item id must resolve to tenant-b's value"

    def test_denied_access_does_not_affect_callers_own_resources(
        self,
        tenant_clients,
    ):
        tenant_a, tenant_b = tenant_clients
        conversation_a = tenant_a.conversations.create()
        conversation_b = tenant_b.conversations.create(
            metadata={"owner": "tenant-b"},
        )

        with pytest.raises(NotFoundError) as exc_info:
            tenant_b.conversations.retrieve(conversation_a.id)
        assert exc_info.value.status_code == 404, "cross-tenant retrieve must return 404"

        retrieved = tenant_b.conversations.retrieve(conversation_b.id)
        assert retrieved.metadata == {"owner": "tenant-b"}, "denied cross-tenant access must not affect caller's own resource"

    def test_unknown_bearer_token_is_rejected(self, tenant_praxis_proxy):
        client = OpenAI(
            api_key="unknown-tenant-token",
            base_url=f"http://127.0.0.1:{tenant_praxis_proxy}/v1",
            max_retries=0,
            timeout=10.0,
        )

        with pytest.raises(AuthenticationError) as exc_info:
            client.conversations.create()
        assert exc_info.value.status_code == 401, "unknown bearer token must return 401"

    def test_tenant_header_cannot_override_authenticated_tenant(
        self,
        tenant_clients,
        tenant_praxis_proxy,
    ):
        tenant_a, _tenant_b = tenant_clients
        conversation = tenant_a.conversations.create()
        spoofing_client = OpenAI(
            api_key="tenant-b-token",
            base_url=f"http://127.0.0.1:{tenant_praxis_proxy}/v1",
            default_headers={"x-tenant-id": "tenant-a"},
            max_retries=0,
            timeout=10.0,
        )

        with pytest.raises(NotFoundError) as exc_info:
            spoofing_client.conversations.retrieve(conversation.id)
        assert exc_info.value.status_code == 404, "spoofed tenant header must not grant access and must return 404"

    # --------------------------------------------------------------------
    # PR1362 regression tests: nullable function_output normalization and
    # structured MCP failure round-trip on the shared inference fixture.
    # Configuration-update replay and append-back storage run at module
    # level against the parametrized conversation_backend lanes below.
    # --------------------------------------------------------------------

    def test_nullable_function_output_fields_are_omitted(self, openai_client):
        """name/namespace null on function_call_output normalize to omission, not 400."""
        # OpenAI accepts name/namespace as nullable on function_call_output.
        # Normalization must omit nulls rather than emit "name": null, which
        # the refreshed output contracts reject as a non-string.
        null_item = {
            "type": "function_call_output",
            "call_id": "call_nullable_sdk",
            "output": "sunny",
            "name": None,
            "namespace": None,
        }
        conversation = openai_client.conversations.create(items=[null_item])
        try:
            page = openai_client.conversations.items.list(conversation.id, order="asc")
            stored = page.data[0]
            wire = stored.model_dump(exclude_unset=True)
            # SDK defaults can serialize as null; fields_set tracks wire presence.
            assert "name" not in stored.model_fields_set
            assert "namespace" not in stored.model_fields_set
            assert wire["output"] == "sunny"
            assert wire["call_id"] == "call_nullable_sdk"
            # Nulls must be absent from the wire representation.
            assert "name" not in wire
            assert "namespace" not in wire

            retrieved = openai_client.conversations.items.retrieve(
                stored.id, conversation_id=conversation.id
            )
            rwire = retrieved.model_dump(exclude_unset=True)
            assert "name" not in retrieved.model_fields_set
            assert "namespace" not in retrieved.model_fields_set
            assert "name" not in rwire
            assert "namespace" not in rwire
        finally:
            openai_client.conversations.delete(conversation.id)



# ---------------------------------------------------------------------------
# Loopback conversation lanes: native Responses passthrough vs translated
# Chat Completions. Each lane captures the actual forwarded request so wire
# projections are asserted, never inferred from SDK responses alone.
# ---------------------------------------------------------------------------


@pytest.fixture(params=[False, True], ids=["native", "translated"])
def conversation_backend(request, tmp_path):
    """Capture inference requests without contacting a model or using credentials."""
    yield from _run_conversation_proxy(tmp_path, request.param)


def _run_conversation_proxy(tmp_path, translated, extra_request_filters=()):
    """Run the loopback conversation proxy and yield the SDK client.

    Yields ``(client, captured, output, translated)``. ``extra_request_filters``
    are inserted after ``openai_responses_rehydrate``, so they edit the live
    request body after the rehydrated state snapshot was taken.
    """
    captured = []
    output = []

    class Backend(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            if self.headers.get("Transfer-Encoding") == "chunked":
                chunks = []
                while size := int(self.rfile.readline().strip(), 16):
                    chunks.append(self.rfile.read(size))
                    self.rfile.read(2)
                self.rfile.readline()
                data = b"".join(chunks)
            else:
                data = self.rfile.read(int(self.headers["Content-Length"]))
            body = json.loads(data)
            captured.append((self.path, body))
            if translated:
                response = {
                    "id": "chatcmpl_regression",
                    "object": "chat.completion",
                    "created": 1000,
                    "model": "test-model",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "done",
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                }
            else:
                response = {
                    "id": f"resp_regression_{len(captured)}",
                    "object": "response",
                    "created_at": 1000,
                    "model": "test-model",
                    "status": "completed",
                    "output": output
                    or [
                        {
                            "id": f"msg_regression_{len(captured)}",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "done",
                                    "annotations": [],
                                }
                            ],
                        }
                    ],
                }
            data = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    backend = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Backend)
    thread = threading.Thread(target=backend.serve_forever, daemon=True)
    thread.start()
    reserved_ports = _ReservedPorts(2)
    port, readiness_port = reserved_ports.ports
    conversations, store = _chunked_response_store_filters(
        str(tmp_path / "store.db"), port
    )
    filters = [
        {"filter": "state_owner", "mode": "trusted_owner", "header": OWNER_HEADER},
        {"filter": "ai_operation"},
        conversations,
        {"filter": "openai_responses_request"},
        store,
        {"filter": "openai_responses_rehydrate"},
        *extra_request_filters,
    ]
    if translated:
        filters.extend(
            [
                {"filter": "openai_responses_to_chat_completions"},
                {
                    "filter": "path_rewrite",
                    "replace": {
                        "pattern": "^/v1/responses/?$",
                        "replacement": "/v1/chat/completions",
                    },
                },
            ]
        )
    else:
        filters.append({"filter": "openai_responses_proxy"})
    filters.extend(
        [
            {
                "filter": "router",
                "routes": [{"path_prefix": "/", "cluster": "backend"}],
            },
            {
                "filter": "load_balancer",
                "clusters": [
                    {
                        "name": "backend",
                        "endpoints": [f"127.0.0.1:{backend.server_port}"],
                    }
                ],
            },
        ]
    )
    config = tmp_path / "proxy.json"
    config.write_text(
        json.dumps(
            {
                "listeners": [
                    {
                        "name": "test",
                        "address": f"127.0.0.1:{port}",
                        "filter_chains": ["test"],
                    }
                ],
                "filter_chains": [{"name": "test", "filters": filters}],
                "insecure_options": {"allow_private_endpoints": True},
            }
        )
    )
    reserved_ports.release()
    process = subprocess.Popen(
        [_find_binary(), "-c", str(config)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        env=_proxy_env(readiness_port),
    )
    try:
        _wait_for_proxy(port, process)
        _wait_for_store_ready(readiness_port, process)
        with OpenAI(
            api_key="not-needed",
            base_url=f"http://127.0.0.1:{port}/v1",
            default_headers={OWNER_HEADER: _owner_assertion("alice")},
            max_retries=0,
            timeout=10,
        ) as client:
            yield client, captured, output, translated
    finally:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        backend.shutdown()
        backend.server_close()
        thread.join(timeout=5)


def test_configuration_update_controls_subsequent_inference(conversation_backend):
    """configuration_update reasoning controls later turns on both lanes."""
    client, captured, _, translated = conversation_backend
    conversation = client.conversations.create(
        items=[
            {
                "type": "configuration_update",
                "reasoning": {"effort": "low"},
            }
        ]
    )
    client.conversations.items.create(
        conversation.id,
        items=[
            {
                "type": "configuration_update",
                "reasoning": {"effort": "high"},
            }
        ],
    )
    for reasoning, expected in [
        (None, "high"),
        ({"effort": "medium"}, "medium"),
        ({"effort": None}, None),
        ({}, "high"),
        (None, "high"),
    ]:
        kwargs = {} if reasoning is None else {"reasoning": reasoning}
        response = client.responses.create(
            model="test-model",
            conversation=conversation.id,
            input="hello",
            **kwargs,
        )
        assert (
            response.status == "completed"
        ), "replayed configuration must not fail inference"
        path, body = captured[-1]
        assert path == (
            "/v1/chat/completions" if translated else "/v1/responses"
        ), "the lane's upstream API must receive the turn"
        effort = (
            body.get("reasoning_effort")
            if translated
            else body.get("reasoning", {}).get("effort")
        )
        assert (
            effort == expected
        ), f"forwarded reasoning effort must be {expected}, got {effort}"
        if reasoning == {"effort": None} and not translated:
            # The effort lookup alone cannot distinguish a forwarded explicit
            # null from a dropped reasoning object, so pin the native body.
            assert "reasoning" in body, (
                "explicit null effort must keep the reasoning object"
            )
            assert body["reasoning"]["effort"] is None, (
                "explicit null effort must be forwarded as null, not dropped"
            )
        assert "configuration_update" not in json.dumps(
            body.get("messages" if translated else "input")
        ), "configuration_update must be consumed, not forwarded as history"
    assert len(captured) == 5, "each of the five turns must reach the backend once"


def test_rehydration_preserves_unrelated_parameter_order(conversation_backend):
    """Moving input into history must not reorder the remaining parameters."""
    client, captured, _, translated = conversation_backend
    if translated:
        pytest.skip("Parameter order applies to native Responses forwarding")
    conversation = client.conversations.create(
        items=[{"type": "configuration_update", "reasoning": {"effort": "low"}}]
    )
    sent = []

    def capture_request(request):
        sent.append(json.loads(request.content))

    with httpx.Client(event_hooks={"request": [capture_request]}) as transport:
        response = client.with_options(http_client=transport).responses.create(
            model="test-model", conversation=conversation.id,
            input=[{"role": "user", "content": "hello"}],
            metadata={"z": "last", "a": "first"}, store=False,
            extra_body={"extra": {"z": 1, "a": 2}},
        )
    assert response.status == "completed"
    assert len(sent) == len(captured) == 1
    before, (_, after) = sent[0], captured[0]
    retained = set(before) - {"input", "conversation", "reasoning"}
    assert [key for key in before if key in retained] == [
        key for key in after if key in retained
    ]
    assert after["reasoning"] == {"effort": "low"}
    assert list(after["metadata"]) == ["z", "a"]
    assert list(after["extra"]) == ["z", "a"]


@pytest.fixture(params=["/reasoning", "/reasoning/effort"], ids=["member", "effort"])
def conversation_backend_reasoning_strip(request, tmp_path):
    """Native-lane proxy with a post-rehydrate filter removing reasoning."""
    removed = request.param
    yield from (
        (client, captured, output, translated, removed)
        for client, captured, output, translated in _run_conversation_proxy(
            tmp_path, False, [{"filter": "json_body", "request_remove": [removed]}]
        )
    )


def test_later_reasoning_removal_stands(conversation_backend_reasoning_strip):
    """A post-rehydrate filter's reasoning removal must stand on the native lane.

    The stored configuration default may fill only what the request itself
    omitted; it must not resurrect reasoning, or an effort, that a later
    filter removed after the rehydrated state snapshot was taken.
    """
    client, captured, _, _, removed = conversation_backend_reasoning_strip
    conversation = client.conversations.create(
        items=[{"type": "configuration_update", "reasoning": {"effort": "high"}}]
    )
    response = client.responses.create(
        model="test-model",
        conversation=conversation.id,
        input="hello",
        reasoning={"effort": "medium", "summary": "auto"},
    )
    assert response.status == "completed", "a stripped reasoning field must not fail inference"
    path, body = captured[-1]
    assert path == "/v1/responses", "the native lane's upstream API must receive the turn"
    if removed == "/reasoning":
        assert "reasoning" not in body, (
            "a later filter's removal of the reasoning member must stand; "
            "neither the client's nor the stored effort may reappear"
        )
    else:
        assert body.get("reasoning") == {"summary": "auto"}, (
            "a later filter's removal of the effort must stand; "
            "neither the client's nor the stored effort may reappear"
        )


@pytest.mark.parametrize(
    "fields",
    [
        {"name": None},
        {"namespace": None},
        {"name": None, "namespace": None},
        {"call_id": None},
        {"call_id": None, "name": None, "namespace": None},
    ],
)
def test_nullable_function_output_fields(conversation_backend, fields):
    """Null optional fields on items.create round-trip as omissions on both lanes."""
    client, _, _, _ = conversation_backend
    conversation = client.conversations.create()
    created = client.conversations.items.create(
        conversation.id,
        items=[
            {
                "type": "function_call_output",
                "call_id": "call_nullable",
                "output": "done",
                **fields,
            }
        ],
    )
    item = created.data[0]
    assert item.type == "function_call_output"
    assert item.call_id == fields.get("call_id", "call_nullable")
    assert item.output == "done"
    retrieved = client.conversations.items.retrieve(
        item.id, conversation_id=conversation.id
    )
    listed = client.conversations.items.list(conversation.id).data[0]
    for value in [item, retrieved, listed]:
        wire = value.model_dump(exclude_unset=True)
        for field in fields:
            assert field not in value.model_fields_set, (
                f"{field} must stay unset after null normalization"
            )
            assert field not in wire, (
                f"null {field} must be omitted from the wire, not serialized as null"
            )


def test_orphan_function_call_output_survives_repeated_chat_turns(conversation_backend):
    """Orphan function_call_output items must not wedge either lane.

    A stored function_call_output whose call_id is missing or explicitly null
    has no tool call to attach to. The translated lane must lower it to user
    text instead of failing the request, keep linked outputs as tool messages
    with their real IDs, and retain the stored item itself across repeated
    turns. The native lane verifies passthrough only: the loopback backend
    accepts anything, so it is not evidence that a real provider accepts
    orphan outputs.
    """
    client, captured, _, translated = conversation_backend
    conversation = client.conversations.create(
        items=[
            {
                "type": "function_call_output",
                "call_id": None,
                "output": "orphan null result",
            },
            {
                "type": "function_call_output",
                "output": "orphan missing result",
            },
            {
                "type": "function_call",
                "call_id": "call_linked",
                "name": "lookup",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_linked",
                "output": "linked result",
            },
        ]
    )
    first = client.responses.create(
        model="test-model", conversation=conversation.id, input="first turn"
    )
    second = client.responses.create(
        model="test-model", conversation=conversation.id, input="second turn"
    )
    assert first.status == "completed", "orphan outputs must not fail the first turn"
    assert second.status == "completed", "replayed orphan outputs must not fail a later turn"
    assert len(captured) == 2, "each turn must reach the backend exactly once"
    for (path, body), turn_input in zip(captured, ["first turn", "second turn"]):
        if translated:
            assert path == "/v1/chat/completions", "translated lane must forward Chat Completions"
            messages = body["messages"]
            tool_messages = [m for m in messages if m.get("role") == "tool"]
            assert all(
                m.get("tool_call_id") == "call_linked" for m in tool_messages
            ), "orphan outputs must never be forwarded as tool messages"
            user_texts = [
                m["content"]
                for m in messages
                if m.get("role") == "user" and isinstance(m.get("content"), str)
            ]
            assert "orphan null result" in user_texts, (
                "an explicitly null call_id must lower to user text"
            )
            assert "orphan missing result" in user_texts, (
                "a missing call_id must lower to user text"
            )
            assert turn_input in user_texts, "the turn input must still be forwarded"
            assert any(
                m.get("role") == "assistant"
                and any(
                    tc.get("id") == "call_linked" for tc in m.get("tool_calls", [])
                )
                for m in messages
            ), "the linked function call must stay an assistant tool_call"
            assert any(
                m.get("tool_call_id") == "call_linked" and m.get("content") == "linked result"
                for m in tool_messages
            ), "the linked output must stay a tool message with its real ID"
        else:
            assert path == "/v1/responses", "native lane must forward Responses"
            input_items = body["input"]
            orphan_passthrough = [
                i
                for i in input_items
                if i.get("type") == "function_call_output" and i.get("call_id") is None
            ]
            assert len(orphan_passthrough) == 2, (
                "native passthrough must retain stored orphan items as-is"
            )
    listed = client.conversations.items.list(conversation.id, order="asc").data
    orphan_items = [
        i
        for i in listed
        if i.type == "function_call_output" and "call_id" not in i.model_fields_set
    ]
    assert {item.output for item in orphan_items} == {
        "orphan null result",
        "orphan missing result",
    }, "stored orphan items must survive two responses in their normalized stored shape"


def test_orphan_output_between_call_and_linked_output_stays_after_tool_result(conversation_backend):
    """An orphan output between a call and its linked output must not break adjacency.

    Chat Completions backends reject a request where a message sits between
    an assistant tool_calls message and the tool messages answering its call
    IDs. Stored history can legally interleave an orphan function_call_output
    between the function_call and its linked output, so the translated lane
    must keep the tool answer adjacent to its call and lower the orphan
    after it. The native lane forwards the stored order untouched.
    """
    client, captured, _, translated = conversation_backend
    conversation = client.conversations.create(
        items=[
            {
                "type": "function_call",
                "call_id": "call_interleave",
                "name": "lookup",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "output": "orphan interlude result",
            },
            {
                "type": "function_call_output",
                "call_id": "call_interleave",
                "output": "linked result",
            },
        ]
    )
    response = client.responses.create(
        model="test-model", conversation=conversation.id, input="next turn"
    )
    assert response.status == "completed", "the interleaved orphan must not fail the turn"
    assert len(captured) == 1, "the turn must reach the backend exactly once"
    path, body = captured[0]
    if translated:
        assert path == "/v1/chat/completions", "translated lane must forward Chat Completions"
        sequence = [
            (m["role"], m.get("tool_call_id"), m.get("content"))
            for m in body["messages"]
        ]
        assert sequence == [
            ("assistant", None, None),
            ("tool", "call_interleave", "linked result"),
            ("user", None, "orphan interlude result"),
            ("user", None, "next turn"),
        ], "the tool answer must stay adjacent to its call, with the orphan lowered after it"
    else:
        assert path == "/v1/responses", "native lane must forward Responses"
        input_items = body["input"]
        assert [i["type"] for i in input_items if isinstance(i, dict)] == [
            "function_call",
            "function_call_output",
            "function_call_output",
            "message",
        ], "native passthrough must keep the stored item order, then the turn input"
        assert input_items[1].get("call_id") is None, "the orphan item must pass through without a call_id"
        assert input_items[2]["call_id"] == "call_interleave", "the linked output must keep its call_id"
        turn_item = input_items[3]
        assert turn_item.get("role") == "user", "the turn input must stay a user message"
        content = turn_item["content"]
        if isinstance(content, list):
            turn_text = "".join(
                part["text"]
                for part in content
                if isinstance(part, dict) and part.get("type") == "input_text"
            )
        else:
            turn_text = content
        assert turn_text == "next turn", "the turn input must still be forwarded"


def test_linked_output_after_a_later_call_block_stays_with_its_call(conversation_backend):
    """An answer trailing a later call block must still follow its own call.

    Stored history can interleave call blocks and answers across items: a
    function_call, an orphan output, a second function_call, then the linked
    outputs for both calls in stored order. The translated lane must keep
    each tool answer adjacent to the assistant message that asked for it,
    even when the answer trails a later call block; the native lane forwards
    the stored order untouched.
    """
    client, captured, _, translated = conversation_backend
    conversation = client.conversations.create(
        items=[
            {
                "type": "function_call",
                "call_id": "call_first",
                "name": "lookup",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "output": "orphan interlude result",
            },
            {
                "type": "function_call",
                "call_id": "call_second",
                "name": "search",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_first",
                "output": "first result",
            },
            {
                "type": "function_call_output",
                "call_id": "call_second",
                "output": "second result",
            },
        ]
    )
    response = client.responses.create(
        model="test-model", conversation=conversation.id, input="next turn"
    )
    assert response.status == "completed", "the trailing answer must not fail the turn"
    assert len(captured) == 1, "the turn must reach the backend exactly once"
    path, body = captured[0]
    if translated:
        assert path == "/v1/chat/completions", "translated lane must forward Chat Completions"
        sequence = [
            (m["role"], m.get("tool_call_id"), m.get("content"))
            for m in body["messages"]
        ]
        assert sequence == [
            ("assistant", None, None),
            ("tool", "call_first", "first result"),
            ("user", None, "orphan interlude result"),
            ("assistant", None, None),
            ("tool", "call_second", "second result"),
            ("user", None, "next turn"),
        ], "each tool answer must directly follow the assistant message that asked for it"
        call_ids = [
            call["id"]
            for m in body["messages"]
            if m["role"] == "assistant"
            for call in m.get("tool_calls", [])
        ]
        assert call_ids == ["call_first", "call_second"], "the call blocks must keep their order"
    else:
        assert path == "/v1/responses", "native lane must forward Responses"
        input_items = body["input"]
        assert [i["type"] for i in input_items if isinstance(i, dict)] == [
            "function_call",
            "function_call_output",
            "function_call",
            "function_call_output",
            "function_call_output",
            "message",
        ], "native passthrough must keep the stored item order, then the turn input"
        assert input_items[1].get("call_id") is None, "the orphan item must pass through without a call_id"
        assert input_items[3]["call_id"] == "call_first", "the first linked output must keep its call_id"
        assert input_items[4]["call_id"] == "call_second", "the second linked output must keep its call_id"


def test_large_parallel_tool_call_history_translates_in_order(conversation_backend):
    """A 1000-call parallel tool history must translate with every answer adjacent.

    The calls are stored as one block of k adjacent function_call items and
    the answers in reverse call order, so the translated lane must batch the
    calls into a single assistant message and reorder all k tool answers
    directly behind it in tool_calls order. This canonical parallel shape is
    the worst case for the per-answer scan that used to run per translated
    request, so it also covers the linear answer-pull planning end to end.
    The native lane verifies passthrough only.
    """
    client, captured, _, translated = conversation_backend
    k = 1000
    # conversations.items.create accepts at most 20 items per request.
    chunk = 20
    call_items = [
        {
            "type": "function_call",
            "call_id": f"call_{i}",
            "name": "lookup",
            "arguments": "{}",
        }
        for i in range(k)
    ]
    output_items = [
        {
            "type": "function_call_output",
            "call_id": f"call_{i}",
            "output": f"result_{i}",
        }
        for i in reversed(range(k))
    ]
    conversation = client.conversations.create()
    for start in range(0, k, chunk):
        client.conversations.items.create(
            conversation.id, items=call_items[start:start + chunk]
        )
    for start in range(0, k, chunk):
        client.conversations.items.create(
            conversation.id, items=output_items[start:start + chunk]
        )

    response = client.responses.create(
        model="test-model", conversation=conversation.id, input="final turn"
    )
    assert response.status == "completed", "a large tool history must not fail either lane"
    assert len(captured) == 1, "the turn must reach the backend exactly once"
    path, body = captured[0]
    if translated:
        assert path == "/v1/chat/completions", "translated lane must forward Chat Completions"
        messages = body["messages"]
        block_index = next(
            i
            for i, m in enumerate(messages)
            if m.get("role") == "assistant" and m.get("tool_calls")
        )
        tool_calls = messages[block_index]["tool_calls"]
        assert len(tool_calls) == k, "adjacent calls must batch into one assistant message"
        assert [call["id"] for call in tool_calls] == [
            f"call_{i}" for i in range(k)
        ], "tool_calls must keep call order"
        trailing = messages[block_index + 1 : block_index + 1 + k]
        assert all(m.get("role") == "tool" for m in trailing), (
            "nothing may sit between the block and its answers"
        )
        assert [m["tool_call_id"] for m in trailing] == [
            f"call_{i}" for i in range(k)
        ], "every answer must sit adjacent to its block in call order"
        assert messages[block_index + 1 + k]["content"] == "final turn", (
            "the turn input follows the repaired history"
        )
    else:
        assert path == "/v1/responses", "native lane must forward Responses"
        calls = [i for i in body["input"] if i.get("type") == "function_call"]
        outputs = [
            i for i in body["input"] if i.get("type") == "function_call_output"
        ]
        assert len(calls) == k and len(outputs) == k, (
            "native passthrough must retain every stored item"
        )


def test_structured_mcp_failure_append_back(conversation_backend):
    """Failed native MCP items round-trip into stored conversation history."""
    client, _, output, translated = conversation_backend
    if translated:
        pytest.skip("Chat Completions cannot emit native MCP failure items")
    # Controlled native-provider evidence isolates append-back schema validation.
    output.append(
        {
            "id": "mcp_failure_regression",
            "type": "mcp_call",
            "name": "weather",
            "server_label": "weather",
            "arguments": "{}",
            "status": "failed",
            "error": {
                "type": "mcp_tool_execution_error",
                "content": "controlled tool failure",
            },
        }
    )
    conversation = client.conversations.create()
    response = client.responses.create(
        model="test-model", conversation=conversation.id, input="weather?"
    )
    assert response.status == "completed", "a failed MCP item must not fail the response"
    failure = next(item for item in response.output if item.type == "mcp_call")
    failure_error = (
        failure.error if isinstance(failure.error, dict) else failure.error.model_dump()
    )
    assert (
        failure_error["type"] == "mcp_tool_execution_error"
    ), "the structured error type must survive the SDK boundary"
    page = client.conversations.items.list(conversation.id, order="asc")
    stored = next(item for item in page.data if item.type == "mcp_call")
    assert stored.id == failure.id, "append-back must retain the provider item ID"
    stored_error = (
        stored.error if isinstance(stored.error, dict) else stored.error.model_dump()
    )
    assert (
        stored_error == failure_error
    ), "append-back must retain the structured error verbatim"


def test_completed_response_stores_original_request_input(conversation_backend):
    """#1618: the original request input round-trips into stored history.

    Managed state init moves ``input`` out of ``request_body`` and the store/
    append-back path reconstructs it from the shared snapshot. A completed
    response must therefore persist the original user input as a conversation
    item, exercising the shared input path end-to-end through the OpenAI client.
    """
    client, _, _output, _translated = conversation_backend
    conversation = client.conversations.create()
    response = client.responses.create(
        model="test-model", conversation=conversation.id, input="remember this exact input"
    )
    assert response.status == "completed"

    page = client.conversations.items.list(conversation.id, order="asc")
    texts = []
    for item in page.data:
        if getattr(item, "role", None) != "user":
            continue
        for part in item.content or []:
            text = part.text if hasattr(part, "text") else part.get("text") if isinstance(part, dict) else None
            if text:
                texts.append(text)
    assert any("remember this exact input" in text for text in texts), (
        "the original request input must be stored after #1618 moves it out of request_body"
    )


class _CapturingResponsesBackend(_ChunkedResponsesBackend):
    """Responses backend that records forwarded request bodies for assertions."""

    def do_POST(self) -> None:  # noqa: N802
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            chunks = []
            while True:
                size = int(self.rfile.readline().split(b";", 1)[0].strip(), 16)
                if size == 0:
                    while self.rfile.readline().strip():
                        pass
                    break
                chunks.append(self.rfile.read(size))
                self.rfile.read(2)
            body = b"".join(chunks)
        else:
            body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append(json.loads(body))
        response = json.loads(self.response_body)
        response["id"] = f"resp_capture_{len(self.server.requests)}"
        response["output"] = self.server.output
        encoded = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def _framing_name(chunked: bool) -> str:
    """Return the RFC 9112 framing label used in assertion messages."""
    return "chunked" if chunked else "content-length"


@pytest.mark.parametrize("chunked", [False, True])
def test_capturing_backend_records_both_request_framings(chunked):
    """The capturing backend decodes both HTTP/1.1 request body framings.

    Praxis forwards upstream bodies with chunked transfer coding (RFC 9112
    section 7.1, Transfer-Encoding) while SDK clients also issue
    Content-Length framed bodies (RFC 9112 section 6.3, Message Body
    Length). The test backend must decode either framing so captured
    request bodies stay comparable.
    https://datatracker.ietf.org/doc/html/rfc9112
    """
    backend = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), _CapturingResponsesBackend
    )
    backend.requests = []
    backend.output = []
    thread = threading.Thread(target=backend.serve_forever, daemon=True)
    thread.start()
    payload = {"model": "gpt-4.1", "input": "hello"}
    encoded = json.dumps(payload).encode()
    try:
        content = iter([encoded[:10], encoded[10:]]) if chunked else encoded
        response = httpx.post(
            f"http://127.0.0.1:{backend.server_port}/v1/responses",
            content=content,
            timeout=5.0,
        )
        assert (
            response.status_code == 200
        ), f"{_framing_name(chunked)} request must be served"
        assert backend.requests == [payload], (
            f"{_framing_name(chunked)} request body must be captured intact"
        )
    finally:
        backend.shutdown()
        backend.server_close()
        thread.join(timeout=5)


@pytest.fixture
def ttl_proxy_client():
    """Start a proxy with short TTL for testing automatic purge (function-scoped to isolate)."""
    with tempfile.TemporaryDirectory() as db_dir:
        reserved_ports = _ReservedPorts(2)
        port, readiness_port = reserved_ports.ports
        db_path = os.path.join(db_dir, "ttl_test.db")

        # Build config with short TTL: 2s retention, 1s sweep interval
        conversations_filter = _conversations_filter(
            f"ttl_{port}", db_path, ttl="2s", sweep_interval="1s"
        )
        config = {
            "listeners": [
                {
                    "name": "ttl-test",
                    "address": f"127.0.0.1:{port}",
                    "filter_chains": ["ttl-pipeline"],
                }
            ],
            "filter_chains": [
                {
                    "name": "ttl-pipeline",
                    "filters": [
                        {
                            "filter": "state_owner",
                            "mode": "trusted_owner",
                            "header": OWNER_HEADER,
                        },
                        {"filter": "ai_operation"},
                        conversations_filter,
                    ],
                }
            ],
        }
        fd, config_path = tempfile.mkstemp(suffix=".yaml")
        with os.fdopen(fd, "w") as f:
            json.dump(config, f)

        binary = _find_binary()
        reserved_ports.release()
        proc = subprocess.Popen(
            [binary, "-c", config_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=_proxy_env(readiness_port),
        )
        try:
            _wait_for_proxy(port, proc)
            _wait_for_store_ready(readiness_port, proc)
            yield OpenAI(
                api_key="not-needed",
                base_url=f"http://127.0.0.1:{port}/v1",
                default_headers={OWNER_HEADER: _owner_assertion("ttl_test")},
                max_retries=0,
                timeout=10.0,
            )
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if proc.stderr:
                proc.stderr.close()
            os.unlink(config_path)


def test_ttl_purges_conversation_after_expiration(ttl_proxy_client):
    """TTL reaper purges conversations older than configured retention period.

    The reaper runs in the real binary (launched via subprocess), sweeping
    records whose created_at exceeds the configured ttl. Activity does NOT
    extend retention; ttl is measured from creation time only.
    """
    conversation = ttl_proxy_client.conversations.create(
        metadata={"test": "ttl_purge"}
    )
    assert conversation.id.startswith("conv_"), "conversation must be created"

    # Verify the conversation exists immediately after creation
    retrieved = ttl_proxy_client.conversations.retrieve(conversation.id)
    assert retrieved.id == conversation.id, "conversation must be retrievable immediately"

    # Wait for ttl (2s) + sweep_interval (1s) + margin (3s) = 6s total
    # This ensures at least one full sweep cycle completes after expiration
    time.sleep(6)

    # Conversation should now be purged
    with pytest.raises(NotFoundError) as exc_info:
        ttl_proxy_client.conversations.retrieve(conversation.id)
    assert exc_info.value.status_code == 404, "expired conversation must be purged and return 404"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"] + sys.argv[1:]))


@pytest.fixture(scope="module")
def rate_limited_conversation_clients(request):
    with tempfile.TemporaryDirectory() as db_dir:
        reserved_ports = _ReservedPorts(3)
        port, control_port, readiness_port = reserved_ports.ports
        path = _write_config(port, os.path.join(db_dir, "rate_limited.db"))
        with open(path) as config_file:
            config = json.load(config_file)
        control_chain = json.loads(json.dumps(config["filter_chains"][0]))
        control_chain["name"] = "control"
        rate_limit = {"mode": "global", "rate": getattr(request, "param", 0.000001), "burst": 1}
        # The recovery test uses explicit Core scope. The contract matrix
        # exercises older configurations that omit it.
        if hasattr(request, "param"):
            rate_limit["scope"] = "local"
        config["filter_chains"][0]["filters"][-1]["rate_limit"] = rate_limit
        config["filter_chains"].append(control_chain)
        config["listeners"].append({
            "name": "control", "address": f"127.0.0.1:{control_port}",
            "filter_chains": ["control"],
        })
        with open(path, "w") as config_file:
            json.dump(config, config_file)
        reserved_ports.release()
        proc = subprocess.Popen(
            [_find_binary(), "-c", path], stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, text=True, env=_proxy_env(readiness_port),
        )
        clients = [OpenAI(api_key="not-needed", base_url=f"http://127.0.0.1:{p}/v1",
                          default_headers={OWNER_HEADER: _owner_assertion("alice")},
                          max_retries=0, timeout=10.0) for p in (port, control_port)]
        try:
            _wait_for_proxy(port, proc)
            _wait_for_store_ready(readiness_port, proc)
            limited, control = clients
            conversation = limited.conversations.create(metadata={"original": "yes"}, items=[{
                "type": "message", "role": "user", "content": "keep this item",
            }])
            item = control.conversations.items.list(conversation.id).data[0]
            yield limited, control, conversation.id, item.id
        finally:
            for client in clients:
                client.close()
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            os.unlink(path)


@pytest.mark.parametrize("operation", [
    "create", "retrieve", "update", "delete", "create_items", "list_items", "retrieve_item", "delete_item",
])
def test_conversations_rate_limit_contract(rate_limited_conversation_clients, operation):
    limited, control, conversation_id, item_id = rate_limited_conversation_clients
    actions = {
        "create": limited.conversations.create,
        "retrieve": lambda: limited.conversations.retrieve(conversation_id),
        "update": lambda: limited.conversations.update(conversation_id, metadata={"changed": "yes"}),
        "delete": lambda: limited.conversations.delete(conversation_id),
        "create_items": lambda: limited.conversations.items.create(conversation_id, items=[{
            "type": "message", "role": "user", "content": "should not be added",
        }]),
        "list_items": lambda: limited.conversations.items.list(conversation_id),
        "retrieve_item": lambda: limited.conversations.items.retrieve(item_id, conversation_id=conversation_id),
        "delete_item": lambda: limited.conversations.items.delete(item_id, conversation_id=conversation_id),
    }
    with pytest.raises(openai.RateLimitError) as raised:
        actions[operation]()
    response = raised.value.response
    assert response.status_code == 429, f"{operation}: exhausted admission must return 429"
    assert response.headers["content-type"].startswith("application/json"), f"{operation}: errors must be JSON"
    assert int(response.headers["retry-after"]) >= 1, f"{operation}: Retry-After must be positive seconds"
    error = response.json()["error"]
    assert error["type"] == "rate_limit_error", f"{operation}: expected admission error category"
    assert error["code"] == "rate_limit_exceeded", f"{operation}: expected admission error code"
    assert error["param"] is None, f"{operation}: admission is independent of a request parameter"
    assert isinstance(error["message"], str), f"{operation}: error message must be a string"
    assert error["message"], f"{operation}: error message must be nonempty"
    assert control.conversations.retrieve(conversation_id).metadata == {"original": "yes"}, f"{operation}: denied requests must preserve metadata"
    assert [item.id for item in control.conversations.items.list(conversation_id).data] == [item_id], f"{operation}: denied requests must preserve items"


@pytest.mark.parametrize("rate_limited_conversation_clients", [1], indirect=True)
def test_conversations_rate_limit_recovers_after_retry_delay(rate_limited_conversation_clients):
    limited, _, conversation_id, _ = rate_limited_conversation_clients
    for _ in range(10):
        try:
            limited.conversations.retrieve(conversation_id)
        except openai.RateLimitError as error:
            retry_after = int(error.response.headers["retry-after"])
            break
    else:
        pytest.fail("could not establish exhaustion before testing recovery")
    assert retry_after == 1, "a one-request-per-second bucket must advertise a one-second retry"
    time.sleep(retry_after + 0.05)
    assert limited.conversations.retrieve(conversation_id).id == conversation_id, "admission must recover after Retry-After"


@pytest.fixture(params=[False, True], ids=["native", "translated"])
def conversation_backend_doc_extract(request, tmp_path):
    """Both inference lanes with document extraction after rehydration."""
    yield from _run_conversation_proxy(
        tmp_path, request.param, [{"filter": "openai_doc_extract", "allow_pre_security_callout": True}]
    )


def test_object_input_document_extraction_preserves_original_snapshot(
    conversation_backend_doc_extract,
):
    """Object input is extracted for inference while original input is persisted."""
    import base64

    client, captured, _, translated = conversation_backend_doc_extract
    conversation = client.conversations.create()
    original = {
        "role": "user",
        "content": [{
            "type": "input_file",
            "filename": "notes.txt",
            "file_data": "data:text/plain;base64," + base64.b64encode(b"document content").decode(),
        }],
    }
    response = client.responses.create(
        model="test-model",
        conversation=conversation.id,
        extra_body={"input": original},
    )
    assert response.status == "completed", "object document input must complete"
    _, forwarded = captured[-1]
    messages = forwarded["messages" if translated else "input"]
    assert "document content" in json.dumps(messages), "backend must receive extracted text"
    assert "file_data" not in json.dumps(messages), "backend must not receive the original file"
    page = client.conversations.items.list(conversation.id, order="asc")
    users = [item.model_dump() for item in page.data if getattr(item, "role", None) == "user"]
    assert original["content"][0]["file_data"] in json.dumps(users), (
        "the original file input must survive extraction in the client snapshot"
    )


def _assert_conversation_error(response, status):
    assert response.status_code == status
    assert response.headers["content-type"].startswith("application/json")
    error = response.json()["error"]
    assert isinstance(error["message"], str) and error["message"]
    assert error["type"] == ("server_error" if status == 500 else "invalid_request_error")
    for field in ("param", "code"):
        assert field in error and (error[field] is None or isinstance(error[field], str))
    assert "retry-after" not in response.headers
    assert "injected private database failure" not in response.text


@pytest.mark.parametrize("operation", [
    "retrieve", "update", "delete", "create_items", "list_items", "retrieve_item", "delete_item",
])
def test_conversations_not_found_contract_preserves_owner(openai_client, other_owner_client, operation):
    conversation = openai_client.conversations.create(metadata={"keep": "original"}, items=[{
        "type": "message", "role": "user", "content": "private item",
    }])
    item = openai_client.conversations.items.list(conversation.id).data[0]
    actions = {
        "retrieve": lambda cid: other_owner_client.conversations.retrieve(cid),
        "update": lambda cid: other_owner_client.conversations.update(cid, metadata={"changed": "yes"}),
        "delete": lambda cid: other_owner_client.conversations.delete(cid),
        "create_items": lambda cid: other_owner_client.conversations.items.create(cid, items=[]),
        "list_items": lambda cid: other_owner_client.conversations.items.list(cid),
        "retrieve_item": lambda cid: other_owner_client.conversations.items.retrieve(item.id, conversation_id=cid),
        "delete_item": lambda cid: other_owner_client.conversations.items.delete(item.id, conversation_id=cid),
    }
    for cid in (conversation.id, "conv_absent"):
        with pytest.raises(NotFoundError) as raised:
            actions[operation](cid)
        _assert_conversation_error(raised.value.response, 404)
        assert "private item" not in raised.value.response.text
        assert "original" not in raised.value.response.text
    assert openai_client.conversations.retrieve(conversation.id).metadata == {"keep": "original"}
    assert [row.id for row in openai_client.conversations.items.list(conversation.id).data] == [item.id]


@pytest.mark.parametrize("operation", ["create", "update", "create_items", "list_items", "delete_item"])
def test_conversations_bad_request_contract_preserves_state(openai_client, operation):
    conversation = openai_client.conversations.create(metadata={"keep": "original"})
    actions = {
        "create": lambda: openai_client.conversations.create(metadata="invalid"),
        "update": lambda: openai_client.conversations.update(conversation.id, metadata="invalid"),
        "create_items": lambda: openai_client.conversations.items.create(conversation.id, items=[{"type": "unknown"}]),
        "list_items": lambda: openai_client.conversations.items.list(conversation.id, limit=-1),
        "delete_item": lambda: openai_client.delete(f"/conversations/{conversation.id}/items/%FF", cast_to=object),
    }
    with pytest.raises(BadRequestError) as raised:
        actions[operation]()
    _assert_conversation_error(raised.value.response, 400)
    assert openai_client.conversations.retrieve(conversation.id).metadata == {"keep": "original"}
    assert openai_client.conversations.items.list(conversation.id).data == []


@pytest.mark.skipif(DATABASE_URL.startswith("postgres"), reason="fault injection uses SQLite triggers")
@pytest.mark.parametrize("operation", ["create", "update", "create_items", "delete_item"])
def test_conversations_database_error_rolls_back_mutation(legacy_sqlite_record_clients, operation):
    client, db_path, items_table = legacy_sqlite_record_clients
    conversations_table = items_table.removesuffix("_conversation_items") + "_conversations"
    conversation = client.conversations.create(metadata={"keep": "original"}, items=[{
        "type": "message", "role": "user", "content": "keep item",
    }])
    item = client.conversations.items.list(conversation.id).data[0]
    event, table = {
        "create": ("INSERT", items_table),
        "update": ("UPDATE", conversations_table),
        "create_items": ("INSERT", items_table),
        "delete_item": ("DELETE", items_table),
    }[operation]
    with sqlite3.connect(db_path) as database:
        before_conversations = database.execute(f'SELECT * FROM "{conversations_table}"').fetchall()
        before_items = database.execute(f'SELECT * FROM "{items_table}"').fetchall()
        database.execute(f'''CREATE TRIGGER fail_mutation AFTER {event} ON "{table}"
            BEGIN SELECT RAISE(ABORT, 'injected private database failure'); END''')
    actions = {
        "create": lambda: client.conversations.create(items=[{"type": "message", "role": "user", "content": "rollback"}]),
        "update": lambda: client.conversations.update(conversation.id, metadata={"changed": "yes"}),
        "create_items": lambda: client.conversations.items.create(conversation.id, items=[{"type": "message", "role": "user", "content": "rollback"}]),
        "delete_item": lambda: client.conversations.items.delete(item.id, conversation_id=conversation.id),
    }
    with pytest.raises(InternalServerError) as raised:
        actions[operation]()
    _assert_conversation_error(raised.value.response, 500)
    with sqlite3.connect(db_path) as database:
        assert database.execute(f'SELECT * FROM "{conversations_table}"').fetchall() == before_conversations
        assert database.execute(f'SELECT * FROM "{items_table}"').fetchall() == before_items
        database.execute("DROP TRIGGER fail_mutation")
    assert client.conversations.retrieve(conversation.id).metadata == {"keep": "original"}
    assert [row.id for row in client.conversations.items.list(conversation.id).data] == [item.id]


@pytest.fixture(params=[False, True], ids=["native", "translated"])
def conversation_backend_doc_extract_capped(request, tmp_path):
    yield from _run_conversation_proxy(tmp_path, request.param, [{
        "filter": "openai_doc_extract",
        "allow_pre_security_callout": True,
        "max_rewritten_body_bytes": 1024,
    }])


def test_document_extraction_rejects_json_escaping_expansion(conversation_backend_doc_extract_capped):
    import base64

    client, captured, _, _ = conversation_backend_doc_extract_capped
    # The decoded text and base64 input fit the cap, but JSON escapes each NUL
    # into six bytes. The rejection must happen before forwarding to inference.
    with pytest.raises(openai.APIStatusError) as exc_info:
        client.responses.create(model="test-model", input=[{
            "role": "user",
            "content": [{
                "type": "input_file",
                "filename": "notes.txt",
                "file_data": "data:text/plain;base64," + base64.b64encode(b"\0" * 256).decode(),
            }],
        }])
    assert exc_info.value.status_code == 413
    assert exc_info.value.body["type"] == "invalid_request_error"
    assert not captured, "oversized document must never reach the backend"
    response = client.responses.create(model="test-model", input=[{
        "role": "user",
        "content": [{
            "type": "input_file",
            "filename": "notes.txt",
            "file_data": "data:text/plain;base64," + base64.b64encode(b"small document").decode(),
        }],
    }])
    assert response.status == "completed"
    assert "small document" in json.dumps(captured[-1][1])
    assert "file_data" not in json.dumps(captured[-1][1])


@pytest.mark.skipif(
    os.environ.get("PRAXIS_TEST_MANAGED_WEBSOCKET") != "1",
    reason="requires openai-responses-websocket and the SDK websockets extra",
)
def test_managed_responses_websocket_sdk_observes_shutdown(tmp_path):
    """A live SDK turn releases its unfinished HTTP backend during proxy drain."""
    pytest.importorskip("websockets")
    if not hasattr(OpenAI(api_key="unused").responses, "connect"):
        pytest.skip("OpenAI SDK has no Responses WebSocket client")
    disconnected: Queue[bytes | Exception] = Queue(maxsize=1)
    received: Queue[tuple[str, str, dict]] = Queue(maxsize=1)

    class GatedInference(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.put_nowait((self.path, self.headers["Authorization"], body))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            payload = (
                'event: response.created\n'
                'data: {"type":"response.created","sequence_number":0,'
                '"response":{"id":"resp_sdk_ws","status":"in_progress","output":[]}}\n\n'
            ).encode()
            self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n")
            self.wfile.flush()
            self.close_connection = True
            self.connection.settimeout(8)
            try:
                disconnected.put_nowait(self.connection.recv(1))
            except ConnectionResetError:
                disconnected.put_nowait(b"")
            except OSError as error:
                disconnected.put_nowait(error)

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), GatedInference) as backend:
        thread = threading.Thread(target=backend.serve_forever)
        thread.start()
        try:
            _check_managed_websocket_shutdown(tmp_path, backend.server_port, received, disconnected)
        finally:
            backend.shutdown()
            thread.join()


def _check_managed_websocket_shutdown(tmp_path, backend_port, received, disconnected):
    ports = _ReservedPorts(1)
    (port,) = ports.ports
    config = tmp_path / "websocket.yaml"
    example = (
        Path(__file__).resolve().parents[4]
        / "examples/configs/openai/responses/managed-websocket.yaml"
    )
    yaml = example.read_text()
    yaml = yaml.replace("127.0.0.1:8080", f"127.0.0.1:{port}")
    yaml = yaml.replace("127.0.0.1:3001", f"127.0.0.1:{backend_port}")
    config.write_text(yaml, encoding="utf-8")
    ports.release()
    proc = subprocess.Popen(
        [_find_binary(), "-c", str(config)],
        text=True,
    )
    try:
        _wait_for_proxy(port, proc)
        credential = base64.b64encode(b"alice:example-password").decode()
        with OpenAI(
            api_key="unused", base_url=f"http://127.0.0.1:{port}/v1", max_retries=0
        ) as client:
            with client.responses.connect(extra_headers={"Authorization": f"Basic {credential}"}) as ws:
                ws.send({"type": "response.create", "model": "vllm", "input": "background", "background": True})
                error = ws.recv()
                assert error.type == "error", error
                assert error.status == 400
                assert error.error.code == "invalid_request"
                assert "background" in error.error.message
                ws.send({"type": "response.create", "model": "vllm", "input": "SDK turn", "store": False})
                first = ws.recv()
                assert first.type == "response.created", first
                assert first.sequence_number == 0
                assert first.response.id == "resp_sdk_ws"
                path, authorization, body = received.get(timeout=1)
                assert path == "/v1/responses"
                assert authorization == "Bearer synthetic-vllm-key"
                assert body["stream"] is True
                assert body["input"] == "SDK turn"
                proc.send_signal(signal.SIGINT)
                assert disconnected.get(timeout=10) == b""
                assert proc.wait(timeout=20) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
