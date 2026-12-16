#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["anthropic==1.17.0", "openai>=2.16,<4", "pytest>=8.0,<9", "PyYAML>=6,<7"]
# ///
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors
"""Run You.com result-preservation E2E tests through both official SDKs.

PRAXIS_AI_BIN=target/debug/praxis-ai uv run tests/integration/sdk/test_you_web_search.py -v
Build with --features openai-all,store-sqlite. All backends are local mocks.
"""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

from anthropic import Anthropic
from openai import OpenAI
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = json.loads(
    (
        ROOT / "tests/integration/fixtures/web_search/you_optional_fields.json"
    ).read_text()
)
ANSWER = "Search completed."
QUERY = "museum hours"


def _sse(event, value):
    return f"event: {event}\ndata: {json.dumps(value)}\n\n"


def _model_response(protocol, streaming, searching):
    if protocol in ("responses", "messages-chat"):
        message = {"role": "assistant", "content": None if searching else ANSWER}
        if searching:
            message["tool_calls"] = [
                {
                    "id": "call_search",
                    "type": "function",
                    "function": {
                        "name": "web_search"
                        if protocol == "responses"
                        else "WebSearch",
                        "arguments": json.dumps(
                            {"queries": [QUERY]}
                            if protocol == "responses"
                            else {"query": QUERY}
                        ),
                    },
                }
            ]
        finish = "tool_calls" if searching else "stop"
        base = {
            "id": "chatcmpl_search" if searching else "chatcmpl_answer",
            "model": "test-model",
            "created": 123,
        }
        if streaming:
            chunks = [
                {
                    **base,
                    "object": "chat.completion.chunk",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                **message,
                                **(
                                    {
                                        "tool_calls": [
                                            {"index": 0, **message["tool_calls"][0]}
                                        ]
                                    }
                                    if searching
                                    else {}
                                ),
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    **base,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    },
                },
            ]
            return (
                "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
                + "data: [DONE]\n\n"
            )
        return json.dumps(
            {
                **base,
                "object": "chat.completion",
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            }
        )

    block = (
        {
            "type": "tool_use",
            "id": "toolu_search",
            "name": "WebSearch",
            "input": {"query": QUERY},
        }
        if searching
        else {"type": "text", "text": ANSWER}
    )
    reason = "tool_use" if searching else "end_turn"
    message = {
        "id": "msg_search" if searching else "msg_answer",
        "type": "message",
        "role": "assistant",
        "model": "test-model",
        "content": [block],
        "stop_reason": reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    if not streaming:
        return json.dumps(message)
    start = {
        **message,
        "content": [],
        "stop_reason": None,
        "usage": {"input_tokens": 10, "output_tokens": 0},
    }
    empty = {**block, "input": {}} if searching else {"type": "text", "text": ""}
    delta = (
        {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        if searching
        else {"type": "text_delta", "text": ANSWER}
    )
    return "".join(
        _sse(event, {"type": event, **payload})
        for event, payload in [
            ("message_start", {"message": start}),
            ("content_block_start", {"index": 0, "content_block": empty}),
            ("content_block_delta", {"index": 0, "delta": delta}),
            ("content_block_stop", {"index": 0}),
            (
                "message_delta",
                {
                    "delta": {"stop_reason": reason, "stop_sequence": None},
                    "usage": {"output_tokens": 5},
                },
            ),
            ("message_stop", {}),
        ]
    )


@contextmanager
def _server(respond):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(
                {
                    "path": self.path,
                    "body": body,
                    "api_key": self.headers.get("X-API-Key"),
                }
            )
            payload, content_type = respond(body, len(requests))
            payload = payload.encode()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@contextmanager
def _proxy(protocol, model_port, search_port, tmp_path):
    binary = Path(
        os.environ.get("PRAXIS_AI_BIN", ROOT / "target/debug/praxis-ai")
    ).resolve()
    assert binary.is_file(), (
        f"Build the proxy with --features openai-all,store-sqlite: {binary}"
    )
    example = (
        "openai/responses/web-search-chat-completions.yaml"
        if protocol == "responses"
        else "anthropic/full-flow-agentic.yaml"
    )
    config = yaml.safe_load((ROOT / "examples/configs" / example).read_text())
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    config["listeners"][0]["address"] = f"127.0.0.1:{port}"
    outer = config["filter_chains"][0]["filters"]
    router = next(f for f in outer if f["filter"] == "iterative_request_router")
    filters = router["steps"][0]["filters"]
    search = next(
        f
        for f in filters
        if f["filter"] in ("openai_web_search_dispatch", "anthropic_web_search")
    )
    search.update(
        provider="you",
        api_key={"value": "synthetic"},
        default_context_size="high",
        base_url=f"http://127.0.0.1:{search_port}",
    )
    for f in filters:
        if f["filter"] == "load_balancer":
            for cluster in f["clusters"]:
                cluster["endpoints"] = [f"127.0.0.1:{model_port}"]
    config["insecure_options"].update(
        allow_private_endpoints=True, allow_private_upstreams=True
    )
    path = tmp_path / "proxy.yaml"
    path.write_text(yaml.safe_dump(config))
    env = {**os.environ, "WEB_SEARCH_API_KEY": "synthetic", "VLLM_API_KEY": "synthetic"}
    validation = subprocess.run(
        [str(binary), "--validate", "-c", str(path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert validation.returncode == 0, validation.stdout + validation.stderr
    with (tmp_path / "proxy.log").open("w+") as log:
        proc = subprocess.Popen(
            [str(binary), "-c", str(path)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                assert proc.poll() is None, "proxy exited before listening"
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.05)
            else:
                pytest.fail("proxy startup timed out")
            yield f"http://127.0.0.1:{port}"
        except BaseException:
            log.seek(0)
            print(log.read(), file=sys.stderr)
            raise
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


@pytest.mark.parametrize("protocol", ["responses", "messages", "messages-chat"])
@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
def test_you_results_reach_model(protocol, streaming, tmp_path):
    """Optional You.com metadata must survive the complete search loop (#2186)."""

    def model(body, count):
        return (
            _model_response(protocol, body.get("stream", False), count == 1),
            "text/event-stream" if body.get("stream") else "application/json",
        )

    def search(_body, _count):
        return json.dumps(FIXTURE["response"]), "application/json"

    with (
        _server(model) as (model_port, model_requests),
        _server(search) as (search_port, search_requests),
    ):
        with _proxy(protocol, model_port, search_port, tmp_path) as url:
            if protocol == "responses":
                with OpenAI(
                    base_url=url + "/v1", api_key="synthetic", max_retries=0, timeout=30
                ) as client:
                    kwargs = {
                        "model": "test-model",
                        "input": "Look up museum hours",
                        "store": False,
                        "tools": [
                            {"type": "web_search", "search_context_size": "high"}
                        ],
                        "tool_choice": {"type": "web_search"},
                        "include": ["web_search_call.action.sources"],
                    }
                    if streaming:
                        with client.responses.stream(**kwargs) as events:
                            response = events.get_final_response()
                    else:
                        response = client.responses.create(**kwargs)
                assert response.status == "completed"
                assert response.output_text == ANSWER
                calls = [
                    item for item in response.output if item.type == "web_search_call"
                ]
                assert len(calls) == 1 and calls[0].status == "completed"
                assert {s.url for s in calls[0].action.sources} == {
                    row["url"]
                    for row in FIXTURE["response"]["results"]["web"]
                    if "url" in row
                }
            else:
                with Anthropic(
                    base_url=url, api_key="synthetic", max_retries=0, timeout=30
                ) as client:
                    kwargs = {
                        "model": "Qwen/Qwen3-8B"
                        if protocol == "messages-chat"
                        else "test-model",
                        "max_tokens": 128,
                        "messages": [
                            {"role": "user", "content": "Look up museum hours"}
                        ],
                        "tools": [
                            {
                                "name": "WebSearch",
                                "description": "Search the web",
                                "input_schema": {
                                    "type": "object",
                                    "properties": {"query": {"type": "string"}},
                                    "required": ["query"],
                                },
                            }
                        ],
                    }
                    if streaming:
                        with client.messages.stream(**kwargs) as events:
                            response = events.get_final_message()
                    else:
                        response = client.messages.create(**kwargs)
                assert response.stop_reason == "end_turn"
                assert [block.text for block in response.content] == [ANSWER]

    assert len(model_requests) == 2
    assert len(search_requests) == 1
    assert search_requests[0]["path"] == "/v1/search"
    assert search_requests[0]["api_key"] == "synthetic"
    assert search_requests[0]["body"]["query"] == QUERY
    assert search_requests[0]["body"]["count"] == 10
    assert "extraction" not in search_requests[0]["body"]
    messages = model_requests[1]["body"]["messages"]
    if protocol == "messages":
        assert all(r["path"] == "/v1/messages" for r in model_requests)
        results = [
            block["content"]
            for message in messages
            if isinstance(message["content"], list)
            for block in message["content"]
            if block.get("type") == "tool_result"
        ]
    else:
        assert all(r["path"] == "/v1/chat/completions" for r in model_requests)
        results = [
            message["content"] for message in messages if message["role"] == "tool"
        ]
    assert results == [FIXTURE["expected_tool_result"]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
