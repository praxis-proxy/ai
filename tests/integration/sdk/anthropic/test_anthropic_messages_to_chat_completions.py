#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "anthropic==1.17.0",
#     "pytest>=8.0",
# ]
# ///
"""
Anthropic SDK tests for request-field handling in the Messages to Chat
Completions translation.

Starts Praxis with the shipped `messages-to-openai` example, retargeted at a
local stub backend that records the translated request, and verifies through
the official Anthropic Python SDK that unmapped fields reach the backend, that
`metadata.user_id` becomes a hashed `safety_identifier`, that `thinking` is rejected,
that fields the translation cannot honor are rejected before any backend call,
and that malformed streamed tool calls fail closed at the client boundary.

Usage:
    cargo build -p praxis-ai-proxy
    uv run tests/integration/sdk/anthropic/test_anthropic_messages_to_chat_completions.py -s -v
"""

import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from anthropic import APIConnectionError, APIStatusError, Anthropic, BadRequestError

CONFIG_PATH = "examples/configs/anthropic/messages-to-openai.yaml"
MODEL = "stub-model"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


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


def _wait_for_proxy(port: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f"proxy did not start within {timeout}s on port {port}")


def stub_stream_chunk(delta, finish_reason, usage=None):
    """Build a Chat Completions streaming chunk with one choice."""
    return {
        "id": "chatcmpl-stub",
        "object": "chat.completion.chunk",
        "created": 1_700_000_000,
        "model": MODEL,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
        "usage": usage,
    }


def stub_usage_chunk(usage):
    """Build a Chat Completions usage-only streaming chunk."""
    return {
        "id": "chatcmpl-stub",
        "object": "chat.completion.chunk",
        "created": 1_700_000_000,
        "model": MODEL,
        "choices": [],
        "usage": usage,
    }


# Bedrock-style usage: `prompt_tokens` includes both cache reads and writes.
CACHE_WRITE_USAGE = {
    "prompt_tokens": 100,
    "completion_tokens": 2,
    "total_tokens": 102,
    "prompt_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 30},
}


class RecordingBackend(BaseHTTPRequestHandler):
    """Chat Completions stub that keeps the last request body it received."""

    bodies: list[dict] = []
    response_content_type = "application/json"
    send_tool_reply_once = False
    tool_call_arguments = "{}"
    many_tool_calls_stream_once = False
    matched_stop_stream_once: str | None = None
    untranslatable_reply_once: str | None = None
    untranslatable_stream_once: str | None = None
    mid_stream_error_once: dict | None = None
    reasoning_reply_once = False
    reasoning_stream_once = False
    fragmented_stream_once = False
    fragmented_finish_gate = threading.Event()
    bom_stream_once: tuple[bytes, int, str] | None = None
    bom_finish_gate = threading.Event()
    usage_first_chunk_stream_once = False
    late_usage_stream_once = False
    cleared_cache_stream_once = False
    cache_write_stream_once = False
    cache_write_reply_once = False
    plain_stream_once = False
    error_response_once = False
    empty_stream_response_once = False
    eof_without_done_stream_once = False
    named_tool_finish_gate = threading.Event()

    def do_POST(self):
        """Record a request and return the configured Chat Completions response."""
        length = int(self.headers.get("content-length", "0"))
        body = json.loads(self.rfile.read(length))
        RecordingBackend.bodies.append(body)
        if RecordingBackend.error_response_once:
            RecordingBackend.error_response_once = False
            reply = json.dumps(
                {
                    "type": "error",
                    "error": {
                        "message": "stubbed upstream failure",
                        "type": "future_error",
                    }
                }
            ).encode()
            self.send_response(500)
            self.send_header("content-type", self.response_content_type)
            self.send_header("content-length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)
            return
        if body.get("stream") and RecordingBackend.empty_stream_response_once:
            RecordingBackend.empty_stream_response_once = False
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", "0")
            self.end_headers()
            return
        if body.get("stream") and RecordingBackend.eof_without_done_stream_once:
            RecordingBackend.eof_without_done_stream_once = False
            chunk = {
                "id": "chatcmpl-stub",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000,
                "model": MODEL,
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": "partial"},
                    "finish_reason": None,
                }],
            }
            wire = f"data: {json.dumps(chunk)}\n\n".encode()
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(wire)))
            self.end_headers()
            self.wfile.write(wire)
            self.wfile.flush()
            return
        if body.get("stream") and RecordingBackend.fragmented_stream_once:
            RecordingBackend.fragmented_stream_once = False
            text = "é🌍" * 2048
            event = stub_stream_chunk({"role": "assistant", "content": text}, None)
            payload = f"data: {json.dumps(event, ensure_ascii=False)}\r\n\r\n".encode()
            stop = stub_stream_chunk({}, "stop")
            terminal = f"data: {json.dumps(stop)}\r\n\r\ndata: [DONE]\r\n\r\n".encode()
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(payload) + len(terminal)))
            self.end_headers()
            for offset in range(0, len(payload), 127):
                self.wfile.write(payload[offset:offset + 127])
                self.wfile.flush()
            if RecordingBackend.fragmented_finish_gate.wait(timeout=10):
                self.wfile.write(terminal)
                self.wfile.flush()
            return
        if body.get("stream"):
            if RecordingBackend.bom_stream_once is not None:
                options = RecordingBackend.bom_stream_once
                RecordingBackend.bom_stream_once = None
                self._send_bom_stream(*options)
            elif RecordingBackend.mid_stream_error_once is not None:
                error = RecordingBackend.mid_stream_error_once
                RecordingBackend.mid_stream_error_once = None
                self._send_mid_stream_error(error)
            elif RecordingBackend.matched_stop_stream_once is not None:
                stop_sequence = RecordingBackend.matched_stop_stream_once
                RecordingBackend.matched_stop_stream_once = None
                self._send_matched_stop_stream(stop_sequence)
            elif RecordingBackend.untranslatable_stream_once:
                kind = RecordingBackend.untranslatable_stream_once
                RecordingBackend.untranslatable_stream_once = None
                if kind == "tool_use_stop":
                    self._send_named_tool_stop_stream()
                else:
                    self._send_untranslatable_stream(kind)
            elif RecordingBackend.many_tool_calls_stream_once:
                RecordingBackend.many_tool_calls_stream_once = False
                self._send_many_tool_calls_stream()
            elif RecordingBackend.usage_first_chunk_stream_once:
                RecordingBackend.usage_first_chunk_stream_once = False
                self._send_usage_first_chunk_stream()
            elif RecordingBackend.late_usage_stream_once:
                RecordingBackend.late_usage_stream_once = False
                self._send_late_usage_stream()
            elif RecordingBackend.cleared_cache_stream_once:
                RecordingBackend.cleared_cache_stream_once = False
                self._send_cleared_cache_stream()
            elif RecordingBackend.cache_write_stream_once:
                RecordingBackend.cache_write_stream_once = False
                self._send_cache_write_stream()
            elif RecordingBackend.plain_stream_once:
                RecordingBackend.plain_stream_once = False
                self._send_plain_stream()
            elif RecordingBackend.reasoning_stream_once:
                RecordingBackend.reasoning_stream_once = False
                self._send_reasoning_stream()
            else:
                self._send_invalid_tool_id_stream()
            return

        choice = {
            "index": 0,
            "message": {"role": "assistant", "content": "4"},
            "finish_reason": "stop",
        }
        if RecordingBackend.send_tool_reply_once:
            RecordingBackend.send_tool_reply_once = False
            arguments = RecordingBackend.tool_call_arguments
            RecordingBackend.tool_call_arguments = "{}"
            choice["message"] = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": arguments},
                }],
            }
            choice["finish_reason"] = "tool_calls"
        if RecordingBackend.untranslatable_reply_once:
            kind = RecordingBackend.untranslatable_reply_once
            RecordingBackend.untranslatable_reply_once = None
            if kind == "finish_reason":
                choice["finish_reason"] = "content_filter"
            else:
                choice["message"]["refusal"] = "blocked"
        if RecordingBackend.reasoning_reply_once:
            RecordingBackend.reasoning_reply_once = False
            choice["message"]["reasoning_content"] = "thinking it through"
        usage = {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13}
        if RecordingBackend.cache_write_reply_once:
            RecordingBackend.cache_write_reply_once = False
            usage = CACHE_WRITE_USAGE
        if body.get("stop"):
            # vLLM reports the matched stop string in a choice-level
            # `stop_reason`; pretend the first sequence was generated.
            choice["stop_reason"] = body["stop"][0]
        reply = json.dumps(
            {
                "id": "chatcmpl-stub",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": MODEL,
                "choices": [choice],
                "usage": usage,
            }
        ).encode()
        self.send_response(200)
        self.send_header("content-type", self.response_content_type)
        self.send_header("content-length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def _send_bom_stream(self, prefix: bytes, split: int, ending: str):
        """Gate completion until the SDK receives the first BOM-prefixed event."""
        delimiter = ending * 2
        first_chunk = stub_stream_chunk({"role": "assistant", "content": "First"}, None)
        ignored_chunk = stub_stream_chunk({"content": "discarded"}, None)
        last_chunk = stub_stream_chunk({"content": "\ufeff Second"}, "stop")
        first = f"data: {json.dumps(first_chunk)}{delimiter}".encode()
        later_field = f"\ufeffdata: {json.dumps(ignored_chunk)}{delimiter}"
        later_text = f"data: {json.dumps(last_chunk)}{delimiter}"
        terminal = (later_field + later_text + f"data: [DONE]{delimiter}").encode()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(prefix) + len(first) + len(terminal)))
        self.end_headers()
        if split:
            self.wfile.write(prefix[:split])
            self.wfile.flush()
            time.sleep(0.01)
        self.wfile.write(prefix[split:] + first)
        self.wfile.flush()
        if RecordingBackend.bom_finish_gate.wait(timeout=10):
            self.wfile.write(terminal)
            self.wfile.flush()

    def _send_reasoning_stream(self):
        outcomes = [
            ({"role": "assistant"}, None),
            ({"reasoning_content": "thinking it through"}, None),
            ({"content": "4"}, None),
            ({}, "stop"),
        ]
        if RecordingBackend.send_tool_reply_once:
            RecordingBackend.send_tool_reply_once = False
            outcomes[2:] = [
                ({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                  "function": {"name": "lookup", "arguments": "{}"}}]}, None),
                ({}, "tool_calls"),
            ]
        chunks = []
        for delta, finish_reason in outcomes:
            chunk = {
                "id": "chatcmpl-stub",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000,
                "model": MODEL,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }],
            }
            chunks.append(f"data: {json.dumps(chunk)}\n\n")
        chunks.append("data: [DONE]\n\n")
        wire = "".join(chunks).encode()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(wire)))
        self.end_headers()
        self.wfile.write(wire)
        self.wfile.flush()

    def _send_invalid_tool_id_stream(self):
        valid_prefix = {
            "id": "chatcmpl-stub",
            "object": "chat.completion.chunk",
            "created": 1_700_000_000,
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "prefix"},
                    "finish_reason": None,
                }
            ],
        }
        invalid_tool_call = {
            "id": "chatcmpl-stub",
            "object": "chat.completion.chunk",
            "created": 1_700_000_000,
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call.bad",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": "{}",
                                },
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        }
        chunks = [
            f"data: {json.dumps(valid_prefix)}\n\n".encode(),
            f"data: {json.dumps(invalid_tool_call)}\n\n".encode(),
        ]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("content-length", str(sum(map(len, chunks))))
        self.end_headers()

        # Flush a valid event first so the invalid tool call is encountered
        # after the downstream streaming response has begun.
        self.wfile.write(chunks[0])
        self.wfile.flush()
        time.sleep(0.1)
        self.wfile.write(chunks[1])
        self.wfile.flush()

    def _send_mid_stream_error(self, error: dict):
        """Send one content chunk, then an in-band Chat Completions error object."""
        content = {
            "id": "chatcmpl-stub",
            "object": "chat.completion.chunk",
            "created": 1_700_000_000,
            "model": MODEL,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": "partial"},
                "finish_reason": None,
            }],
        }
        first = f"data: {json.dumps(content)}\n\n".encode()
        second = f"data: {json.dumps({'error': error})}\n\n".encode()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("content-length", str(len(first) + len(second)))
        self.end_headers()

        # Flush the content first so the error arrives after the downstream
        # streaming response has begun.
        self.wfile.write(first)
        self.wfile.flush()
        time.sleep(0.1)
        self.wfile.write(second)
        self.wfile.flush()

    def _send_untranslatable_stream(self, kind: str):
        if kind == "refusal":
            outcomes = [({"role": "assistant", "refusal": "blocked"}, None)]
        else:
            outcomes = [
                ({"role": "assistant", "content": "partial"}, None),
                ({}, "content_filter"),
            ]
        chunks = []
        for delta, finish_reason in outcomes:
            chunk = {
                "id": "chatcmpl-stub",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000,
                "model": MODEL,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }],
            }
            chunks.append(f"data: {json.dumps(chunk)}\n\n")
        chunks.append("data: [DONE]\n\n")
        wire = "".join(chunks).encode()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(wire)))
        self.end_headers()
        self.wfile.write(wire)
        self.wfile.flush()

    def _send_named_tool_stop_stream(self):
        """Return a named tool call followed by a stop finish reason."""
        chunks = [
            {
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    }]
                },
                "finish_reason": None,
            },
            {"delta": {}, "finish_reason": "stop"},
        ]
        wire_chunks = []
        for chunk in chunks:
            payload = {
                "id": "chatcmpl-stub",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000,
                "model": MODEL,
                "choices": [{"index": 0, **chunk}],
            }
            wire_chunks.append(f"data: {json.dumps(payload)}\n\n")
        terminal = (wire_chunks[1] + "data: [DONE]\n\n").encode()
        tool_call = wire_chunks[0].encode()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("content-length", str(len(tool_call) + len(terminal)))
        self.end_headers()
        self.wfile.write(tool_call)
        self.wfile.flush()
        if not RecordingBackend.named_tool_finish_gate.wait(timeout=10):
            return
        self.wfile.write(terminal)
        self.wfile.flush()

    def _send_many_tool_calls_stream(self):
        tool_calls = [
            {
                "index": index,
                "id": f"call_{index}",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }
            for index in range(64)
        ]
        chunks = [
            {
                "id": "chatcmpl-stub",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000,
                "model": MODEL,
                "choices": [{"index": 0, "delta": {"tool_calls": tool_calls}, "finish_reason": None}],
            },
            {
                "id": "chatcmpl-stub",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000,
                "model": MODEL,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            },
        ]
        wire = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        wire += "data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(wire.encode())))
        self.end_headers()
        self.wfile.write(wire.encode())
        self.wfile.flush()

    def _send_matched_stop_stream(self, stop_sequence: str):
        """Send a terminal stream chunk reporting the supplied matched sequence."""
        chunk = {
            "id": "chatcmpl-stub",
            "object": "chat.completion.chunk",
            "created": 1_700_000_000,
            "model": MODEL,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": "partial"},
                "finish_reason": "stop",
                "stop_reason": stop_sequence,
            }],
        }
        wire = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(wire)))
        self.end_headers()
        self.wfile.write(wire)
        self.wfile.flush()

    def _send_sse(self, chunks):
        """Serialize Chat Completions chunks as one SSE response with [DONE]."""
        wire = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        wire = (wire + "data: [DONE]\n\n").encode()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(wire)))
        self.end_headers()
        self.wfile.write(wire)
        self.wfile.flush()

    def _send_usage_first_chunk_stream(self):
        """Send a stream whose first chunk carries a prompt token count.

        Mirrors OpenAI-compatible backends that report usage before content
        generation begins: the opening chunk carries `prompt_tokens` and a
        cached-token detail, content follows, and a final usage-only chunk
        supersedes the opening counts.
        """
        self._send_sse([
            stub_stream_chunk(
                {"role": "assistant"},
                None,
                {
                    "prompt_tokens": 13,
                    "completion_tokens": 0,
                    "total_tokens": 13,
                    "prompt_tokens_details": {"cached_tokens": 5},
                },
            ),
            stub_stream_chunk({"role": "assistant", "content": "Hi"}, "stop"),
            stub_usage_chunk({
                "prompt_tokens": 20,
                "completion_tokens": 2,
                "total_tokens": 22,
                "prompt_tokens_details": {"cached_tokens": 6},
            }),
        ])

    def _send_late_usage_stream(self):
        """Send a stream whose usage first appears in the second chunk.

        The opening chunk is role-only, so `message_start` is emitted before
        any usage exists; the prompt token count arrives next — still before
        the first text delta — and can only surface in the final
        `message_delta`. The late usage carries a cached-token detail while
        the final usage does not, so the final `message_delta` also proves
        that usage state is replaced per usage object rather than merged.
        """
        self._send_sse([
            stub_stream_chunk({"role": "assistant"}, None),
            stub_usage_chunk({
                "prompt_tokens": 13,
                "completion_tokens": 0,
                "total_tokens": 13,
                "prompt_tokens_details": {"cached_tokens": 5},
            }),
            stub_stream_chunk({"role": "assistant", "content": "Hi"}, "stop"),
            stub_usage_chunk({"prompt_tokens": 14, "completion_tokens": 2, "total_tokens": 16}),
        ])

    def _send_cleared_cache_stream(self):
        """Send a stream whose final usage clears an opening cache count.

        The first chunk carries prompt usage with a cached-token detail, so
        `message_start` reports a cache read; the final usage object reports
        prompt counts without cache details, so the terminal `message_delta`
        must clear the opening count with an explicit zero.
        """
        self._send_sse([
            stub_stream_chunk(
                {"role": "assistant"},
                None,
                {
                    "prompt_tokens": 13,
                    "completion_tokens": 0,
                    "total_tokens": 13,
                    "prompt_tokens_details": {"cached_tokens": 5},
                },
            ),
            stub_stream_chunk({"role": "assistant", "content": "Hi"}, "stop"),
            stub_usage_chunk({"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22}),
        ])

    def _send_cache_write_stream(self):
        """Send a stream whose usage carries cache read and write details."""
        self._send_sse([
            stub_stream_chunk({"role": "assistant"}, None, CACHE_WRITE_USAGE),
            stub_stream_chunk({"role": "assistant", "content": "Hi"}, "stop"),
            stub_usage_chunk(CACHE_WRITE_USAGE),
        ])

    def _send_plain_stream(self):
        """Send a minimal stream with no usage until a final usage-only chunk."""
        self._send_sse([
            stub_stream_chunk({"role": "assistant"}, None),
            stub_stream_chunk({"role": "assistant", "content": "Hi"}, "stop"),
            stub_usage_chunk({"prompt_tokens": 14, "completion_tokens": 2, "total_tokens": 16}),
        ])

    def log_message(self, format, *args):
        pass


def _write_config(
    proxy_port: int, backend_port: int, allow_lossy: bool = False, text_only: bool = False
) -> str:
    with open(CONFIG_PATH) as f:
        config = f.read()
    for old, new in [
        ("127.0.0.1:8080", f"127.0.0.1:{proxy_port}"),
        ("127.0.0.1:8000", f"127.0.0.1:{backend_port}"),
    ]:
        replaced = config.replace(old, new)
        assert replaced != config, f"example drift: {old} not found in {CONFIG_PATH}"
        config = replaced
    if allow_lossy:
        # Opt the strict example into operator-approved degradation by adding the
        # allowlist to the translation filter block.
        marker = "      - filter: anthropic_messages_to_chat_completions\n        max_body_bytes: 1048576\n"
        replacement = (
            marker
            + "        allow_lossy_features:\n"
            + "          - prompt_caching\n"
            + "          - extended_thinking\n"
            + "          - mid_conversation_system\n"
        )
        replaced = config.replace(marker, replacement)
        assert replaced != config, f"example drift: translation filter block not found in {CONFIG_PATH}"
        config = replaced
    if text_only:
        # Declare the same cluster text-only, so the routed pipeline rejects images.
        marker = "              input_modalities: [text, image]\n"
        replaced = config.replace(marker, "              input_modalities: [text]\n")
        assert replaced != config, f"example drift: cluster input_modalities not found in {CONFIG_PATH}"
        config = replaced
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        f.write(config)
    return path


def _start_client(*, allow_lossy: bool, text_only: bool = False, process_holder=None) -> Iterator[Anthropic]:
    """Start a backend + proxy and yield an Anthropic client plus the proxy port.

    `allow_lossy` selects the strict example config (the default) or the same
    config with operator-approved degradation enabled on the translation filter.
    `text_only` declares the example's image-capable cluster text-only so image
    content fails closed.
    When `process_holder` is supplied, the live proxy subprocess is published
    under its ``"proxy"`` key so tests can assert the proxy stays up (e.g. a
    connection abort must come from a committed-body reset, not a crash).
    """
    backend_port = _free_port()
    backend = HTTPServer(("127.0.0.1", backend_port), RecordingBackend)
    threading.Thread(target=backend.serve_forever, daemon=True).start()

    proxy_port = _free_port()
    config_path = _write_config(proxy_port, backend_port, allow_lossy=allow_lossy, text_only=text_only)
    proc = subprocess.Popen(
        [_find_binary(), "-c", config_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for_proxy(proxy_port)
        if process_holder is not None:
            process_holder["proxy"] = proc
        yield Anthropic(
            base_url=f"http://127.0.0.1:{proxy_port}",
            api_key="not-needed",
            max_retries=0,
            timeout=10.0,
        )
    finally:
        if process_holder is not None:
            process_holder.pop("proxy", None)
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        backend.shutdown()
        os.unlink(config_path)


@pytest.fixture(scope="module")
def proxy_process():
    """Holder populated by `anthropic_client` with the live proxy subprocess."""
    yield {}


@pytest.fixture(scope="module")
def anthropic_client(proxy_process):
    yield from _start_client(allow_lossy=False, process_holder=proxy_process)


@pytest.fixture(scope="module")
def degrading_client():
    yield from _start_client(allow_lossy=True)


@pytest.fixture(scope="module")
def text_only_client():
    yield from _start_client(allow_lossy=False, text_only=True)


class TestRequestFieldHandling:
    @pytest.mark.parametrize("field", ["type", "cache_control"])
    def test_nullable_tool_fields_match_omission(
        self, anthropic_client, degrading_client, field
    ):
        for client in [anthropic_client, degrading_client]:
            RecordingBackend.bodies.clear()
            tool = {
                "name": "lookup",
                "description": "Look up a value",
                "input_schema": {"type": "object"},
                field: None,
            }

            response = client.messages.create(
                model=MODEL,
                max_tokens=64,
                messages=[{"role": "user", "content": "Call lookup"}],
                extra_body={"tools": [tool]},
            )

            assert response.content[0].text == "4"
            [upstream] = RecordingBackend.bodies
            [translated] = upstream["tools"]
            assert translated["type"] == "function"
            assert translated["function"]["name"] == "lookup"
            assert field not in translated["function"]

    def test_tool_input_presence_is_preserved(self, anthropic_client):
        RecordingBackend.bodies.clear()

        anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "call_missing", "name": "f"},
                        {"type": "tool_use", "id": "call_null", "name": "g", "input": None},
                        {"type": "tool_use", "id": "call_object", "name": "h", "input": {}},
                        {"type": "tool_use", "id": "call_array", "name": "i", "input": [1, 2]},
                    ],
                }
            ],
        )

        [upstream] = RecordingBackend.bodies
        arguments = [call["function"]["arguments"] for call in upstream["messages"][0]["tool_calls"]]
        assert arguments == ["{}", "null", "{}", "[1,2]"]

    def test_mixed_case_vendor_json_response_is_transformed(self, anthropic_client):
        RecordingBackend.bodies.clear()
        RecordingBackend.response_content_type = "Application/Problem+JsOn; charset=utf-8"
        try:
            response = anthropic_client.messages.create(
                model=MODEL,
                max_tokens=64,
                messages=[{"role": "user", "content": "What is 2+2?"}],
            )
        finally:
            RecordingBackend.response_content_type = "application/json"

        assert response.content[0].text == "4"
        assert len(RecordingBackend.bodies) == 1

    def test_unmapped_fields_reach_the_backend(self, anthropic_client):
        RecordingBackend.bodies.clear()

        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            metadata={"user_id": "user-1"},
            extra_body={"top_k": 40},
            messages=[{"role": "user", "content": "What is 2+2?"}],
        )

        assert response.content[0].text == "4"
        [upstream] = RecordingBackend.bodies
        assert upstream["top_k"] == 40
        assert upstream["safety_identifier"] == hashlib.sha256(b"user-1").hexdigest()
        assert "metadata" not in upstream

    def test_thinking_cannot_be_silently_dropped(self, anthropic_client):
        RecordingBackend.bodies.clear()

        with pytest.raises(BadRequestError) as excinfo:
            anthropic_client.messages.create(
                model=MODEL,
                max_tokens=2048,
                thinking={"type": "enabled", "budget_tokens": 1024},
                messages=[{"role": "user", "content": "What is 2+2?"}],
            )

        assert excinfo.value.status_code == 400
        assert "thinking" in str(excinfo.value)
        assert RecordingBackend.bodies == []

    def test_cache_control_rejection_names_the_offending_field(self, anthropic_client):
        """The 400 must name `cache_control`, not the block's overall shape."""
        RecordingBackend.bodies.clear()

        with pytest.raises(BadRequestError) as excinfo:
            anthropic_client.messages.create(
                model=MODEL,
                max_tokens=64,
                system=[{"type": "text", "text": "Be brief", "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": "What is 2+2?"}],
            )

        assert excinfo.value.status_code == 400
        assert "cache_control" in str(excinfo.value)
        assert "not supported by this endpoint" in str(excinfo.value)
        assert "Remove the caching markers" in str(excinfo.value)
        assert RecordingBackend.bodies == []

    def test_deferred_tool_placeholder_is_accepted(self, anthropic_client):
        """Claude Code's first session request carries `defer_loading: true`.

        Rejecting it costs the client two failed round-trips per session
        while it falls back to the flattened tool list.
        """
        RecordingBackend.bodies.clear()

        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[{"role": "user", "content": "Call lookup"}],
            extra_body={
                "tools": [
                    {
                        "name": "DeferredToolPlaceholder",
                        "description": "placeholder",
                        "input_schema": {"type": "object"},
                        "defer_loading": True,
                    },
                    {
                        "name": "lookup",
                        "description": "Look up a value",
                        "input_schema": {"type": "object"},
                    },
                ]
            },
        )

        assert response.content[0].text == "4"
        [upstream] = RecordingBackend.bodies
        tools = upstream["tools"]
        assert len(tools) == 2, "both tools must be forwarded"
        assert tools[0]["function"]["name"] == "DeferredToolPlaceholder"
        for tool in tools:
            assert "defer_loading" not in tool["function"], (
                f"the deferred-loading marker is dropped: {tool}"
            )

    def test_unsupported_tool_field_rejection_names_the_field(self, anthropic_client):
        RecordingBackend.bodies.clear()

        with pytest.raises(BadRequestError) as excinfo:
            anthropic_client.messages.create(
                model=MODEL,
                max_tokens=64,
                messages=[{"role": "user", "content": "Call lookup"}],
                extra_body={
                    "tools": [
                        {
                            "name": "lookup",
                            "input_schema": {"type": "object"},
                            "signed": "no",
                        }
                    ]
                },
            )

        assert excinfo.value.status_code == 400
        assert "signed" in str(excinfo.value)
        assert RecordingBackend.bodies == []

    def test_default_valued_rejected_field_is_dropped(self, anthropic_client):
        RecordingBackend.bodies.clear()

        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            service_tier="auto",
            extra_body={"n": 1},
            messages=[{"role": "user", "content": "What is 2+2?"}],
        )

        assert response.content[0].text == "4"
        [upstream] = RecordingBackend.bodies
        assert "n" not in upstream, "default-valued n must be dropped, not forwarded"
        assert "service_tier" not in upstream, "default-valued service_tier must be dropped, not forwarded"

    def test_serialized_tool_history_and_empty_result_continue(self, anthropic_client):
        RecordingBackend.bodies.clear()
        RecordingBackend.send_tool_reply_once = True

        first = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[{"role": "user", "content": "Call lookup"}],
        )
        tool_use = next(block for block in first.content if block.type == "tool_use")
        history_block = tool_use.model_dump()
        history_block.setdefault("toolset_name", None)

        second = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[
                {"role": "user", "content": "Call lookup"},
                {"role": "assistant", "content": [history_block]},
                {"role": "user", "content": [{
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,
                    "toolset_name": None,
                }]},
            ],
        )

        assert second.content[0].text == "4"
        assert len(RecordingBackend.bodies) == 2
        upstream = RecordingBackend.bodies[-1]
        assert upstream["messages"][1]["tool_calls"][0]["function"]["name"] == "lookup"
        assert upstream["messages"][2]["content"] == ""

    def test_errored_tool_result_is_translated_not_rejected(self, anthropic_client):
        RecordingBackend.bodies.clear()

        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[
                {"role": "user", "content": "Call lookup"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": "cat: missing.txt: No such file or directory",
                        "is_error": True,
                    }],
                },
            ],
        )

        assert response.content[0].text == "4"
        [upstream] = RecordingBackend.bodies
        tool_message = upstream["messages"][2]
        assert tool_message["role"] == "tool"
        assert tool_message["tool_call_id"] == "toolu_1"
        assert tool_message["content"] == (
            "Anthropic tool_result error:\ncat: missing.txt: No such file or directory"
        )

    def test_tool_result_image_content_is_rejected(self, anthropic_client):
        # A Chat Completions tool message cannot carry an image, and moving it
        # to a follow-up user message would lose its association with the tool
        # result, so the request is rejected before any backend call even when
        # the selected cluster accepts message images.
        RecordingBackend.bodies.clear()

        with pytest.raises(BadRequestError) as caught:
            anthropic_client.messages.create(
                model=MODEL,
                max_tokens=64,
                messages=[
                    {"role": "user", "content": "Call lookup"},
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}],
                    },
                    {
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [
                                {"type": "text", "text": "chart"},
                                {
                                    "type": "image",
                                    "source": {"type": "url", "url": "https://example.com/chart.png"},
                                },
                            ],
                        }],
                    },
                ],
            )

        assert caught.value.status_code == 400
        assert caught.value.body["error"]["type"] == "invalid_request_error"
        assert "tool_result" in caught.value.body["error"]["message"]
        assert RecordingBackend.bodies == [], "a rejected tool_result image must not reach the backend"

    def test_parallel_tool_results_precede_trailing_content(self, anthropic_client):
        # Chat Completions requires every tool reply to follow the assistant
        # `tool_calls` message directly, so trailing content in the same user
        # message may only appear as a user message after the last tool
        # message — never between two tool messages.
        RecordingBackend.bodies.clear()

        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[
                {"role": "user", "content": "Call lookup"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}},
                        {"type": "tool_use", "id": "toolu_2", "name": "lookup", "input": {}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "chart"},
                        {"type": "tool_result", "tool_use_id": "toolu_2", "content": "ready"},
                        {"type": "text", "text": "meanwhile"},
                    ],
                },
            ],
        )

        assert response.content[0].text == "4"
        [upstream] = RecordingBackend.bodies
        roles = [message["role"] for message in upstream["messages"]]
        assert roles == ["user", "assistant", "tool", "tool", "user"], upstream["messages"]
        assert upstream["messages"][2]["tool_call_id"] == "toolu_1"
        assert upstream["messages"][3]["tool_call_id"] == "toolu_2"
        trailing = upstream["messages"][4]
        assert trailing["role"] == "user"
        assert trailing["content"][0]["text"] == "meanwhile"

    def test_tool_result_search_result_part_is_flattened(self, anthropic_client):
        RecordingBackend.bodies.clear()

        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[
                {"role": "user", "content": "Call lookup"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [{
                            "type": "search_result",
                            "source": "kb://timeouts",
                            "title": "Timeout KB",
                            "content": [{"type": "text", "text": "Timeouts default to 30 seconds."}],
                        }],
                    }],
                },
            ],
        )

        assert response.content[0].text == "4"
        [upstream] = RecordingBackend.bodies
        tool_message = upstream["messages"][2]
        assert tool_message["role"] == "tool"
        assert tool_message["content"] == (
            'Search result: "Timeout KB"\nSource: "kb://timeouts"\nContent:\nTimeouts default to 30 seconds.'
        )

    def test_tool_result_document_part_is_flattened(self, anthropic_client):
        RecordingBackend.bodies.clear()

        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[
                {"role": "user", "content": "Call lookup"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [{
                            "type": "document",
                            "title": "Nested Doc",
                            "source": {"type": "content", "content": [{"type": "text", "text": "Nested document fact."}]},
                        }],
                    }],
                },
            ],
        )

        assert response.content[0].text == "4"
        [upstream] = RecordingBackend.bodies
        tool_message = upstream["messages"][2]
        assert tool_message["role"] == "tool"
        assert tool_message["content"] == (
            'Document: "Nested Doc"\nContent:\nNested document fact.'
        )

    def test_tool_result_document_string_content_is_flattened(self, anthropic_client):
        # The ContentBlockSource schema allows `source.content` to be a
        # string as well as an array of text blocks; the string form is
        # valid client output and must translate, not fail closed.
        RecordingBackend.bodies.clear()

        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[
                {"role": "user", "content": "Call lookup"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [{
                            "type": "document",
                            "title": "Contract",
                            "source": {"type": "content", "content": "The full contract text."},
                        }],
                    }],
                },
            ],
        )

        assert response.content[0].text == "4"
        [upstream] = RecordingBackend.bodies
        tool_message = upstream["messages"][2]
        assert tool_message["role"] == "tool"
        assert tool_message["content"] == (
            'Document: "Contract"\nContent:\nThe full contract text.'
        )

    def test_tool_result_empty_document_part_is_rejected(self, anthropic_client):
        # A document part whose source carries nothing extractable flattens
        # to nothing; it must fail closed instead of silently disappearing
        # from the tool message.
        RecordingBackend.bodies.clear()

        with pytest.raises(BadRequestError) as excinfo:
            anthropic_client.messages.create(
                model=MODEL,
                max_tokens=64,
                messages=[
                    {"role": "user", "content": "Call lookup"},
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}],
                    },
                    {
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [{"type": "document", "source": {"type": "url", "url": ""}}],
                        }],
                    },
                ],
            )

        assert "document" in str(excinfo.value), "error message must name the document part"
        assert RecordingBackend.bodies == [], "rejected request must not reach the backend"

    def test_tool_result_document_base64_source_is_rejected(self, anthropic_client):
        # A base64 document source keeps only its media type when flattened,
        # dropping the encoded payload, so the part must fail closed instead
        # of forwarding a document label with no content.
        RecordingBackend.bodies.clear()

        with pytest.raises(BadRequestError) as excinfo:
            anthropic_client.messages.create(
                model=MODEL,
                max_tokens=64,
                messages=[
                    {"role": "user", "content": "Call lookup"},
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}],
                    },
                    {
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [{
                                "type": "document",
                                "title": "Contract",
                                "source": {
                                    "type": "base64",
                                    "media_type": "application/pdf",
                                    "data": "JVBERi0xLjcK",
                                },
                            }],
                        }],
                    },
                ],
            )

        assert "document" in str(excinfo.value), "error message must name the document part"
        assert RecordingBackend.bodies == [], "rejected request must not reach the backend"

    def test_tool_result_search_result_non_array_content_is_rejected(self, anthropic_client):
        # A string `content` carries text the flattener would silently drop
        # while keeping the title, so a present, non-null `content` must be
        # an array of text blocks.
        RecordingBackend.bodies.clear()

        with pytest.raises(BadRequestError) as excinfo:
            anthropic_client.messages.create(
                model=MODEL,
                max_tokens=64,
                messages=[
                    {"role": "user", "content": "Call lookup"},
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}],
                    },
                    {
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [{
                                "type": "search_result",
                                "title": "Timeout KB",
                                "content": "Timeouts default to 30 seconds.",
                            }],
                        }],
                    },
                ],
            )

        assert "search_result" in str(excinfo.value), "error message must name the search_result part"
        assert RecordingBackend.bodies == [], "rejected request must not reach the backend"

    def test_tool_result_document_source_field_is_rejected(self, anthropic_client):
        # A source-level field outside the variant's schema — a cache_control
        # marker, for example — is dropped by the flattener without the
        # prompt-caching allowlist ever seeing it, so it fails closed even
        # when the source otherwise carries valid text.
        RecordingBackend.bodies.clear()

        with pytest.raises(BadRequestError) as excinfo:
            anthropic_client.messages.create(
                model=MODEL,
                max_tokens=64,
                messages=[
                    {"role": "user", "content": "Call lookup"},
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}],
                    },
                    {
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [{
                                "type": "document",
                                "title": "Contract",
                                "source": {
                                    "type": "content",
                                    "content": [{"type": "text", "text": "Valid fact."}],
                                    "cache_control": {"type": "ephemeral"},
                                },
                            }],
                        }],
                    },
                ],
            )

        assert "document" in str(excinfo.value), "error message must name the document part"
        assert RecordingBackend.bodies == [], "rejected request must not reach the backend"

    def test_trailing_content_waits_for_consecutive_user_message_tool_results(self, anthropic_client):
        # Anthropic combines consecutive user messages into one turn, so a
        # client may return parallel tool results in two separate user
        # messages. Deferred trailing content may only appear as a user
        # message after the last tool reply of the group.
        RecordingBackend.bodies.clear()

        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[
                {"role": "user", "content": "Call lookup"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}},
                        {"type": "tool_use", "id": "toolu_2", "name": "lookup", "input": {}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "chart"},
                        {"type": "text", "text": "meanwhile"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_2",
                            "content": "ready",
                        },
                    ],
                },
            ],
        )

        assert response.content[0].text == "4"
        [upstream] = RecordingBackend.bodies
        roles = [message["role"] for message in upstream["messages"]]
        assert roles == ["user", "assistant", "tool", "tool", "user"], upstream["messages"]
        assert upstream["messages"][2]["tool_call_id"] == "toolu_1"
        assert upstream["messages"][3]["tool_call_id"] == "toolu_2"
        trailing = upstream["messages"][4]
        assert trailing["role"] == "user"
        assert trailing["content"][0]["text"] == "meanwhile"

    def test_empty_string_tool_arguments_become_empty_input(self, anthropic_client):
        RecordingBackend.bodies.clear()
        RecordingBackend.send_tool_reply_once = True
        RecordingBackend.tool_call_arguments = ""

        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[{"role": "user", "content": "Call lookup"}],
        )

        tool_use = next(block for block in response.content if block.type == "tool_use")
        assert tool_use.name == "lookup"
        assert tool_use.input == {}, (
            'empty-string arguments ("arguments":"") are absent arguments, per the '
            "vLLM tool parser / OpenAI streaming spec encoding, and must become input "
            "{} rather than failing as a 500"
        )
        assert response.stop_reason == "tool_use"

    def test_empty_citations_in_history_reach_the_backend(self, anthropic_client):
        RecordingBackend.bodies.clear()

        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[
                {"role": "user", "content": [{"type": "text", "text": "Hi", "citations": []}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Hello", "citations": []}]},
                {"role": "user", "content": "Continue"},
            ],
        )

        assert response.content[0].text == "4"
        [upstream] = RecordingBackend.bodies
        assert [message["content"] for message in upstream["messages"]] == ["Hi", "Hello", "Continue"]

    def test_unrepresentable_field_is_rejected_before_the_backend(self, anthropic_client):
        RecordingBackend.bodies.clear()

        with pytest.raises(BadRequestError) as excinfo:
            anthropic_client.messages.create(
                model=MODEL,
                max_tokens=64,
                service_tier="standard_only",
                messages=[{"role": "user", "content": "What is 2+2?"}],
            )

        assert "`service_tier` is not supported" in str(excinfo.value), "error message must name the unsupported service_tier field"
        assert RecordingBackend.bodies == [], "rejected request must not reach the backend"

    def test_matched_stop_sequence_is_reported(self, anthropic_client):
        RecordingBackend.bodies.clear()

        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            stop_sequences=[","],
            messages=[{"role": "user", "content": "Count: 1, 2, 3"}],
        )

        [upstream] = RecordingBackend.bodies
        assert upstream["stop"] == [","]
        assert response.stop_reason == "stop_sequence"
        assert response.stop_sequence == ","

    def test_long_stop_sequence_is_retained_end_to_end(self, anthropic_client):
        RecordingBackend.bodies.clear()
        stop_sequence = "s" * 253

        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            stop_sequences=[stop_sequence],
            messages=[{"role": "user", "content": "Stop after the marker"}],
        )

        [upstream] = RecordingBackend.bodies
        assert upstream["stop"] == [stop_sequence]
        assert response.stop_reason == "stop_sequence"
        assert response.stop_sequence == stop_sequence

    def test_stop_without_matched_sequence_is_end_turn(self, anthropic_client):
        RecordingBackend.bodies.clear()

        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[{"role": "user", "content": "What is 2+2?"}],
        )

        assert response.stop_reason == "end_turn"
        assert response.stop_sequence is None

    def test_upstream_reasoning_surfaces_as_a_thinking_block(self, anthropic_client):
        """Finite reasoning_content is surfaced, never silently dropped (#2047)."""
        RecordingBackend.reasoning_reply_once = True
        try:
            message = anthropic_client.messages.create(
                model=MODEL,
                max_tokens=64,
                messages=[{"role": "user", "content": "What is 2+2?"}],
            )
        finally:
            RecordingBackend.reasoning_reply_once = False

        assert [block.type for block in message.content] == ["thinking", "text"]
        thinking = message.content[0]
        assert thinking.thinking == "thinking it through"
        assert thinking.signature == "", "translated reasoning carries no signature"
        assert message.content[1].text == "4"

    def test_upstream_streaming_reasoning_surfaces_as_a_thinking_block(
        self, anthropic_client
    ):
        """Streaming reasoning_content is surfaced, never silently dropped (#2047)."""
        RecordingBackend.reasoning_stream_once = True
        try:
            with anthropic_client.messages.stream(
                model=MODEL,
                max_tokens=8192,
                messages=[{"role": "user", "content": "What is 2+2?"}],
            ) as stream:
                message = stream.get_final_message()
        finally:
            RecordingBackend.reasoning_stream_once = False

        assert [block.type for block in message.content] == ["thinking", "text"]
        assert message.content[0].thinking == "thinking it through"
        assert message.content[1].text == "4"
        assert message.stop_reason == "end_turn"

    @pytest.mark.parametrize("streaming", [False, True])
    def test_unsigned_thinking_can_be_replayed_with_a_tool_result(self, anthropic_client, streaming):
        RecordingBackend.bodies.clear()
        messages = [{"role": "user", "content": "Look up the answer."}]
        tools = [{"name": "lookup", "input_schema": {"type": "object"}}]
        RecordingBackend.send_tool_reply_once = True
        try:
            if streaming:
                RecordingBackend.reasoning_stream_once = True
                with anthropic_client.messages.stream(
                    model=MODEL, max_tokens=64, messages=messages, tools=tools
                ) as stream:
                    reply = stream.get_final_message()
            else:
                RecordingBackend.reasoning_reply_once = True
                reply = anthropic_client.messages.create(
                    model=MODEL, max_tokens=64, messages=messages, tools=tools
                )
        finally:
            RecordingBackend.reasoning_reply_once = False
            RecordingBackend.reasoning_stream_once = False
            RecordingBackend.send_tool_reply_once = False

        thinking, tool_use = reply.content
        assert thinking.type == "thinking" and thinking.signature == ""
        assert tool_use.type == "tool_use"

        raw = anthropic_client.messages.with_raw_response.create(
            model=MODEL,
            max_tokens=64,
            tools=tools,
            messages=[
                *messages,
                {
                    "role": "assistant",
                    "content": [block.model_dump(exclude_none=True) for block in reply.content],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": tool_use.id, "content": "4"}
                    ],
                },
            ],
        )

        assert DEGRADED_HEADER not in raw.http_response.headers
        assert raw.parse().content[0].text == "4"
        assert RecordingBackend.bodies[-1]["messages"] == [
            {"role": "user", "content": "Look up the answer."},
            {
                "role": "assistant",
                "reasoning": "thinking it through",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "4"},
        ]

    def test_chat_completions_field_whose_output_is_discarded_is_rejected(
        self, anthropic_client
    ):
        RecordingBackend.bodies.clear()

        with pytest.raises(BadRequestError) as excinfo:
            anthropic_client.messages.create(
                model=MODEL,
                max_tokens=64,
                extra_body={"moderation": {"input": True, "output": True}},
                messages=[{"role": "user", "content": "What is 2+2?"}],
            )

        assert "`moderation` is not supported" in str(excinfo.value), "error message must name the unsupported moderation field"
        assert RecordingBackend.bodies == [], "rejected request must not reach the backend"


class TestResponseUsage:
    def test_usage_carries_null_output_tokens_details(self, anthropic_client):
        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=64,
            messages=[{"role": "user", "content": "What is 2+2?"}],
        )

        # The pinned Messages schema requires the key; the SDK defaults a missing
        # key to None too, so check the wire payload actually carried it.
        assert "output_tokens_details" in response.usage.model_fields_set
        assert response.usage.output_tokens_details is None


    def test_cache_writes_map_to_cache_creation_input_tokens(self, anthropic_client):
        RecordingBackend.cache_write_reply_once = True
        try:
            response = anthropic_client.messages.create(
                model=MODEL,
                max_tokens=64,
                messages=[{"role": "user", "content": "What is 2+2?"}],
            )
        finally:
            RecordingBackend.cache_write_reply_once = False

        assert response.usage.cache_creation_input_tokens == 30
        assert response.usage.cache_read_input_tokens == 60
        assert response.usage.input_tokens == 10, "input_tokens excludes cache reads and writes"

    def test_streaming_cache_writes_map_to_cache_creation_input_tokens(self, anthropic_client):
        RecordingBackend.cache_write_stream_once = True
        try:
            with anthropic_client.messages.stream(
                model=MODEL, max_tokens=64,
                messages=[{"role": "user", "content": "hello"}],
            ) as stream:
                start_usage = None
                for event in stream:
                    if event.type == "message_start":
                        start_usage = event.message.usage
                final_usage = stream.get_final_message().usage
        finally:
            RecordingBackend.cache_write_stream_once = False

        assert start_usage is not None, "stream must open with message_start"
        assert start_usage.cache_creation_input_tokens == 30
        assert start_usage.input_tokens == 10
        assert final_usage.cache_creation_input_tokens == 30
        assert final_usage.cache_read_input_tokens == 60
        assert final_usage.input_tokens == 10


class TestResponseValidation:
    @pytest.mark.parametrize("stream", [False, True])
    def test_unrecognized_upstream_error_type_is_normalized(self, anthropic_client, stream):
        RecordingBackend.error_response_once = True
        try:
            with pytest.raises(APIStatusError) as excinfo:
                anthropic_client.messages.create(
                    model=MODEL,
                    stream=stream,
                    max_tokens=64,
                    messages=[{"role": "user", "content": "Hi"}],
                )
        finally:
            RecordingBackend.error_response_once = False

        error = excinfo.value
        assert error.body["error"]["message"] == "stubbed upstream failure"
        assert error.status_code == 500, "an unrecognized upstream error must surface as HTTP 500"
        assert error.body["error"]["type"] == "api_error", "the Anthropic error type must normalize to api_error"

    @pytest.mark.parametrize("kind", ["finish_reason", "refusal"])
    def test_untranslatable_success_fails_closed(
        self, anthropic_client, proxy_process, kind
    ):
        RecordingBackend.untranslatable_reply_once = kind
        try:
            with pytest.raises(
                (APIStatusError, json.JSONDecodeError, APIConnectionError)
            ) as excinfo:
                anthropic_client.messages.create(
                    model=MODEL,
                    max_tokens=64,
                    messages=[{"role": "user", "content": "Hi"}],
                )
        finally:
            RecordingBackend.untranslatable_reply_once = None

        error = excinfo.value
        if isinstance(error, APIStatusError):
            assert error.status_code == 500
            assert error.body["type"] == "error"
            assert error.body["error"]["type"] == "api_error"
        elif isinstance(error, json.JSONDecodeError):
            # A response-body rejection can abort after 200 headers have been
            # sent. The SDK then fails to parse the empty, aborted body.
            assert error.doc == ""
        else:
            # praxis 0.7.4 aborts a rejected response after the 200 headers are
            # committed by closing the connection mid-body instead of flushing an
            # empty terminal chunk; the SDK surfaces that as a connection error.
            # Still fail-closed: the client never receives a usable translation.
            assert isinstance(error, APIConnectionError)
            # A proxy crash would raise the same SDK exception, so confirm the
            # proxy is still running — the abort must be a deliberate reset.
            assert proxy_process["proxy"].poll() is None, (
                "the proxy must stay alive while it aborts the committed "
                "200 response body"
            )


class TestStreamingResponseValidation:
    @pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"])
    @pytest.mark.parametrize(
        "prefix,split", [(b"", 0), *[(b"\xef\xbb\xbf", split) for split in range(4)]]
    )
    def test_leading_bom_preserves_text_before_completion(self, anthropic_client, prefix, split, ending):
        RecordingBackend.bodies.clear()
        RecordingBackend.bom_finish_gate.clear()
        RecordingBackend.bom_stream_once = (prefix, split, ending)
        try:
            with anthropic_client.messages.stream(
                model=MODEL, max_tokens=64,
                messages=[{"role": "user", "content": "hello"}],
            ) as stream:
                events = []
                for event in stream:
                    events.append(event)
                    if event.type == "content_block_delta" and event.delta.type == "text_delta":
                        assert event.delta.text == "First", (
                            "the opening text must arrive before upstream completion"
                        )
                        RecordingBackend.bom_finish_gate.set()
                        break
                events.extend(stream)
                text = "".join(
                    event.delta.text for event in events
                    if event.type == "content_block_delta" and event.delta.type == "text_delta"
                )
                message = stream.get_final_message()
            assert text == "First\ufeff Second", "only the opening BOM may be removed"
            assert events[0].type == "message_start"
            assert events[-1].type == "message_stop"
            assert message.stop_reason == "end_turn"
            [upstream] = RecordingBackend.bodies
            assert upstream["stream"] is True
        finally:
            RecordingBackend.bom_finish_gate.set()
            RecordingBackend.bom_stream_once = None

    def test_fragmented_utf8_crlf_stream(self, anthropic_client):
        """The SDK must receive the translated text before the upstream finishes."""
        RecordingBackend.fragmented_finish_gate.clear()
        RecordingBackend.fragmented_stream_once = True
        try:
            with anthropic_client.messages.stream(
                model=MODEL, max_tokens=8192,
                messages=[{"role": "user", "content": "hello"}],
            ) as stream:
                chunks = iter(stream.text_stream)
                first = next(chunks)
                assert first
                RecordingBackend.fragmented_finish_gate.set()
                text = first + "".join(chunks)
                message = stream.get_final_message()
            assert text == "é🌍" * 2048
            assert message.stop_reason == "end_turn"
        finally:
            RecordingBackend.fragmented_finish_gate.set()
            RecordingBackend.fragmented_stream_once = False

    def test_message_start_reports_usage_from_first_chunk(self, anthropic_client):
        # A prompt token count delivered before content generation begins must
        # reach `message_start` instead of a false zero: cached tokens are
        # excluded from `input_tokens` and reported as cache reads, matching
        # the terminal delta's semantics.
        RecordingBackend.usage_first_chunk_stream_once = True
        try:
            with anthropic_client.messages.stream(
                model=MODEL, max_tokens=64,
                messages=[{"role": "user", "content": "hello"}],
            ) as stream:
                start_usage = None
                delta_usage = None
                for event in stream:
                    if event.type == "message_start":
                        start_usage = event.message.usage
                    elif event.type == "message_delta":
                        delta_usage = event.usage
                message = stream.get_final_message()
        finally:
            RecordingBackend.usage_first_chunk_stream_once = False

        assert start_usage is not None, "stream must open with message_start"
        assert start_usage.input_tokens == 8, (
            "message_start must report the non-cached prompt token count: "
            f"{start_usage.input_tokens} != 13 - 5"
        )
        assert start_usage.cache_read_input_tokens == 5
        assert start_usage.output_tokens == 0
        assert delta_usage is not None, "stream must close with message_delta"
        assert delta_usage.input_tokens == 14, (
            "the final usage chunk must supersede the opening counts: "
            f"{delta_usage.input_tokens} != 20 - 6"
        )
        assert delta_usage.cache_read_input_tokens == 6
        assert delta_usage.output_tokens == 2
        assert message.usage.output_tokens == 2

    def test_usage_after_first_chunk_waits_for_message_delta(self, anthropic_client):
        # A role-only first chunk emits message_start immediately; prompt usage
        # arriving in a later chunk — even before the first text delta — can
        # only surface in the final message_delta.
        RecordingBackend.late_usage_stream_once = True
        try:
            with anthropic_client.messages.stream(
                model=MODEL, max_tokens=64,
                messages=[{"role": "user", "content": "hello"}],
            ) as stream:
                start_usage = None
                delta_usage = None
                for event in stream:
                    if event.type == "message_start":
                        start_usage = event.message.usage
                    elif event.type == "message_delta":
                        delta_usage = event.usage
        finally:
            RecordingBackend.late_usage_stream_once = False

        assert start_usage is not None, "stream must open with message_start"
        assert start_usage.input_tokens == 0, (
            "message_start is already emitted when later usage arrives"
        )
        assert delta_usage is not None, "stream must close with message_delta"
        assert delta_usage.input_tokens == 14, (
            "the late usage chunk must reach message_delta via the final counts"
        )
        assert delta_usage.output_tokens == 2
        # The final usage object reports no cached tokens, so the late usage
        # chunk's cache count must not be applied to the final prompt count.
        assert delta_usage.cache_read_input_tokens is None, (
            "usage state must be replaced per usage object, not merged"
        )

    def test_final_usage_clearing_start_cache_resets_sdk_usage(self, anthropic_client):
        # The opening usage carries a cached-token detail and the final usage
        # does not, so the terminal delta must clear the cache count with an
        # explicit zero: SDK accumulation keeps the message_start count when a
        # delta omits one, so a null would leave the stale value in the final
        # message and overcount input tokens.
        RecordingBackend.cleared_cache_stream_once = True
        try:
            with anthropic_client.messages.stream(
                model=MODEL, max_tokens=64,
                messages=[{"role": "user", "content": "hello"}],
            ) as stream:
                start_usage = None
                delta_usage = None
                for event in stream:
                    if event.type == "message_start":
                        start_usage = event.message.usage
                    elif event.type == "message_delta":
                        delta_usage = event.usage
                final_usage = stream.get_final_message().usage
        finally:
            RecordingBackend.cleared_cache_stream_once = False

        assert start_usage is not None, "stream must open with message_start"
        assert start_usage.input_tokens == 8
        assert start_usage.cache_read_input_tokens == 5
        assert delta_usage is not None, "stream must close with message_delta"
        assert delta_usage.input_tokens == 20
        assert delta_usage.cache_read_input_tokens == 0, (
            "a cleared cache count must be an explicit zero, not null"
        )
        assert final_usage.input_tokens == 20
        assert final_usage.cache_read_input_tokens == 0, (
            "the SDK-accumulated final message must not retain the opening "
            f"cache count: {final_usage.cache_read_input_tokens} != 0"
        )
        assert final_usage.output_tokens == 2

    def test_message_start_usage_stays_zero_without_upstream_usage(self, anthropic_client):
        # A stream that carries no usage until the final chunk must report
        # schema-valid zeros in `message_start`: the pinned Anthropic schema
        # requires non-nullable integer token counts, so an unknown count has
        # no representation other than 0.
        RecordingBackend.plain_stream_once = True
        try:
            with anthropic_client.messages.stream(
                model=MODEL, max_tokens=64,
                messages=[{"role": "user", "content": "hello"}],
            ) as stream:
                start_usage = None
                delta_usage = None
                for event in stream:
                    if event.type == "message_start":
                        start_usage = event.message.usage
                    elif event.type == "message_delta":
                        delta_usage = event.usage
        finally:
            RecordingBackend.plain_stream_once = False

        assert start_usage is not None, "stream must open with message_start"
        assert start_usage.input_tokens == 0
        assert start_usage.output_tokens == 0
        assert delta_usage is not None, "stream must close with message_delta"
        assert delta_usage.input_tokens == 14, (
            "the final usage chunk must still reach message_delta"
        )

    def test_long_matched_stop_sequence_is_reported(self, anthropic_client):
        RecordingBackend.bodies.clear()
        stop_sequence = "s" * 300
        RecordingBackend.matched_stop_stream_once = stop_sequence

        try:
            with anthropic_client.messages.stream(
                model=MODEL,
                max_tokens=64,
                stop_sequences=[stop_sequence],
                messages=[{"role": "user", "content": "Stop after the marker"}],
            ) as stream:
                message = stream.get_final_message()
        finally:
            RecordingBackend.matched_stop_stream_once = None

        assert message.stop_reason == "stop_sequence"
        assert message.stop_sequence == stop_sequence
        [upstream] = RecordingBackend.bodies
        assert upstream["stop"] == [stop_sequence], (
            "the streaming request must forward the client stop sequence upstream"
        )

    def test_named_tool_with_stop_finish_reason_reports_tool_use(
        self, anthropic_client
    ):
        """Preserve named-tool semantics when the upstream terminates with stop."""
        RecordingBackend.bodies.clear()
        RecordingBackend.named_tool_finish_gate.clear()
        RecordingBackend.untranslatable_stream_once = "tool_use_stop"
        try:
            with anthropic_client.messages.stream(
                model=MODEL,
                max_tokens=64,
                messages=[{"role": "user", "content": "Use the weather tool"}],
                tools=[{
                    "name": "get_weather",
                    "description": "Get the weather for a city.",
                    "input_schema": {"type": "object", "properties": {}},
                }],
                tool_choice={"type": "tool", "name": "get_weather"},
            ) as stream:
                events = []
                tool_received = threading.Event()

                def collect_stream() -> None:
                    """Collect SDK events and signal when the tool block arrives."""
                    for event in stream:
                        events.append(event)
                        if (
                            event.type == "content_block_start"
                            and event.content_block.type == "tool_use"
                        ):
                            tool_received.set()

                consumer = threading.Thread(target=collect_stream, daemon=True)
                consumer.start()
                delivered_before_finish = tool_received.wait(timeout=5)
                RecordingBackend.named_tool_finish_gate.set()
                consumer.join(timeout=5)

                assert delivered_before_finish, (
                    "the SDK must receive the tool block before upstream completion"
                )
                assert not consumer.is_alive(), (
                    "the SDK stream must complete after the terminal events are released"
                )
        finally:
            RecordingBackend.named_tool_finish_gate.set()
            RecordingBackend.untranslatable_stream_once = None

        tool_use = next(
            event.content_block
            for event in events
            if event.type == "content_block_start"
            and event.content_block.type == "tool_use"
        )
        assert tool_use.name == "get_weather", "the named tool must be preserved in the response"
        [upstream] = RecordingBackend.bodies
        assert upstream["tool_choice"] == {
            "type": "function",
            "function": {"name": "get_weather"},
        }, "the named Anthropic tool choice must be translated to Chat Completions"
        message_delta = next(event for event in events if event.type == "message_delta")
        assert message_delta.delta.stop_reason == "tool_use", (
            "a tool call with an upstream stop finish reason must report tool_use"
        )
        assert any(event.type == "message_stop" for event in events), (
            "a completed streaming response must emit message_stop"
        )

    def test_many_tool_calls_preserve_all_content_block_stops(self, anthropic_client):
        RecordingBackend.bodies.clear()
        RecordingBackend.many_tool_calls_stream_once = True

        try:
            with anthropic_client.messages.stream(
                model=MODEL,
                max_tokens=64,
                messages=[{"role": "user", "content": "Call the tools"}],
            ) as stream:
                events = list(stream)
        finally:
            RecordingBackend.many_tool_calls_stream_once = False

        start_events = [
            event for event in events if event.type == "content_block_start"
        ]
        start_indices = [event.index for event in start_events]
        stop_indices = [
            event.index for event in events if event.type == "content_block_stop"
        ]
        expected_indices = list(range(64))
        assert start_indices == expected_indices, (
            "all 64 tool blocks must start once in block-index order"
        )
        assert all(event.content_block.type == "tool_use" for event in start_events), (
            "all 64 started content blocks must be tool_use blocks"
        )
        assert stop_indices == expected_indices, (
            "all 64 tool blocks must stop once in block-index order"
        )
        block_stop_positions = [
            index for index, event in enumerate(events)
            if event.type == "content_block_stop"
        ]
        message_stop_positions = [
            index for index, event in enumerate(events) if event.type == "message_stop"
        ]
        message_delta_positions = [
            index for index, event in enumerate(events) if event.type == "message_delta"
        ]
        assert len(message_stop_positions) == 1, (
            "a completed stream must emit exactly one message_stop"
        )
        assert message_delta_positions, "a completed stream must emit message_delta"
        assert max(block_stop_positions) < message_delta_positions[0], (
            "every content_block_stop must precede the first message_delta"
        )
        assert message_delta_positions[-1] < message_stop_positions[0], (
            "message_stop must follow the last message_delta"
        )

    def test_invalid_tool_id_aborts_incomplete_stream(self, anthropic_client):
        RecordingBackend.bodies.clear()
        events = []

        with pytest.raises(APIStatusError) as excinfo:
            with anthropic_client.messages.stream(
                model=MODEL,
                max_tokens=64,
                messages=[{"role": "user", "content": "Use the weather tool"}],
            ) as stream:
                events.extend(stream)

        error = excinfo.value
        assert error.body.get("type") == "error", "error envelope type must be error"
        assert error.body.get("error", {}).get("type") == "api_error", "error envelope error type must be api_error"
        assert (
            error.body.get("error", {}).get("message")
            == "upstream response could not be transformed. Ask your platform administrator to check "
            "whether the Chat Completions backend returns valid streaming choices and tool calls."
        ), "error message must report the failed transformation"
        assert not any(event.type == "message_stop" for event in events), "aborted stream must not emit message_stop"
        assert not any(
            event.type == "content_block_start"
            and event.content_block.type == "tool_use"
            for event in events
        ), "aborted stream must not start a tool_use block"
        [upstream] = RecordingBackend.bodies
        assert upstream["stream"] is True, "forwarded request must have been a stream"

    @pytest.mark.parametrize("kind", ["refusal", "content_filter"])
    def test_untranslatable_outcome_terminates_stream(self, anthropic_client, kind):
        RecordingBackend.bodies.clear()
        RecordingBackend.untranslatable_stream_once = kind
        events = []
        try:
            with pytest.raises(APIStatusError) as excinfo:
                with anthropic_client.messages.stream(
                    model=MODEL,
                    max_tokens=64,
                    messages=[{"role": "user", "content": "Hi"}],
                ) as stream:
                    events.extend(stream)
        finally:
            RecordingBackend.untranslatable_stream_once = None

        error = excinfo.value
        assert error.body.get("type") == "error", (
            f"{kind} must use the Anthropic error envelope"
        )
        assert error.body.get("error", {}).get("type") == "api_error", (
            f"{kind} must surface as an Anthropic api_error"
        )
        assert not any(event.type == "message_stop" for event in events), (
            f"{kind} must terminate without message_stop"
        )
        [upstream] = RecordingBackend.bodies
        assert upstream["stream"] is True, (
            f"{kind} must be exercised through a forwarded streaming request"
        )

    def test_mid_stream_error_object_terminates_stream(self, anthropic_client):
        RecordingBackend.bodies.clear()
        RecordingBackend.mid_stream_error_once = {
            "message": "upstream model crashed",
            "type": "rate_limit_error",
        }
        events = []
        try:
            with pytest.raises(APIStatusError) as excinfo:
                with anthropic_client.messages.stream(
                    model=MODEL,
                    max_tokens=64,
                    messages=[{"role": "user", "content": "Hi"}],
                ) as stream:
                    events.extend(stream)
        finally:
            RecordingBackend.mid_stream_error_once = None

        error = excinfo.value
        assert error.body.get("type") == "error", "the error event needs the Anthropic envelope"
        assert error.body.get("error", {}).get("type") == "rate_limit_error", (
            "the upstream error category must reach the client"
        )
        assert error.body.get("error", {}).get("message") == "upstream model crashed", (
            "the upstream error message must reach the client"
        )
        assert not any(event.type == "message_stop" for event in events), (
            "a failed generation must terminate without message_stop"
        )
        [upstream] = RecordingBackend.bodies
        assert upstream["stream"] is True, (
            "the error must be exercised through a forwarded streaming request"
        )

    def test_empty_stream_response_emits_error(self, anthropic_client):
        RecordingBackend.bodies.clear()
        RecordingBackend.empty_stream_response_once = True
        try:
            with pytest.raises(APIStatusError) as excinfo:
                anthropic_client.messages.create(
                    model=MODEL,
                    max_tokens=64,
                    stream=True,
                    messages=[{"role": "user", "content": "Hi"}],
                )
        finally:
            RecordingBackend.empty_stream_response_once = False

        error = excinfo.value
        assert error.status_code == 502, (
            "empty stream response should produce a 502"
        )
        assert error.body.get("type") == "error", (
            "empty stream response must use the Anthropic error envelope"
        )
        assert "upstream stream ended before delivering any content" in (
            error.body.get("error", {}).get("message", "")
        ), "error message should describe the empty response"

    def test_eof_without_done_after_content_emits_terminal_error(
        self, anthropic_client, proxy_process
    ):
        RecordingBackend.bodies.clear()
        RecordingBackend.eof_without_done_stream_once = True
        events = []
        try:
            with (
                pytest.raises(APIStatusError) as excinfo,
                anthropic_client.messages.stream(
                    model=MODEL,
                    max_tokens=64,
                    messages=[{"role": "user", "content": "Hi"}],
                ) as stream,
            ):
                events.extend(stream)
        finally:
            RecordingBackend.eof_without_done_stream_once = False

        error = excinfo.value
        assert error.body.get("type") == "error", (
            "error envelope type must be 'error'"
        )
        assert error.body.get("error", {}).get("type") == "api_error", (
            "error type must be 'api_error'"
        )
        assert "upstream stream ended without a terminal event" in (
            error.body.get("error", {}).get("message", "")
        ), "error message should indicate the missing terminal event"

        # The stream delivered the injected "partial" content before the error.
        deltas = [
            e for e in events
            if getattr(e, "type", None) == "content_block_delta"
        ]
        assert deltas, "stream must deliver a content delta before the terminal error"
        assert any(
            getattr(d, "delta", None) and getattr(d.delta, "text", None) == "partial"
            for d in deltas
        ), "content delta must carry the injected 'partial' text"
        # Exactly-one-error is pinned by the messages/eof-without-done-stream
        # synthetic fixture's ordered frame list; pytest.raises can only
        # observe "at least one" since the SDK stops at the first error.

        proxy = proxy_process.get("proxy")
        if proxy is not None:
            assert proxy.poll() is None, (
                "proxy must stay up after a truncated upstream stream"
            )


DEGRADED_HEADER = "x-degraded-features"


class TestOperatorApprovedDegradation:
    """`allow_lossy_features` degrades the listed features instead of a 400."""

    def test_prompt_caching_is_degraded_and_reported(self, degrading_client):
        RecordingBackend.bodies.clear()

        raw = degrading_client.messages.with_raw_response.create(
            model=MODEL,
            max_tokens=64,
            system=[{"type": "text", "text": "Be brief", "cache_control": {"type": "ephemeral"}}],
            messages=[{
                "role": "user",
                "content": [{"type": "text", "text": "What is 2+2?", "cache_control": {"type": "ephemeral"}}],
            }],
        )

        assert raw.http_response.status_code == 200
        assert "prompt_caching" in raw.http_response.headers.get(DEGRADED_HEADER, "")
        message = raw.parse()
        assert message.content[0].text == "4"

        [upstream] = RecordingBackend.bodies
        serialized = json.dumps(upstream)
        assert "cache_control" not in serialized, f"cache_control must be stripped: {serialized}"
        # The prompt content survives the degradation.
        assert any(m["role"] == "system" and m["content"] == "Be brief" for m in upstream["messages"])

    def test_tool_result_nested_cache_markers_are_degraded_and_reported(self, degrading_client):
        RecordingBackend.bodies.clear()

        raw = degrading_client.messages.with_raw_response.create(
            model=MODEL,
            max_tokens=64,
            messages=[
                {"role": "user", "content": "Call lookup"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [
                            {
                                "type": "search_result",
                                "title": "Timeout KB",
                                "content": [
                                    {"type": "text", "text": "Timeouts default to 30 seconds.", "cache_control": {"type": "ephemeral"}},
                                ],
                            },
                            {
                                "type": "document",
                                "title": "Nested Doc",
                                "source": {
                                    "type": "content",
                                    "content": [
                                        {"type": "text", "text": "Nested fact.", "cache_control": {"type": "ephemeral"}},
                                    ],
                                },
                            },
                        ],
                    }],
                },
            ],
        )

        assert raw.http_response.status_code == 200
        assert "prompt_caching" in raw.http_response.headers.get(DEGRADED_HEADER, "")
        message = raw.parse()
        assert message.content[0].text == "4"

        [upstream] = RecordingBackend.bodies
        serialized = json.dumps(upstream)
        assert "cache_control" not in serialized, f"nested markers must be stripped: {serialized}"
        tool_message = upstream["messages"][2]
        assert tool_message["content"] == (
            'Search result: "Timeout KB"\nContent:\nTimeouts default to 30 seconds.\n'
            'Document: "Nested Doc"\nContent:\nNested fact.'
        )

    def test_tool_result_nested_block_citations_are_rejected(self, anthropic_client):
        # A citations config on a nested search_result text block is dropped
        # by the flattener, so it must fail closed instead.
        RecordingBackend.bodies.clear()

        with pytest.raises(BadRequestError) as excinfo:
            anthropic_client.messages.create(
                model=MODEL,
                max_tokens=64,
                messages=[
                    {"role": "user", "content": "Call lookup"},
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}],
                    },
                    {
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [{
                                "type": "search_result",
                                "title": "Timeout KB",
                                "content": [
                                    {"type": "text", "text": "Timeouts default to 30 seconds.", "citations": []},
                                    {
                                        "type": "text",
                                        "text": "Cited fact.",
                                        "citations": [{"type": "char_location", "cited_text": "t", "start_index": 0, "end_index": 1}],
                                    },
                                ],
                            }],
                        }],
                    },
                ],
            )

        assert "search_result" in str(excinfo.value), "error message must name the search_result part"
        assert RecordingBackend.bodies == [], "rejected request must not reach the backend"

    def test_extended_thinking_is_degraded_and_reported(self, degrading_client):
        RecordingBackend.bodies.clear()

        raw = degrading_client.messages.with_raw_response.create(
            model=MODEL,
            max_tokens=2048,
            thinking={"type": "enabled", "budget_tokens": 1024},
            messages=[{"role": "user", "content": "What is 2+2?"}],
        )

        assert raw.http_response.status_code == 200
        assert "extended_thinking" in raw.http_response.headers.get(DEGRADED_HEADER, "")
        message = raw.parse()
        assert message.content[0].text == "4"

        [upstream] = RecordingBackend.bodies
        assert "thinking" not in upstream, f"thinking must be stripped: {upstream}"

    def test_both_features_reported_together(self, degrading_client):
        RecordingBackend.bodies.clear()

        raw = degrading_client.messages.with_raw_response.create(
            model=MODEL,
            max_tokens=2048,
            thinking={"type": "enabled", "budget_tokens": 1024},
            system=[{"type": "text", "text": "Be brief", "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": "What is 2+2?"}],
        )

        assert raw.http_response.status_code == 200
        reported = raw.http_response.headers.get(DEGRADED_HEADER, "")
        assert "prompt_caching" in reported and "extended_thinking" in reported, reported

    @pytest.mark.parametrize("leading", [False, True])
    def test_mid_conversation_system_is_folded_and_reported(self, degrading_client, leading):
        RecordingBackend.bodies.clear()

        # Claude Code sends a text-only `system` message after the first user
        # turn; vLLM chat templates reject it ("System message must be at the
        # beginning"), so the allowlisted fold moves it into the single
        # leading system message.
        raw = degrading_client.messages.with_raw_response.create(
            model=MODEL,
            max_tokens=64,
            system="Be brief",
            messages=[
                *([{"role": "system", "content": "Keep instruction order."}] if leading else []),
                {"role": "user", "content": "What is 2+2?"},
                {"role": "system", "content": "Answer tersely."},
            ],
        )

        assert raw.http_response.status_code == 200
        assert "mid_conversation_system" in raw.http_response.headers.get(DEGRADED_HEADER, "")
        message = raw.parse()
        assert message.content[0].text == "4"

        [upstream] = RecordingBackend.bodies
        system_messages = [m for m in upstream["messages"] if m["role"] == "system"]
        assert system_messages == [
            {
                "role": "system",
                "content": (
                    "Be brief\n\n"
                    + ("Keep instruction order.\n\n" if leading else "")
                    + "Answer tersely."
                ),
            }
        ], f"the fold must merge into one leading system message: {upstream['messages']}"

    def test_streaming_request_is_degraded_and_reported(self, degrading_client):
        RecordingBackend.bodies.clear()

        # The degraded-feature header is set in the response-header phase, before
        # the body streams, so it is observable on a streaming response even
        # though this backend's stream aborts mid-body.
        with degrading_client.messages.with_streaming_response.create(
            model=MODEL,
            # `budget_tokens` must stay below `max_tokens` per the Anthropic schema.
            max_tokens=2048,
            thinking={"type": "enabled", "budget_tokens": 1024},
            messages=[{"role": "user", "content": "Use the weather tool"}],
            stream=True,
        ) as response:
            assert response.status_code == 200
            assert "extended_thinking" in response.headers.get(DEGRADED_HEADER, "")

        [upstream] = RecordingBackend.bodies
        assert upstream["stream"] is True, "forwarded request must have been a stream"
        assert "thinking" not in upstream, f"thinking must be stripped from the streamed request: {upstream}"

    def test_malformed_cache_control_is_still_rejected(self, degrading_client):
        RecordingBackend.bodies.clear()

        with pytest.raises(BadRequestError) as excinfo:
            degrading_client.messages.create(
                model=MODEL,
                max_tokens=64,
                system=[{"type": "text", "text": "Be brief", "cache_control": {"type": "persistent"}}],
                messages=[{"role": "user", "content": "What is 2+2?"}],
            )

        assert excinfo.value.status_code == 400
        assert RecordingBackend.bodies == [], "a malformed marker must not reach the backend"

    def test_unlisted_feature_is_still_rejected(self, degrading_client):
        RecordingBackend.bodies.clear()

        with pytest.raises(BadRequestError) as excinfo:
            degrading_client.messages.create(
                model=MODEL,
                max_tokens=64,
                service_tier="standard_only",
                messages=[{"role": "user", "content": "What is 2+2?"}],
            )

        assert "`service_tier` is not supported" in str(excinfo.value)
        assert RecordingBackend.bodies == [], "an unlisted feature must still fail closed"

    def test_requests_without_lossy_features_report_no_header(self, degrading_client):
        RecordingBackend.bodies.clear()

        raw = degrading_client.messages.with_raw_response.create(
            model=MODEL,
            max_tokens=64,
            messages=[{"role": "user", "content": "What is 2+2?"}],
        )

        assert raw.http_response.status_code == 200
        assert DEGRADED_HEADER not in raw.http_response.headers, "a clean request must not be flagged as degraded"

    def test_empty_context_management_is_served_as_a_no_op(self, degrading_client):
        RecordingBackend.bodies.clear()

        # `edits` is optional in the Anthropic schema, so an empty
        # `context_management` is a valid no-op: it is stripped and served, not
        # rejected, and removing a no-op is not itself a degradation.
        raw = degrading_client.messages.with_raw_response.create(
            model=MODEL,
            max_tokens=64,
            messages=[{"role": "user", "content": "What is 2+2?"}],
            extra_body={"context_management": {}},
        )

        assert raw.http_response.status_code == 200
        assert DEGRADED_HEADER not in raw.http_response.headers, "an empty context_management is a no-op, not a degradation"
        [upstream] = RecordingBackend.bodies
        assert "context_management" not in upstream, f"empty context_management must be stripped: {upstream}"

    def test_malformed_clear_thinking_keep_is_still_rejected(self, degrading_client):
        RecordingBackend.bodies.clear()

        # The `keep` union carries no null, so an explicit null is malformed and
        # must fail closed rather than be stripped as a clean degradation.
        with pytest.raises(BadRequestError) as excinfo:
            degrading_client.messages.create(
                model=MODEL,
                max_tokens=64,
                messages=[{"role": "user", "content": "What is 2+2?"}],
                extra_body={"context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": None}]}},
            )

        assert excinfo.value.status_code == 400
        assert "context_management" in str(excinfo.value)
        assert RecordingBackend.bodies == [], "a malformed edit must not reach the backend"



IMAGE_SOURCES = {
    "base64": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
    "url": {"type": "url", "url": "https://images.example.test/chart.png"},
}
EXPECTED_IMAGE_URLS = {
    "base64": "data:image/png;base64,iVBORw0KGgo=",
    "url": "https://images.example.test/chart.png",
}


def _message_image(source: dict) -> list[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "source": source},
                {"type": "text", "text": "Describe the chart."},
            ],
        }
    ]


def _tool_result_image(source: dict) -> list[dict]:
    return [
        {"role": "user", "content": "Plot the data."},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "call_1", "name": "plot", "input": {}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": [
                        {"type": "text", "text": "chart rendered"},
                        {"type": "image", "source": source},
                    ],
                }
            ],
        },
    ]


class TestSelectedClusterImagePolicy:
    """Image handling follows the routed cluster's declared input_modalities."""

    @pytest.mark.parametrize("source", IMAGE_SOURCES)
    def test_image_capable_cluster_receives_translated_image(self, anthropic_client, source):
        RecordingBackend.bodies.clear()

        anthropic_client.messages.create(
            model=MODEL, max_tokens=16, messages=_message_image(IMAGE_SOURCES[source])
        )

        assert len(RecordingBackend.bodies) == 1
        part = RecordingBackend.bodies[0]["messages"][0]["content"][0]
        assert part == {"type": "image_url", "image_url": {"url": EXPECTED_IMAGE_URLS[source]}}

    @pytest.mark.parametrize("source", IMAGE_SOURCES)
    def test_image_capable_cluster_rejects_tool_result_images(self, anthropic_client, source):
        # Nested tool_result images are never translated, even for a cluster
        # that declares image: a Chat Completions tool message cannot carry
        # them and promoting them loses their association with the tool result.
        RecordingBackend.bodies.clear()

        with pytest.raises(BadRequestError) as caught:
            anthropic_client.messages.create(
                model=MODEL, max_tokens=16, messages=_tool_result_image(IMAGE_SOURCES[source])
            )

        assert caught.value.body["error"]["type"] == "invalid_request_error"
        assert "tool_result" in caught.value.body["error"]["message"]
        assert RecordingBackend.bodies == [], "a rejected tool_result image must not reach the backend"

    @pytest.mark.parametrize("location", ["message", "tool_result"])
    @pytest.mark.parametrize("source", IMAGE_SOURCES)
    def test_text_only_cluster_rejects_images_before_backend(self, text_only_client, location, source):
        RecordingBackend.bodies.clear()
        build = _message_image if location == "message" else _tool_result_image

        with pytest.raises(BadRequestError) as caught:
            text_only_client.messages.create(model=MODEL, max_tokens=16, messages=build(IMAGE_SOURCES[source]))

        assert caught.value.body["type"] == "error"
        assert caught.value.body["error"]["type"] == "invalid_request_error"
        message = caught.value.body["error"]["message"]
        if location == "message":
            assert "selected backend" in message
        else:
            assert "tool_result" in message
        assert RecordingBackend.bodies == [], "a rejected image request must not reach the backend"

    def test_text_only_cluster_serves_text_requests(self, text_only_client):
        RecordingBackend.bodies.clear()

        text_only_client.messages.create(
            model=MODEL, max_tokens=16, messages=[{"role": "user", "content": "Describe a chart."}]
        )

        assert len(RecordingBackend.bodies) == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"] + sys.argv[1:]))
