# SPDX-License-Identifier: Apache-2.0
"""Exercise the SDK fixture's early-failure cleanup without model dependencies."""

import ast
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.request import Request, urlopen
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from types import SimpleNamespace
from typing import ClassVar
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "tests/integration/sdk/openai/test_openai_responses_vllm.py"


class FixtureCleanupTest(unittest.TestCase):
    def test_mock_stream_uses_separate_final_usage_chunk(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        fixture = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "nullable_function_tool_env")
        handler = next(n for n in fixture.body if isinstance(n, ast.ClassDef) and n.name == "StrictChatHandler")
        namespace = {"BaseHTTPRequestHandler": BaseHTTPRequestHandler, "ClassVar": ClassVar, "json": json}
        exec(compile(ast.Module(body=[handler], type_ignores=[]), str(SOURCE), "exec"), namespace)
        server = ThreadingHTTPServer(("127.0.0.1", 0), namespace[handler.name])
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            for stream in (False, True):
                with self.subTest(stream=stream):
                    body = {"tools": [{"type": "function", "function": {"name": "lookup"}}],
                            "stream": stream, "stream_options": {"include_usage": True}}
                    request = Request(f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                                      data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                    with urlopen(request, timeout=5) as response:
                        payload = response.read().decode()
                    if not stream:
                        self.assertEqual(json.loads(payload)["usage"]["total_tokens"], 2)
                        continue
                    events = [line.removeprefix("data: ") for line in payload.splitlines() if line.startswith("data: ")]
                    self.assertEqual(events[-1], "[DONE]")
                    chunks = [json.loads(event) for event in events[:-1]]
                    self.assertEqual(len(chunks), 3)
                    for chunk in chunks[:-1]:
                        self.assertIsNone(chunk["usage"])
                        self.assertTrue(chunk["choices"])
                    self.assertEqual(chunks[0]["choices"][0]["delta"]["content"], "Hello")
                    self.assertEqual(chunks[1]["choices"][0]["finish_reason"], "stop")
                    self.assertEqual(chunks[-1]["choices"], [])
                    self.assertEqual(chunks[-1]["usage"], {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
        finally:
            server.shutdown()
            worker.join()
            server.server_close()

    def test_server_closes_when_binary_lookup_or_launch_fails(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        fixture = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "nullable_function_tool_env")
        fixture.decorator_list = []
        for failure in ("lookup", "launch"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                servers, workers, finalizers = [], [], []

                def server(*args):
                    value = ThreadingHTTPServer(*args)
                    servers.append(value)
                    return value

                def worker(**kwargs):
                    value = threading.Thread(**kwargs)
                    workers.append(value)
                    return value

                def find_binary():
                    if failure == "lookup":
                        raise FileNotFoundError("missing binary")
                    return "non-executable-binary"

                def launch(*args, **kwargs):
                    raise PermissionError("non-executable binary")

                def persist(config):
                    path = Path(directory) / "proxy.yaml"
                    path.write_text(config)
                    return str(path)

                namespace = {"__file__": str(SOURCE), "ClassVar": ClassVar, "BaseHTTPRequestHandler": BaseHTTPRequestHandler,
                             "ThreadingHTTPServer": server, "threading": SimpleNamespace(Thread=worker),
                             "Path": Path, "os": os, "subprocess": SimpleNamespace(Popen=launch),
                             "_free_port": lambda: 12345, "_patch_store_backend": lambda text, _: text,
                             "_persist_config": persist, "_find_binary": find_binary}
                exec(compile(ast.Module(body=[fixture], type_ignores=[]), str(SOURCE), "exec"), namespace)
                generator = namespace[fixture.name](
                    SimpleNamespace(mktemp=lambda _: Path(directory)),
                    SimpleNamespace(addfinalizer=finalizers.append),
                )
                try:
                    with self.assertRaises((FileNotFoundError, PermissionError)):
                        next(generator)
                finally:
                    generator.close()
                    for finalizer in reversed(finalizers):
                        finalizer()
                self.assertEqual(len(servers), 1)
                self.assertEqual(servers[0].fileno(), -1)
                self.assertFalse(workers[0].is_alive())
                self.assertFalse(Path(directory, "proxy.yaml").exists())


if __name__ == "__main__":
    unittest.main()
