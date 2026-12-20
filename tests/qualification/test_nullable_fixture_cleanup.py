# SPDX-License-Identifier: Apache-2.0
"""Exercise the SDK fixture's early-failure cleanup without model dependencies."""

import ast
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
