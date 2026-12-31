"""Start the real MCP servers in ``mcp_sdk_server.py`` and read what they received."""

import json
import os
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path

SERVER_SCRIPT = Path(__file__).with_name("mcp_sdk_server.py")
# The first start may download the pinned MCP SDK.
START_TIMEOUT_SECS = 180
# Structured content of the weather server's ``get_report`` tool: about 5 KiB
# and 550 JSON nodes, shaped like a Kubernetes object.
WEATHER_REPORT = {
    "kind": "Deployment",
    "containers": [
        {"name": f"container-{i}", "image": "quay.io/example/app:v1", "ready": True, "restarts": 0}
        for i in range(60)
    ],
}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class McpSdkServer:
    """One ``mcp_sdk_server.py`` process: ``weather`` or ``clock``."""

    def __init__(self, name: str):
        self.port = _free_port()
        self._dir = tempfile.TemporaryDirectory(prefix=f"mcp-sdk-{name}-")
        self._requests = Path(self._dir.name) / "requests.jsonl"
        self._requests.touch()
        self._seen = 0
        self._output = Path(self._dir.name) / "server.log"
        with self._output.open("w") as output:
            self._process = subprocess.Popen(
                [
                    # `uv run` exports its own path to the test process.
                    os.environ.get("UV", "uv"), "run", "--script", str(SERVER_SCRIPT),
                    name, "--port", str(self.port), "--log", str(self._requests),
                ],
                stdout=output,
                stderr=subprocess.STDOUT,
                # uv starts Python as a child, so stop() signals the group.
                start_new_session=True,
            )
        try:
            self._wait()
        except BaseException:
            self.stop()
            raise

    def _wait(self) -> None:
        deadline = time.monotonic() + START_TIMEOUT_SECS
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                break
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.5):
                    return
            except OSError:
                time.sleep(0.1)
        raise RuntimeError(f"the MCP server did not start:\n{self._output.read_text()}")

    def stop(self) -> None:
        try:
            os.killpg(self._process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self._process.wait()
        self._dir.cleanup()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    def _entries(self) -> list[dict]:
        return [json.loads(line) for line in self._requests.read_text().splitlines()]

    def clear(self) -> None:
        """Forget the requests received so far."""
        self._seen = len(self._entries())

    def requests(self) -> list[dict]:
        """HTTP requests received since the last ``clear``."""
        return self._entries()[self._seen:]

    def calls(self, method: str) -> list[dict]:
        """JSON-RPC messages received for ``method``."""
        return [r["message"] for r in self.requests() if (r["message"] or {}).get("method") == method]

    def tool_call_count(self) -> int:
        """``tools/call`` messages received since the last ``clear``."""
        return len(self.calls("tools/call"))

    def header_values(self, name: str) -> list[str | None]:
        """One header's value on each JSON-RPC request.

        A session ``DELETE`` is left out: it can arrive after the response that
        ended the session, during the next test.
        """
        return [r["headers"].get(name.lower()) for r in self.requests() if r["message"] is not None]
