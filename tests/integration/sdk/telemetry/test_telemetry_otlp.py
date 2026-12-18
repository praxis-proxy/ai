#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "pytest>=8.0",
# ]
# ///
"""Telemetry integration tests.

Run the real praxis-ai binary with an OTLP endpoint configured and verify
that request traces are exported to a real OpenTelemetry Collector over the
default OTLP/gRPC transport.

Covers the acceptance criteria of the "enable OpenTelemetry tracing by
default" work (praxis-proxy/ai#2513): the default build carries the exporter,
stays inert with no endpoint configured, and exports request and upstream
spans in one trace once a collector endpoint is set.

These tests need a container runtime (podman or docker) to run the
OpenTelemetry Collector and are skipped when neither is available.
"""

import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from conftest import find_binary, free_port, wait_for_proxy  # noqa: E402

COLLECTOR_IMAGE = (
    "ghcr.io/open-telemetry/opentelemetry-collector-releases/"
    "opentelemetry-collector:0.167.0"
)
COLLECTOR_CONFIG = os.path.join(
    os.path.dirname(__file__), "..", "..", "fixtures", "telemetry", "otelcol.yaml"
)


class Backend:
    """Local HTTP backend the proxy forwards requests to."""

    def __init__(self):
        port = free_port()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status": "ok"}')

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = port

    def stop(self):
        self.server.shutdown()


class Collector:
    """OpenTelemetry Collector with an OTLP/gRPC receiver and debug exporter.

    The debug exporter writes received traces to the container log, which the
    tests poll for exported spans. The collector runs the pinned config in
    tests/integration/fixtures/telemetry/otelcol.yaml; readiness is signaled
    by the health_check extension on the mapped health port. The container is
    removed even when construction fails, so a failed setup cannot leave a
    container behind for the next test.
    """

    def __init__(self, runtime: str):
        self.runtime = runtime
        self.name = f"praxis-otelcol-test-{os.getpid()}"
        self.grpc_port = free_port()
        self.health_port = free_port()
        self._log_offset = 0
        try:
            self._proc = subprocess.run(
                [
                    runtime,
                    "run",
                    "--rm",
                    "-d",
                    "--name",
                    self.name,
                    # SELinux-enabled hosts otherwise deny the container read
                    # access to the mounted config; a no-op elsewhere.
                    "--security-opt",
                    "label=disable",
                    "-p",
                    f"{self.grpc_port}:4317",
                    "-p",
                    f"{self.health_port}:13133",
                    "-v",
                    f"{os.path.abspath(COLLECTOR_CONFIG)}:/etc/otelcol/config.yaml:ro",
                    COLLECTOR_IMAGE,
                ],
                capture_output=True,
                text=True,
            )
            if self._proc.returncode != 0:
                raise RuntimeError(f"failed to start collector: {self._proc.stderr}")
            self._wait_ready()
        except BaseException:
            self.stop()
            raise

    def _wait_ready(self, timeout=60.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", self.health_port), timeout=0.5):
                    return
            except OSError:
                time.sleep(0.5)
        raise TimeoutError("collector did not become ready in time")

    def log(self) -> str:
        proc = subprocess.run(
            [self.runtime, "logs", self.name],
            capture_output=True,
            text=True,
        )
        return proc.stdout + proc.stderr

    def wait_for_spans(self, needle: str, timeout=20.0) -> bool:
        """Poll the container log for newly received spans matching needle."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if needle in self.log()[self._log_offset :]:
                return True
            time.sleep(0.5)
        return False

    def mark_log(self):
        self._log_offset = len(self.log())

    def spans(self):
        """Parse spans received since the last mark_log() call.

        Returns a list of dicts with trace_id, parent_id, span_id, name, and
        kind, from the debug exporter's per-span output.
        """
        log = self.log()[self._log_offset :]
        spans = []
        blocks = re.split(r"(?=Span #\d+)", log)
        for block in blocks:
            # Anchored patterns: "ID :" must not match the tail of the
            # "Trace ID"/"Parent ID" lines in the same span block.
            name = re.search(r"^\s+Name\s+:\s+(.+)$", block, re.MULTILINE)
            kind = re.search(r"^\s+Kind\s+:\s+(\w+)$", block, re.MULTILINE)
            trace_id = re.search(r"^\s+Trace ID\s+:\s+([0-9a-f]+)$", block, re.MULTILINE)
            span_id = re.search(r"^\s+ID\s+:\s+([0-9a-f]+)$", block, re.MULTILINE)
            parent_id = re.search(r"^\s+Parent ID\s+:\s+([0-9a-f]+)$", block, re.MULTILINE)
            if name and kind and trace_id and span_id:
                spans.append(
                    {
                        "name": name.group(1).strip(),
                        "kind": kind.group(1).strip(),
                        "trace_id": trace_id.group(1),
                        "span_id": span_id.group(1),
                        "parent_id": parent_id.group(1) if parent_id else None,
                    }
                )
        return spans

    def stop(self):
        subprocess.run([self.runtime, "rm", "-f", self.name], capture_output=True)


def container_runtime() -> str | None:
    for runtime in ("podman", "docker"):
        if shutil.which(runtime):
            return runtime
    return None


@pytest.fixture
def collector():
    runtime = container_runtime()
    if runtime is None:
        pytest.skip("no podman or docker available to run the OpenTelemetry Collector")
    col = Collector(runtime)
    yield col
    col.stop()


@pytest.fixture
def proxy_env():
    """A base environment without inherited OTEL_* settings.

    The runner's environment may carry OTEL_EXPORTER_OTLP_* variables (for
    example a shared dev shell or CI injection) that would change which
    exporter the proxy builds, making tests fail for reasons unrelated to
    the change under test. Strip them; each test re-adds exactly what it
    wants to exercise.
    """
    return {k: v for k, v in os.environ.items() if not k.startswith("OTEL_")}


def proxy_config(proxy_port: int, backend_port: int, otlp_port=None) -> str:
    telemetry = ""
    if otlp_port is not None:
        telemetry = f"""
telemetry:
  otlp_endpoint: "http://127.0.0.1:{otlp_port}"
  batch_interval_secs: 1
"""
    return f"""
{telemetry}
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]

filter_chains:
  - name: main
    filters:
      - filter: router
        routes:
          - path_prefix: "/"
            cluster: backend
      - filter: load_balancer
        clusters:
          - name: backend
            endpoints:
              - "127.0.0.1:{backend_port}"

insecure_options:
  allow_private_endpoints: true
"""


def start_proxy(config: str, base_env, extra_env=None):
    cfg_fd, cfg_path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(cfg_fd, "w") as f:
        f.write(config)

    env = dict(base_env)
    env.update(extra_env or {})
    proc = subprocess.Popen(
        [find_binary(), "-c", cfg_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    return proc, cfg_path


def send_request(port: int) -> int:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(b"GET /anything HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        data = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
    return int(data.split(b" ", 2)[1])


def shutdown_proxy(proc, cfg_path):
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    os.unlink(cfg_path)


def test_default_build_exports_traces_to_collector(collector, proxy_env):
    """With telemetry.otlp_endpoint set, one trace reaches the collector."""
    backend = Backend()
    proxy_port = free_port()

    proc, cfg_path = start_proxy(
        proxy_config(proxy_port, backend.port, otlp_port=collector.grpc_port),
        proxy_env,
    )
    try:
        wait_for_proxy(proxy_port)
        collector.mark_log()
        assert send_request(proxy_port) == 200

        assert collector.wait_for_spans("Span #"), "no spans reached the collector"
        spans = collector.spans()
        server = [s for s in spans if s["name"] == "GET" and s["kind"] == "Server"]
        client = [s for s in spans if s["name"] == "GET" and s["kind"] == "Client"]
        assert server, f"no request server span in {[s['name'] for s in spans]}"
        assert client, f"no upstream client span in {[s['name'] for s in spans]}"
        assert server[0]["trace_id"] == client[0]["trace_id"], (
            "request and upstream spans must share one trace: "
            f"{server[0]['trace_id']} vs {client[0]['trace_id']}"
        )
    finally:
        shutdown_proxy(proc, cfg_path)
        backend.stop()


def test_default_build_starts_without_endpoint_and_exports_nothing(collector, proxy_env):
    """With no endpoint configured, the proxy starts and serves normally.

    A smoke check: nothing should reach the collector past the exporter's
    batch interval. The default exporter would target localhost:4317, not
    the collector's random port, so this cannot observe exporter-runtime
    creation directly.
    """
    backend = Backend()
    proxy_port = free_port()

    proc, cfg_path = start_proxy(
        proxy_config(proxy_port, backend.port, otlp_port=None),
        proxy_env,
    )
    try:
        wait_for_proxy(proxy_port)
        collector.mark_log()
        assert send_request(proxy_port) == 200

        # The proxy starts and serves without an exporter runtime; nothing
        # should reach the collector even though one is listening. Wait
        # past the exporter's batch interval so an erroneous export would
        # have flushed by now.
        time.sleep(3)
        assert collector.spans() == [], "spans reached the collector with no endpoint configured"
    finally:
        shutdown_proxy(proc, cfg_path)
        backend.stop()


def test_env_var_endpoint_enables_export(collector, proxy_env):
    """OTEL_EXPORTER_OTLP_ENDPOINT alone is enough to enable export."""
    backend = Backend()
    proxy_port = free_port()

    proc, cfg_path = start_proxy(
        proxy_config(proxy_port, backend.port, otlp_port=None),
        proxy_env,
        extra_env={
            "OTEL_EXPORTER_OTLP_ENDPOINT": f"http://127.0.0.1:{collector.grpc_port}"
        },
    )
    try:
        wait_for_proxy(proxy_port)
        collector.mark_log()
        assert send_request(proxy_port) == 200

        assert collector.wait_for_spans("Span #"), "no spans reached the collector"
        spans = collector.spans()
        assert any(s["kind"] == "Server" for s in spans), "no request server span exported"
    finally:
        shutdown_proxy(proc, cfg_path)
        backend.stop()


if __name__ == "__main__":
    pytest.main([__file__, *sys.argv[1:]])
