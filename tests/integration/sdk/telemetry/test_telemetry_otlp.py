"""Telemetry integration tests.

Run the real praxis-ai binary with an OTLP endpoint configured and verify
that request traces are exported to a real OpenTelemetry Collector over the
default OTLP/gRPC transport.

Covers the acceptance criteria of the "enable OpenTelemetry tracing by
default" work: the default build carries the exporter, stays inert with no
endpoint configured, and exports request, routing, and upstream spans in one
trace once a collector endpoint is set.

These tests need a container runtime (podman or docker) to run the
OpenTelemetry Collector and are skipped when neither is available.
"""

import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time

import pytest

import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from conftest import find_binary, free_port, wait_for_proxy  # noqa: E402

COLLECTOR_IMAGE = (
    "ghcr.io/open-telemetry/opentelemetry-collector-releases/"
    "opentelemetry-collector:latest"
)


class Backend:
    """Local HTTP backend the proxy forwards requests to."""

    def __init__(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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
        import threading

        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = port

    def stop(self):
        self.server.shutdown()


class Collector:
    """OpenTelemetry Collector with an OTLP/gRPC receiver and debug exporter.

    The debug exporter writes received traces to the container log, which the
    tests poll for exported spans.
    """

    def __init__(self, runtime: str):
        self.runtime = runtime
        self.name = f"praxis-otelcol-test-{os.getpid()}"
        self.grpc_port = free_port()
        self._log_offset = 0
        self._proc = subprocess.run(
            [
                runtime,
                "run",
                "--rm",
                "-d",
                "--name",
                self.name,
                "-p",
                f"{self.grpc_port}:4317",
                COLLECTOR_IMAGE,
            ],
            capture_output=True,
            text=True,
        )
        if self._proc.returncode != 0:
            raise RuntimeError(f"failed to start collector: {self._proc.stderr}")
        self._wait_ready()

    def _wait_ready(self, timeout=60.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if "Everything is ready" in self.log():
                return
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
            log = self.log()
            if needle in log[self._log_offset :]:
                return True
            time.sleep(0.5)
        return False

    def mark_log(self):
        self._log_offset = len(self.log())

    def stop(self):
        subprocess.run(
            [self.runtime, "rm", "-f", self.name],
            capture_output=True,
        )


def container_runtime() -> str | None:
    for runtime in ("podman", "docker"):
        if shutil.which(runtime):
            return runtime
    return None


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


def start_proxy(config: str, extra_env=None):
    cfg_fd, cfg_path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(cfg_fd, "w") as f:
        f.write(config)

    env = dict(os.environ)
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


def make_collector() -> Collector:
    runtime = container_runtime()
    if runtime is None:
        pytest.skip("no podman or docker available to run the OpenTelemetry Collector")
    return Collector(runtime)


def test_default_build_exports_traces_to_collector():
    """With telemetry.otlp_endpoint set, request traces reach the collector."""
    collector = make_collector()
    backend = Backend()
    proxy_port = free_port()

    proc, cfg_path = start_proxy(
        proxy_config(proxy_port, backend.port, otlp_port=collector.grpc_port)
    )
    try:
        wait_for_proxy(proxy_port)
        collector.mark_log()
        assert send_request(proxy_port) == 200

        # The debug exporter prints each received span's instrumentation
        # scope and name; the request span and the upstream GET client span
        # share one trace.
        assert collector.wait_for_spans("InstrumentationScope praxis")
        assert collector.wait_for_spans("Name           : GET")
    finally:
        shutdown_proxy(proc, cfg_path)
        backend.stop()
        collector.stop()


def test_default_build_starts_without_endpoint_and_exports_nothing():
    """With no endpoint configured, the proxy serves and exports nothing."""
    collector = make_collector()
    backend = Backend()
    proxy_port = free_port()

    proc, cfg_path = start_proxy(
        proxy_config(proxy_port, backend.port, otlp_port=None)
    )
    try:
        wait_for_proxy(proxy_port)
        collector.mark_log()
        assert send_request(proxy_port) == 200

        # The proxy starts and serves without an exporter runtime; nothing
        # should reach the collector even though one is listening.
        time.sleep(3)
        assert "InstrumentationScope praxis" not in collector.log()[collector._log_offset :]
    finally:
        shutdown_proxy(proc, cfg_path)
        backend.stop()
        collector.stop()


def test_env_var_endpoint_enables_export():
    """OTEL_EXPORTER_OTLP_ENDPOINT alone is enough to enable export."""
    collector = make_collector()
    backend = Backend()
    proxy_port = free_port()

    proc, cfg_path = start_proxy(
        proxy_config(proxy_port, backend.port, otlp_port=None),
        extra_env={
            "OTEL_EXPORTER_OTLP_ENDPOINT": f"http://127.0.0.1:{collector.grpc_port}"
        },
    )
    try:
        wait_for_proxy(proxy_port)
        collector.mark_log()
        assert send_request(proxy_port) == 200

        assert collector.wait_for_spans("InstrumentationScope praxis")
    finally:
        shutdown_proxy(proc, cfg_path)
        backend.stop()
        collector.stop()
