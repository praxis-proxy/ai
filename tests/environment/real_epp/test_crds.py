# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase
from unittest.mock import Mock, patch

from run import Cluster, deploy, run


class CRDDeploymentTests(TestCase):
    def setUp(self):
        self.resources = ExitStack()
        self.addCleanup(self.resources.close)
        directory = self.resources.enter_context(TemporaryDirectory())
        self.directory = Path(directory)
        self.cluster = Mock(spec=Cluster)
        self.cluster.kube = ("kubectl",)
        self.kubectl = Mock()

        def run_command(*args, **kwargs):
            if args[0] == "kubectl":
                return self.kubectl(*args[1:], **kwargs)
            return run(*args, **kwargs)

        self.resources.enter_context(patch("run.run", side_effect=run_command))
        self.resources.enter_context(
            patch("run.install_picker_certificates", side_effect=StopIteration)
        )

    def serve_manifest(self, *responses):
        pending = iter(responses)
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append(self.path)
                status, body = next(pending, (500, b"unexpected request"))
                self.send_response(status)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        server = self.resources.enter_context(HTTPServer(("127.0.0.1", 0), Handler))
        thread = Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/crd.yaml"
        self.resources.enter_context(patch("run.CRDS", {"widgets.example.com": url}))
        return requests

    def test_retries_503_and_applies_the_downloaded_manifest(self):
        manifest = b"kind: CustomResourceDefinition\n"
        requests = self.serve_manifest((503, b"service unavailable"), (200, manifest))
        applied = []

        def kubectl(command, *args, **kwargs):
            if command == "apply":
                self.assertEqual(args[0], "-f")
                applied.append(Path(args[1]).read_bytes())

        self.kubectl.side_effect = kubectl
        with self.assertRaises(StopIteration):
            deploy(self.cluster, "unused", self.directory)

        self.assertEqual(requests, ["/crd.yaml", "/crd.yaml"])
        self.assertEqual(applied, [manifest])

    def test_does_not_apply_a_manifest_when_download_fails(self):
        requests = self.serve_manifest((404, b"not found"))

        with self.assertRaises(CalledProcessError):
            deploy(self.cluster, "unused", self.directory)

        self.assertEqual(requests, ["/crd.yaml"])
        self.kubectl.assert_not_called()
