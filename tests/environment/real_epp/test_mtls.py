# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

from contextlib import ExitStack, nullcontext
from itertools import chain, count, repeat
from unittest import TestCase
from unittest.mock import Mock, patch

from run import (
    PICKER_MISSING_CERTIFICATE,
    Cluster,
    Response,
    check_missing_picker_client_certificate,
)


class MissingClientCertificateTests(TestCase):
    def setUp(self):
        self.cluster = Mock(spec=Cluster)
        self.cluster.kube = ("kubectl",)
        self.cluster.ready_pods.side_effect = {
            "picker": ["epp"],
            "worker": ["a", "b"],
        }.__getitem__
        self.cluster.worker_requests.return_value = []
        self.cluster.picker_metrics.return_value = ""
        self.cluster.gateway_port.return_value = nullcontext(8080)
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(
            patch(
                "run.chat", return_value=Response("probe", 503, 0.0, None, None, False)
            )
        )
        patches.enter_context(patch("run.time.monotonic", side_effect=count()))
        patches.enter_context(patch("run.time.sleep"))

    def test_fresh_missing_certificate_log_confirms_tls_rejection(self):
        with patch("run.run", side_effect=["", PICKER_MISSING_CERTIFICATE]):
            check_missing_picker_client_certificate(self.cluster)

    def test_503_and_old_tls_log_do_not_confirm_rejection(self):
        old_logs = PICKER_MISSING_CERTIFICATE
        logs = chain([old_logs], repeat(f"{old_logs}\nconnection refused"))
        with patch("run.run", side_effect=logs):
            with self.assertRaisesRegex(
                RuntimeError, "new missing client certificate rejection for probe"
            ):
                check_missing_picker_client_certificate(self.cluster)
