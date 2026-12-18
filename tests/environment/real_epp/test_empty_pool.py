# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

"""Check the scale-down and empty-pool assertions without starting a cluster."""

from contextlib import ExitStack, nullcontext, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, call, patch

from request_log import WORKER_ERROR, WORKER_INGRESS, record_request
from run import (
    CACHE_HITS,
    ENGINE_DEAD_MESSAGE,
    ENGINE_STOPPING,
    PICKS,
    READY,
    SUCCESS,
    Cluster,
    Response,
    chat,
    check_empty_pool,
    checked_pick,
    worker_returned_shutdown_error,
)

RUNNING = {"metadata": {"name": "worker-1"}}
TERMINATING = {"metadata": {"name": "worker-1", "deletionTimestamp": "now"}}
INGRESS = WORKER_INGRESS + '"probe"'
SHUTDOWN = ENGINE_STOPPING + "mode=abort timeout=0s"
ERROR = WORKER_ERROR + '"probe"'
TRANSIENT_500 = Response("probe", 500, 0.158, None, "probe", False, engine_dead=True)
EMPTY_503 = Response("empty", 503, 0.01, "rejected-no-endpoints", None, False)


class EmptyPoolTests(unittest.TestCase):
    def setUp(self):
        patches = ExitStack()
        self.addCleanup(patches.close)
        self.cluster = Mock(spec=Cluster)
        self.cluster.collect_diagnostics_on_failure.return_value = nullcontext()
        self.log = patches.enter_context(tempfile.TemporaryFile())
        self.cluster.follow_worker_logs.return_value = nullcontext(
            {"worker-1": self.log}
        )
        self.chat = patches.enter_context(patch("run.chat"))
        self.checked_pick = patches.enter_context(
            patch("run.checked_pick", wraps=checked_pick)
        )
        self.now = 0.0
        patches.enter_context(patch("run.time.monotonic", side_effect=lambda: self.now))
        self.sleep = patches.enter_context(
            patch("run.time.sleep", side_effect=self.advance_time)
        )

    def advance_time(self, seconds):
        self.now += seconds

    def append_lines(self, *lines):
        self.log.write(("\n".join(lines) + "\n").encode())
        self.log.flush()

    def assert_500_diagnostics_timeout(self):
        with self.assertRaisesRegex(
            RuntimeError, "terminating worker evidence.*request_id='probe', status=500"
        ):
            check_empty_pool(self.cluster, 8080)
        self.cluster.scale.assert_called_with("worker", 2)
        self.checked_pick.assert_not_called()

    def test_delayed_shutdown_evidence_survives_pod_deletion_and_recovers(self):
        self.cluster.pods.side_effect = [[RUNNING], [], [], []]
        self.cluster.picker_observes.side_effect = [False, True]
        self.cluster.ready_pods.return_value = ["recovered-1", "recovered-2"]
        self.cluster.picker_metrics.side_effect = [
            f'{PICKS}{{endpoint_name="recovered-1"}} {count}' for count in (0, 1)
        ]
        self.cluster.metrics.side_effect = [
            f"{SUCCESS} {count}\n{CACHE_HITS} 0" for count in (0, 0, 1, 0)
        ]
        self.cluster.worker_requests.return_value = ["recovered"]

        def scale_down_chat(_port, case, _prompt, **_kwargs):
            if case == "empty pool":
                return EMPTY_503
            if case == "empty pool recovery":
                return Response("recovered", 200, 0.01, None, "recovered", True)
            if self.chat.call_count == 1:
                self.append_lines(SHUTDOWN, INGRESS)
                return TRANSIENT_500
            return Response("waiting", 502, 0.01, None, None, False)

        def deliver_delayed_error(seconds):
            self.advance_time(seconds)
            if self.sleep.call_count == 1:
                self.append_lines(ERROR)

        self.chat.side_effect = scale_down_chat
        self.sleep.side_effect = deliver_delayed_error

        check_empty_pool(self.cluster, 8080)

        self.assertEqual(
            self.cluster.mock_calls[:4],
            [
                call.collect_diagnostics_on_failure(),
                call.follow_worker_logs(deadline=90),
                call.scale("worker", 0, deadline=90),
                call.pods("worker", deadline=90),
            ],
        )
        self.assertEqual(
            self.cluster.picker_observes.call_args_list,
            [call(READY, 0, deadline=90)] * 2,
        )
        self.assertEqual(
            [args[1] for args, _ in self.chat.call_args_list],
            ["scale down", "scale down", "empty pool", "empty pool recovery"],
        )
        self.cluster.scale.assert_called_with("worker", 2)
        self.cluster.rollout.assert_called_once_with("worker", timeout=660)
        self.cluster.wait_for_workers.assert_called_once_with(2)
        self.cluster.worker_requests.assert_called_once_with("recovered-1")

    def test_current_terminating_pod_can_confirm_shutdown(self):
        self.cluster.pods.side_effect = [[RUNNING], [TERMINATING], []]
        self.cluster.picker_observes.return_value = True
        self.checked_pick.return_value = None
        self.append_lines(INGRESS, SHUTDOWN, ERROR)
        self.chat.side_effect = [TRANSIENT_500, EMPTY_503]
        check_empty_pool(self.cluster, 8080)
        self.checked_pick.assert_called_once()

    def test_rejects_500_without_matching_response_id_or_engine_error(self):
        self.cluster.pods.return_value = [TERMINATING]
        self.append_lines(INGRESS, SHUTDOWN, ERROR)
        for response in (
            replace(TRANSIENT_500, response_id=None),
            replace(TRANSIENT_500, response_id="other"),
            replace(TRANSIENT_500, engine_dead=False),
        ):
            with self.subTest(response=response):
                self.chat.return_value = response
                with self.assertRaisesRegex(RuntimeError, "got Response.*status=500"):
                    check_empty_pool(self.cluster, 8080)
                self.checked_pick.assert_not_called()

    def test_missing_worker_evidence_times_out_with_original_500(self):
        self.cluster.pods.return_value = [TERMINATING]
        self.append_lines(SHUTDOWN, INGRESS, WORKER_ERROR + '"other"')
        self.chat.return_value = TRANSIENT_500
        self.assert_500_diagnostics_timeout()
        self.assertAlmostEqual(self.now, 15)

    def test_running_pod_cannot_confirm_shutdown(self):
        self.cluster.pods.return_value = [RUNNING]
        self.append_lines(SHUTDOWN, INGRESS, ERROR)
        self.chat.return_value = TRANSIENT_500
        self.assert_500_diagnostics_timeout()

    def test_pod_lookup_timeout_preserves_the_original_500(self):
        self.cluster.pods.side_effect = [
            [RUNNING],
            subprocess.TimeoutExpired("kubectl get pods", 1),
        ]
        self.append_lines(SHUTDOWN, INGRESS, ERROR)
        self.chat.return_value = TRANSIENT_500
        self.assert_500_diagnostics_timeout()

    def test_shutdown_evidence_respects_remaining_scale_down_deadline(self):
        self.cluster.pods.return_value = [TERMINATING]

        def late_500(*_args, **_kwargs):
            self.now = 89
            return TRANSIENT_500

        self.chat.side_effect = late_500
        self.assert_500_diagnostics_timeout()
        self.assertAlmostEqual(self.now, 90)

    def test_scale_down_request_timeout_still_fails(self):
        self.cluster.pods.return_value = [TERMINATING]
        self.chat.side_effect = RuntimeError("scale down request exceeded its deadline")
        with self.assertRaisesRegex(RuntimeError, "exceeded its deadline"):
            check_empty_pool(self.cluster, 8080)
        self.checked_pick.assert_not_called()

    def test_empty_pool_requires_503_and_rejected_no_endpoints(self):
        self.checked_pick.return_value = None
        for response in (
            TRANSIENT_500,
            replace(EMPTY_503, drop_reason=None),
            replace(EMPTY_503, drop_reason="rejected-queue-full"),
        ):
            with self.subTest(response=response):
                self.cluster.pods.return_value = []
                self.cluster.picker_observes.return_value = True
                self.chat.return_value = response
                with self.assertRaisesRegex(RuntimeError, "expected EPP to reject"):
                    check_empty_pool(self.cluster, 8080)
                self.checked_pick.assert_not_called()


class WorkerEvidenceTests(unittest.TestCase):
    def test_scale_down_and_empty_pool_failures_print_deleted_worker_log_tail(self):
        for remaining, failure, exit_code in (
            ([RUNNING], "got Response.*status=500", 1),
            ([], "expected EPP to reject the empty pool", 0),
        ):
            with (
                self.subTest(remaining=remaining),
                tempfile.TemporaryDirectory() as directory,
            ):
                kubeconfig = Path(directory) / "kubeconfig"
                kubeconfig.touch()
                cluster = Cluster(kubeconfig)
                follower = Mock(spec=subprocess.Popen, returncode=None)
                follower.poll.side_effect = [None, exit_code]

                def start_follower(_command, *, stdout):
                    stdout.write(
                        b"old worker log entry\n"
                        + b"x" * (20 * 1024)
                        + b"\nlast worker log entry before deletion\n"
                    )
                    stdout.flush()
                    return follower

                def diagnose():
                    self.assertEqual(cluster.pods("worker"), [])

                with (
                    patch.object(
                        cluster, "pods", side_effect=[[RUNNING], remaining, []]
                    ),
                    patch.object(cluster, "picker_observes", return_value=True),
                    patch.object(cluster, "scale"),
                    patch.object(
                        cluster, "diagnostics", side_effect=diagnose
                    ) as diagnostics,
                    patch("run.subprocess.Popen", side_effect=start_follower),
                    patch(
                        "run.chat",
                        return_value=replace(TRANSIENT_500, engine_dead=False),
                    ),
                    redirect_stdout(StringIO()) as output,
                    self.assertRaisesRegex(RuntimeError, failure),
                ):
                    check_empty_pool(cluster, 8080)

                report = output.getvalue()
                self.assertIn(
                    f"Worker log follower for worker-1 exited with status {exit_code}",
                    report,
                )
                _, header, tail = report.partition(
                    "Captured worker log tail for worker-1:\n"
                )
                self.assertTrue(header)
                self.assertIn("last worker log entry before deletion", tail)
                self.assertNotIn("old worker log entry", tail)
                self.assertLessEqual(len(tail.encode()), 16 * 1024)
                follower.terminate.assert_called_once()
                diagnostics.assert_called_once()

    def test_follower_cleanup_error_preserves_scale_down_failure(self):
        failure = RuntimeError("scale-down request failed")
        cluster = Cluster("unused")
        for operation in ("terminate", "wait"):
            with self.subTest(operation=operation):
                follower = Mock(spec=subprocess.Popen, returncode=None)
                follower.poll.return_value = None
                getattr(follower, operation).side_effect = OSError(
                    f"{operation} failed"
                )

                def start_follower(_command, *, stdout):
                    stdout.write(b"attached\n")
                    stdout.flush()
                    return follower

                with (
                    patch.object(cluster, "pods", return_value=[RUNNING]),
                    patch("run.subprocess.Popen", side_effect=start_follower),
                    redirect_stdout(StringIO()) as output,
                    self.assertRaises(RuntimeError) as raised,
                ):
                    with cluster.follow_worker_logs(deadline=time.monotonic() + 10):
                        raise failure

                self.assertIs(raised.exception, failure)
                self.assertIn(f"Cleanup failed: {operation} failed", output.getvalue())

    def test_worker_shutdown_before_ingress_needs_no_traceback(self):
        logs = "\n".join((SHUTDOWN, "EngineDeadError (earlier)", INGRESS, ERROR))
        self.assertTrue(worker_returned_shutdown_error(logs, "probe"))
        self.assertTrue(
            worker_returned_shutdown_error(
                "\n".join((SHUTDOWN, INGRESS, ERROR)), "probe"
            )
        )

    def test_rejects_500_before_shutdown_or_for_another_request(self):
        for lines in ((INGRESS, ERROR, SHUTDOWN), (SHUTDOWN, ERROR + "extra")):
            with self.subTest(lines=lines):
                self.assertFalse(
                    worker_returned_shutdown_error("\n".join(lines), "probe")
                )

    def test_chat_classifies_the_pinned_engine_dead_payload(self):
        error = {
            "type": "InternalServerError",
            "code": 500,
            "message": ENGINE_DEAD_MESSAGE,
            "param": None,
        }
        with patch("run.run") as curl:
            for payload, is_dead in (
                ({"error": error}, True),
                ({"error": {**error, "message": "Internal server error"}}, False),
                ({"error": "Internal server error"}, False),
            ):
                with self.subTest(payload=payload):
                    curl.return_value = f"{json.dumps(payload)}\n500\n\nprobe"
                    self.assertEqual(
                        chat(8080, "test", "Say yes.").engine_dead, is_dead
                    )

    def test_logs_stay_readable_after_follower_exits(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "scale-down"
            code = "\n".join(
                (
                    "import pathlib, sys, time",
                    "print('attached', flush=True)",
                    "while not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.01)",
                    f"print({SHUTDOWN!r}, flush=True)",
                    f"print({ERROR!r}, flush=True)",
                )
            )
            cluster = Cluster("unused")
            cluster.kube = (
                sys.executable,
                "-c",
                code,
                str(marker),
                "--request-timeout=10s",
            )
            processes = []
            popen = subprocess.Popen

            def start_follower(*args, **kwargs):
                process = popen(*args, **kwargs)
                processes.append(process)
                return process

            with (
                patch.object(cluster, "pods", return_value=[RUNNING]),
                patch("run.subprocess.Popen", side_effect=start_follower),
                cluster.follow_worker_logs(deadline=time.monotonic() + 10) as logs,
            ):
                marker.touch()
                log = logs["worker-1"]
                self.assertEqual(processes[0].wait(timeout=3), 0)
                log.seek(0)
                self.assertTrue(
                    worker_returned_shutdown_error(log.read().decode(), "probe")
                )
            self.assertTrue(log.closed)


class WorkerMiddlewareTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_records_500_with_its_own_request_id(self):
        request = SimpleNamespace(
            method="POST",
            url=SimpleNamespace(path="/v1/chat/completions"),
            headers={"x-request-id": "probe"},
        )
        for status, lines in ((500, [INGRESS, ERROR]), (200, [INGRESS])):
            with self.subTest(status=status), redirect_stdout(StringIO()) as output:
                response = SimpleNamespace(status_code=status)
                call_next = AsyncMock(return_value=response)
                self.assertIs(await record_request(request, call_next), response)
                call_next.assert_awaited_once_with(request)
                self.assertEqual(output.getvalue().splitlines(), lines)
