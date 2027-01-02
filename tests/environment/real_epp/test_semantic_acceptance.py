# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

from contextlib import contextmanager, nullcontext
import itertools
import json
import re
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import semantic
from semantic_rollout import (
    check_managed_modelcar,
    first_pod_ready,
    first_service_endpoint,
    image_receipts,
)
from run import Response, wait_for


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.settings = semantic.local_settings()
        self.settings["release"] = {"gateway_image": "gateway@sha256:" + "1" * 64}
        self.settings["load"] = {
            "requests_per_pool": 1,
            "paired_runs": 1,
            "requests_per_second": 1,
            "concurrency": 1,
            "classifier_cache_hit_fraction": 0,
            "classifier_p95_ms": 10,
            "slo_source": "test SLO",
        }
        self.cluster = Mock()
        self.cluster.port_forward.side_effect = lambda *_: nullcontext(8080)
        self.env = semantic.Environment(self.cluster, self.settings, self.root)
        self.pod = {
            "metadata": {"name": "gateway", "uid": "uid"},
            "spec": {
                "containers": [
                    {
                        "name": "praxis",
                        "image": self.settings["release"]["gateway_image"],
                    }
                ]
            },
            "status": {
                "containerStatuses": [
                    {
                        "name": "praxis",
                        "imageID": "runtime-image",
                        "image": self.settings["release"]["gateway_image"],
                        "restartCount": 0,
                    }
                ]
            },
        }
        self.env.pods = Mock(return_value=[self.pod])
        self.response = Response("id", 200, 0.02, None, "id", True, first_text=0.01)

    def test_wrong_release_image_on_a_fault_listener_stops_before_dispatch(self):
        self.pod["spec"]["containers"][0]["image"] = "unrelated"
        self.env.snapshot = Mock(
            side_effect=AssertionError("reached inventory after wrong release image")
        )
        with self.assertRaisesRegex(RuntimeError, "timeout: gateway differs"):
            self.env.batch("timeout", [])
        self.cluster.port_forward.assert_not_called()
        evidence = json.loads((self.root / "gateways.json").read_text())
        self.assertEqual(evidence["timeout"][0]["image"], "unrelated")

    def test_stale_runtime_image_is_rejected_even_when_spec_matches(self):
        status = self.pod["status"]["containerStatuses"][0]
        status["image"] = "gateway:previous"
        with self.assertRaisesRegex(RuntimeError, "release image"):
            self.env.gateway("disabled")
        status["imageID"] = self.settings["release"]["gateway_image"]
        self.env.gateway("disabled")

    def test_matrix_names_executable_release_cases(self):
        plan = (semantic.REPO / "docs/developing/semantic-routing-qe.md").read_text()
        commands = set(re.findall(r"`J ([a-z-]+)`", plan))
        self.assertEqual(commands, set(semantic.RUN_CASES))

    def test_late_epp_after_recovery_fails_the_case(self):
        response = Response(
            "rejected", 503, 0.1, None, None, False, error_code="low_margin"
        )
        original = {
            "gateway": [
                {"status": 503, semantic.POLICY + "degrade_reason": "low_margin"}
            ]
        }
        late = {**original, "epp_ingress": [{"pod": "picker", "pool": "reasoning"}]}
        self.env.snapshot = Mock(return_value={"picker": {"uid": "picker-uid"}})
        self.env.receipts = Mock(
            side_effect=[{"rejected": original}, {"rejected": late}]
        )

        def fault(env, _case):
            env.batch(
                "low_margin",
                [("reasoning", "fixture", None, None)],
                expected_error="low_margin",
            )

        with (
            patch.object(semantic, "Environment", return_value=self.env),
            patch.object(semantic, "run_case", fault),
            patch.object(semantic, "chat", return_value=response),
            patch.object(semantic, "FAILURE_TIMEOUT", 0),
        ):
            with self.assertRaisesRegex(RuntimeError, "qualification incomplete"):
                semantic.execute(self.cluster, self.settings, self.root, ["low-margin"])
        evidence = json.loads((self.root / "rejection-drain.jsonl").read_text())
        self.assertEqual(
            evidence["rejections"]["rejected"]["epp_ingress"], late["epp_ingress"]
        )

    def test_bypass_compares_positive_and_negative_counter_deltas(self):
        def scrape(http, classifier=None):
            text = f"praxis_http_requests_total {http}\n"
            if classifier is not None:
                text += f'praxis_ai_classifier_outcomes_total{{outcome="classified"}} {classifier}\n'
            return text

        self.env.batch = Mock(return_value=[(self.response, {}, {})])
        for counts, error in (
            ([scrape(0), scrape(0, 1), scrape(1, 1), scrape(0), scrape(1)], None),
            (
                [scrape(0), scrape(1, 1), scrape(1, 1), scrape(2, 2)],
                "classifier call count",
            ),
            ([scrape(0), scrape(1), scrape(0), scrape(1)], "classifier call count"),
            ([scrape(0), scrape(1, 1), scrape(1), scrape(3)], "one HTTP request"),
        ):
            with (
                self.subTest(error=error),
                patch.object(semantic, "run", side_effect=counts),
            ):
                with (
                    self.assertRaisesRegex(RuntimeError, error)
                    if error
                    else nullcontext()
                ):
                    semantic.run_case(self.env, "respect-client")

    def test_disabled_rejects_any_mount_that_exposes_the_model_directory(self):
        self.env.logs = Mock(return_value=[])
        container = self.pod["spec"]["containers"][0]
        for path, exposed in (
            ("/models", True),
            ("/models/complexity", True),
            ("/models/complexity/weights", True),
            ("/models/complexity-unused", False),
        ):
            container["volumeMounts"] = [{"name": "volume", "mountPath": path}]
            with (
                self.subTest(path=path),
                patch.object(semantic, "observed_calls"),
                (
                    self.assertRaisesRegex(RuntimeError, "still mounts a ModelCar")
                    if exposed
                    else nullcontext()
                ),
            ):
                semantic.run_case(self.env, "disabled")

    def test_affinity_scrapes_the_pool_target_port(self):
        self.env.snapshot = Mock(
            return_value={
                "worker": {
                    "kind": "worker",
                    "pool": "small",
                    "endpoint": "[fd00::1]:8080",
                }
            }
        )
        completed = itertools.count()
        self.cluster.metrics.side_effect = lambda *_, **__: (
            f"vllm:request_success_total {next(completed)}\n"
            "vllm:prefix_cache_hits_total 0\n"
        )
        self.env.batch = Mock(
            return_value=[(self.response, {}, {"worker": [{"pod": "worker"}]})]
        )
        with self.assertRaisesRegex(RuntimeError, "could not warm two workers"):
            semantic.check_affinity(self.env)
        ports = {call.args[1] for call in self.cluster.metrics.call_args_list}
        self.assertEqual(ports, {8080})

    def track_workers(self):
        inventory = {
            pool: {"kind": "worker", "pool": pool, "endpoint": f"10.1.1.{index}:8000"}
            for index, pool in enumerate(self.settings["pools"], 1)
        }
        self.env.snapshot = Mock(return_value=inventory)
        counts = {pool: [0, 0, 0] for pool in inventory}

        def scrape(pod, _port, *, deadline=None):
            return "\n".join(
                f"{metric} {value}"
                for metric, value in zip(
                    (
                        "vllm:request_success_total",
                        "vllm:prefix_cache_queries_total",
                        "vllm:prefix_cache_hits_total",
                    ),
                    counts[pod],
                    strict=True,
                )
            )

        def serve(pool, hits=0):
            counters = counts[pool]
            counters[0] += 1
            counters[1] += 160
            counters[2] += hits
            return {"worker": [{"pod": pool}]}

        self.cluster.metrics.side_effect = scrape
        return serve

    def test_ttft_requires_matched_worker_prefix_cache_in_each_pool(self):
        self.settings["load"] = {
            "requests_per_pool": 1,
            "paired_runs": 1,
            "requests_per_second": 1,
            "concurrency": 1,
            "classifier_cache_hit_fraction": 0,
            "classifier_p95_ms": 10,
            "slo_source": "controlled",
        }
        serve = self.track_workers()
        misses = 0
        match_cache = False

        def batch(mode, requests, *, streaming=False, **_options):
            nonlocal misses
            rows = []
            for pool, _, _, _ in requests:
                misses += int(mode == "auto")
                # The totals across both pools agree, but the per-pool cache
                # conditions are reversed between the two arms.
                hit_pool = "small" if match_cache or mode == "auto" else "reasoning"
                hits = 128 if streaming and pool == hit_pool else 0
                rows.append(
                    (
                        self.response,
                        {
                            semantic.CLASSIFIER + "cache_hits": 0,
                            semantic.CLASSIFIER + "cache_misses": misses,
                            semantic.CLASSIFIER + "elapsed_us": 100,
                        },
                        serve(pool, hits),
                    )
                )
            return rows

        self.env.batch = batch
        with self.assertRaisesRegex(semantic.Blocked, "vLLM prefix cache differs"):
            semantic.run_case(self.env, "latency")
        report = json.loads((self.root / "latency.json").read_text())
        self.assertFalse(report["vllm_prefix_cache_matched"])
        self.assertIsNone(report["ttft"])
        self.assertTrue((self.root / "samples.csv").is_file())
        trial = report["vllm_prefix_cache_trials"][0]
        self.assertEqual(trial["auto"]["pools"]["small"]["cached_tokens"], 128)
        self.assertEqual(trial["respect"]["pools"]["small"]["cached_tokens"], 0)

        match_cache = True
        semantic.run_case(self.env, "latency")
        report = json.loads((self.root / "latency.json").read_text())
        self.assertTrue(report["vllm_prefix_cache_matched"])
        self.assertIn("small/p95", report["ttft"])
        trial = report["vllm_prefix_cache_trials"][0]
        for mode in ("auto", "respect"):
            self.assertEqual(trial[mode]["pools"]["small"]["cached_tokens"], 128)
            self.assertEqual(trial[mode]["pools"]["reasoning"]["cached_tokens"], 0)

    def test_ttft_blocks_when_vllm_prefix_metrics_are_unavailable(self):
        self.track_workers()
        self.cluster.metrics.side_effect = None
        self.cluster.metrics.return_value = "vllm:request_success_total 0\n"
        self.env.batch = Mock()
        with self.assertRaisesRegex(semantic.Blocked, "prefix_cache_queries_total"):
            semantic.run_case(self.env, "latency")
        self.env.batch.assert_not_called()

    def test_ttft_records_blocked_when_scraping_worker_metrics_fails(self):
        self.track_workers()
        for error in (
            subprocess.CalledProcessError(1, ["kubectl", "get", "--raw", "metrics"]),
            subprocess.TimeoutExpired("kubectl", 15),
            ConnectionRefusedError("worker metrics connection refused"),
        ):
            with self.subTest(error=type(error).__name__):
                self.cluster.metrics.side_effect = error
                output = self.root / type(error).__name__
                output.mkdir()
                with patch.object(semantic.Environment, "snapshot", self.env.snapshot):
                    with self.assertRaisesRegex(
                        RuntimeError, "qualification incomplete"
                    ):
                        semantic.execute(
                            self.cluster, self.settings, output, ["latency"]
                        )
                result = json.loads((output / "latency" / "result.json").read_text())
                self.assertEqual(result["status"], "blocked", result)
                self.assertIn("vLLM cache metrics", result["detail"])

    def test_incomplete_release_load_blocks_before_observing_the_cluster(self):
        self.track_workers()
        self.settings["load"]["classifier_cache_hit_fraction"] = 0.25
        del self.settings["load"]["requests_per_pool"]
        with patch.object(semantic.Environment, "snapshot", self.env.snapshot):
            with self.assertRaisesRegex(RuntimeError, "qualification incomplete"):
                semantic.execute(self.cluster, self.settings, self.root, ["latency"])
        result = json.loads((self.root / "latency" / "result.json").read_text())
        self.assertEqual(result["status"], "blocked", result)
        self.assertIn("requests_per_pool", result["detail"])
        self.env.snapshot.assert_not_called()
        self.cluster.metrics.assert_not_called()

    def test_ttft_blocks_on_worker_completions_without_a_request_receipt(self):
        serve = self.track_workers()

        def batch(_mode, requests, **_options):
            serve("reasoning")
            return [(self.response, {}, serve(pool)) for pool, _, _, _ in requests]

        self.env.batch = batch
        with self.assertRaisesRegex(
            semantic.Blocked, "reasoning: unattributed requests"
        ):
            semantic.run_case(self.env, "latency")

    def test_managed_modelcar_must_match_the_observed_runtime_image(self):
        pin = "registry/modelcar@sha256:" + "a" * 64
        other = "registry/modelcar@sha256:" + "b" * 64
        manifest = "sha256:" + "c" * 64
        finished = "2026-12-28T01:00:03Z"
        binding = {"modelcar_image": pin, "manifest_sha256": manifest}
        self.pod["spec"]["initContainers"] = [{"name": "modelcar", "image": pin}]
        self.pod["spec"]["containers"][0]["env"] = [
            {"name": "PRAXIS_MODELCAR_DIGEST", "value": pin.split("@")[1]},
            {"name": "PRAXIS_MODELCAR_MANIFEST_SHA256", "value": manifest},
        ]
        status = {
            "name": "modelcar",
            "image": other,
            "imageID": other,
            "state": {"terminated": {"exitCode": 0, "finishedAt": finished}},
        }
        self.pod["status"]["initContainerStatuses"] = [status]

        def check():
            return check_managed_modelcar(
                self.pod, image_receipts(self.pod), "praxis", binding
            )

        with self.assertRaisesRegex(RuntimeError, "ModelCar differs"):
            check()
        self.settings["release"].update(binding, model_delivery="modelcar_oci")
        self.pod["status"]["conditions"] = [{"type": "Ready", "status": "True"}]
        self.env.logs = Mock(
            return_value="2026-12-28T01:00:04Z semantic_classifier_model_warmed"
        )
        with self.assertRaisesRegex(RuntimeError, "ModelCar differs"):
            semantic.run_case(self.env, "readiness")
        self.cluster.port_forward.assert_not_called()
        evidence = json.loads((self.root / "startup.json").read_text())
        self.assertEqual(evidence["images"]["initContainers"][0]["imageID"], other)

        status.update(image="registry/modelcar", imageID="docker-pullable://" + pin)
        self.assertEqual(check(), finished)
        # The runtime reference can show the pinned manifest while the ID
        # reflects a resolved platform image or its configuration.
        status.update(image=pin, imageID="sha256:" + "d" * 64)
        self.assertEqual(check(), finished)
        del status["imageID"]
        with self.assertRaisesRegex(RuntimeError, "ModelCar differs"):
            check()

    def test_actual_p95_verdict_and_cache_mix(self):
        self.settings["load"] = dict(
            requests_per_pool=1,
            paired_runs=1,
            requests_per_second=2,
            concurrency=2,
            classifier_cache_hit_fraction=0.5,
            classifier_p95_ms=8,
            slo_source="test SLO",
        )
        serve = self.track_workers()
        for limit, source, exception in (
            (9, "SLO", None),
            (8, "SLO", None),
            (7, "SLO", RuntimeError),
            (None, "SLO", semantic.Blocked),
            (9, "", semantic.Blocked),
        ):
            with self.subTest(limit=limit, source=source):
                self.settings["load"].update(classifier_p95_ms=limit, slo_source=source)
                hits, misses, cached = 0, 0, set()

                def batch(mode, requests, **_options):
                    nonlocal hits, misses
                    results = []
                    for pool, prompt, _, _ in requests:
                        if mode == "auto":
                            hits += prompt in cached
                            misses += prompt not in cached
                            cached.add(prompt)
                        record = {
                            semantic.CLASSIFIER + key: value
                            for key, value in (
                                ("elapsed_us", 8000),
                                ("cache_hits", hits),
                                ("cache_misses", misses),
                            )
                        }
                        results.append((self.response, record, serve(pool)))
                    return results

                report_path = self.root / "latency.json"
                report_path.unlink(missing_ok=True)
                self.env.batch = Mock(side_effect=batch)
                with self.assertRaises(exception) if exception else nullcontext():
                    semantic.run_case(self.env, "latency")
                if exception is semantic.Blocked:
                    self.env.batch.assert_not_called()
                    self.assertFalse(report_path.exists())
                    continue
                report = json.loads(report_path.read_text())
                self.assertEqual(report["classifier_p95_ms"], 8)
                self.assertEqual(
                    report["classifier_cache_trials"][0],
                    {
                        "trial": 0,
                        "expected_hits": 1,
                        "cache_hits": 1,
                        "cache_misses": 1,
                    },
                )

    def test_local_latency_keeps_defaults_without_a_release_profile(self):
        del self.settings["release"]
        del self.settings["load"]
        self.settings.update(semantic.local_settings())
        serve = self.track_workers()
        misses = 0

        def batch(mode, requests, **options):
            nonlocal misses
            if options.get("rate"):
                # Simulate a slow worker: every earlier stream is still active
                # at the scheduled start of the next request.
                self.assertLessEqual(len(requests), options["concurrency"])
            rows = []
            for pool, _, _, _ in requests:
                misses += int(mode == "auto")
                rows.append(
                    (
                        self.response,
                        {
                            semantic.CLASSIFIER + "elapsed_us": 100,
                            semantic.CLASSIFIER + "cache_hits": 0,
                            semantic.CLASSIFIER + "cache_misses": misses,
                        },
                        serve(pool),
                    )
                )
            return rows

        self.env.batch = batch
        semantic.run_case(self.env, "latency")
        report = json.loads((self.root / "latency.json").read_text())
        self.assertIsNone(report["slo_ms"])
        self.assertEqual((report["requests_per_pool"], report["paired_runs"]), (2, 3))
        self.assertTrue(report["vllm_prefix_cache_matched"])

    def test_unexpected_cache_hits_fail_even_if_p95_is_under_budget(self):
        record = {
            semantic.CLASSIFIER + key: 0 for key in ("cache_hits", "cache_misses")
        }
        record[semantic.CLASSIFIER + "elapsed_us"] = 100
        serve = self.track_workers()

        def batch(mode, requests, **_options):
            rows = []
            for pool, _, _, _ in requests:
                if mode == "auto":
                    record[semantic.CLASSIFIER + "cache_hits"] += 1
                rows.append((self.response, record.copy(), serve(pool)))
            return rows

        self.env.batch = batch
        with self.assertRaisesRegex(RuntimeError, "cache cohort differs"):
            semantic.run_case(self.env, "latency")
        evidence = json.loads((self.root / "latency.json").read_text())
        self.assertEqual(evidence["classifier_cache_trials"][0]["cache_hits"], 2)

    @patch("semantic_rollout.run")
    def test_flapping_pod_and_missing_watch_cannot_qualify_readiness(self, _probe):
        del self.settings["release"]
        self.pod["status"]["conditions"] = [
            {
                "type": "Ready",
                "status": "True",
                "lastTransitionTime": "2026-12-28T01:00:09Z",
            }
        ]
        self.env.rollout_dir = self.root
        self.env.logs = Mock(
            return_value='2026-12-28T01:00:05Z {"fields":{"message":"semantic_classifier_model_warmed"}}'
        )
        path = self.root / "pod-watch.log"
        with self.assertRaises(semantic.Blocked):
            semantic.run_case(self.env, "readiness")
        path.write_text(
            "ADDED|uid||\nMODIFIED|uid|True|2026-12-28T01:00:03Z\n"
            "MODIFIED|uid|False|2026-12-28T01:00:04Z\n"
            "MODIFIED|uid|True|2026-12-28T01:00:09Z\n"
        )
        with self.assertRaisesRegex(RuntimeError, "before warmup"):
            semantic.run_case(self.env, "readiness")
        path.write_text("ADDED|uid|True|2026-12-28T01:00:09Z\n")
        with self.assertRaises(semantic.Blocked):
            semantic.run_case(self.env, "readiness")
        path.write_text(
            "ADDED|uid||\nMODIFIED|unrelated|True|2026-12-28T01:00:07Z\n"
            "MODIFIED|uid|True|"
        )
        watcher = Mock()
        self.env.pod_watch = watcher

        def flush_ready():
            if watcher.poll.call_count == 2:
                with path.open("a") as log:
                    log.write("2026-12-28T01:00:09Z\n")
            return None

        watcher.poll.side_effect = flush_ready
        semantic.run_case(self.env, "readiness")
        self.assertEqual(watcher.poll.call_count, 2)
        evidence = json.loads((self.root / "startup.json").read_text())
        self.assertEqual(
            evidence["first_ready"]["lastTransitionTime"], "2026-12-28T01:00:09Z"
        )

    def test_pod_watch_exit_blocks_only_if_first_ready_is_missing(self):
        path = self.root / "pod-watch.log"
        path.write_text("ADDED|uid||\n")
        watcher = Mock()
        watcher.poll.return_value = 1
        with self.assertRaisesRegex(semantic.Blocked, "watch exited with status 1"):
            first_pod_ready(path, "uid", watcher=watcher)
        self.assertEqual(watcher.poll.call_count, 1)
        path.write_text("ADDED|uid||\nMODIFIED|uid|True|2026-12-28T01:00:09Z\n")
        self.assertEqual(
            first_pod_ready(path, "uid", watcher=watcher),
            {"lastTransitionTime": "2026-12-28T01:00:09Z"},
        )

    def test_live_pod_watch_without_ready_times_out_as_blocked(self):
        path = self.root / "pod-watch.log"
        path.write_text("ADDED|uid||\n")
        watcher = Mock()
        watcher.poll.return_value = None

        def short_wait(description, observe, *, timeout):
            self.assertGreater(timeout, 0)
            return wait_for(description, observe, timeout=0.001)

        with patch("semantic_rollout.wait_for", side_effect=short_wait):
            with self.assertRaisesRegex(semantic.Blocked, "timed out.*Pod uid"):
                first_pod_ready(path, "uid", watcher=watcher)

    def test_kind_keeps_the_pod_watch_active_through_readiness(self):
        watch = Mock()
        watch_active = False

        @contextmanager
        def capture(_cluster, _path):
            nonlocal watch_active
            watch_active = True
            try:
                yield watch
            finally:
                watch_active = False

        def readiness(_cluster, _settings, _output, cases, **options):
            self.assertEqual(cases, ("readiness",))
            self.assertTrue(watch_active)
            self.assertIs(options["pod_watch"], watch)

        self.cluster.ready_pods.return_value = ["picker"]
        self.cluster.metrics.return_value = "llm_d_epp_ready_endpoints 2\n"
        with (
            patch.dict(
                "os.environ",
                {
                    "REAL_EPP_CASE": "readiness",
                    "REAL_EPP_RELEASE_DIR": "",
                    "REAL_EPP_OUTPUT_DIR": str(self.root),
                },
            ),
            patch("semantic.signal.signal"),
            patch.multiple(
                semantic,
                build_gateway=Mock(),
                model_image=Mock(),
                deploy=Mock(),
                kind_cluster=Mock(return_value=nullcontext((self.cluster, self.root))),
                capture_pod_history=capture,
                execute=Mock(side_effect=readiness),
            ),
        ):
            semantic.main()
        self.assertFalse(watch_active)

    def test_endpoint_watch_requires_the_right_pod_service_and_start(self):
        path = self.root / "endpoint-watch.jsonl"
        header = {"service": "gateway", "started": 1}
        event = {
            "type": "MODIFIED",
            "service": "gateway",
            "ready_uids": ["uid"],
            "managed_by": "endpointslice-controller.k8s.io",
            "observed": 8,
        }

        def read(start, *events):
            path.write_text("".join(json.dumps(row) + "\n" for row in (start, *events)))
            return first_service_endpoint(
                path, "uid", "gateway", "1970-01-01T00:00:03Z"
            )

        self.assertEqual(read(header, dict(event, ready_uids=["other"]), event), 8)
        self.assertEqual(
            read(
                header,
                dict(event, managed_by="custom", triggered_at="1970-01-01T00:00:06Z"),
            ),
            6,
        )
        with self.assertRaises(semantic.Blocked):
            read(header, dict(event, managed_by="custom"))
        for start, record in (
            (dict(header, started=4), event),
            (header, dict(event, service="other")),
            (header, dict(event, type="ERROR")),
            (header, dict(event, ready_uids=[])),
        ):
            with self.assertRaises(semantic.Blocked):
                read(start, record)
