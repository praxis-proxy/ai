# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from run import Response
from semantic import (
    CLASSIFIER,
    MODEL,
    POLICY,
    POOL,
    add_receipts,
    assert_route,
    load_release,
)
from semantic_rollout import assert_ready_order, check_mounted_files
from semantic_latency import percentile
from semantic_fixture import EXAMPLES, FIXTURE, config, workload_resources


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.index = defaultdict(lambda: defaultdict(list))
        self.worker = {"worker-small": {"endpoint": "10.1.0.7:8000"}}
        for request in ("accepted", "rejected"):
            record = {
                "request_header.x-request-id": request,
                "status": 200 if request == "accepted" else 503,
                "upstream": "10.1.0.7:8000",
                MODEL: "small-model",
                POOL: "small",
                CLASSIFIER + "outcome": "classified",
                CLASSIFIER + "label": "SIMPLE",
                POLICY + "outcome": "ok",
                POLICY + "degrade_reason": "overload",
                POLICY + "classifier_cause": "local_admission",
            }
            log = json.dumps(
                {"fields": {"message": "access", "record": json.dumps(record)}}
            )
            add_receipts(self.index, "gateway", None, "gateway", log)
        for phase in ("EPP received request", "Request handled"):
            add_receipts(
                self.index,
                "picker-small",
                "small",
                "picker",
                json.dumps(
                    {
                        "body": phase,
                        "x-request-id": "accepted",
                        "endpoint": "10.1.0.7:8000",
                    }
                ),
            )
        add_receipts(
            self.index,
            "worker-small",
            "small",
            "worker",
            'real-epp chat request "accepted"',
        )

    def accepted(self, events):
        response = Response("accepted", 200, 0.1, None, "accepted", True)
        return assert_route(
            events,
            response,
            pool="small",
            model="small-model",
            label="SIMPLE",
            outcome="ok",
            pods=self.worker,
        )

    def rejected(self):
        response = Response(
            "rejected", 503, 0.1, None, None, False, error_code="overload"
        )
        assert_route(self.index["rejected"], response, error="overload")

    def test_request_ids_keep_success_and_rejection_independent(self):
        self.accepted(self.index["accepted"])
        self.rejected()

    def test_rejection_fails_on_epp_ingress_even_without_pick(self):
        self.index["rejected"]["epp_ingress"] = self.index["accepted"]["epp_ingress"]
        with self.assertRaisesRegex(RuntimeError, "rejected request reached EPP"):
            self.rejected()

    def test_wrong_pool_and_duplicate_receipts_fail(self):
        for key in ("worker", "pick", "epp_ingress", "gateway"):
            with self.subTest(key=key):
                records = deepcopy(self.index["accepted"])
                records[key].extend(records[key])
                with self.assertRaises(RuntimeError):
                    self.accepted(records)
        self.index["accepted"]["pick"][0]["pool"] = "reasoning"
        with self.assertRaisesRegex(RuntimeError, "different pool"):
            self.accepted(self.index["accepted"])

    def test_unattributed_pick_cannot_prove_success(self):
        self.index["accepted"].pop("pick")
        with self.assertRaisesRegex(RuntimeError, "missing or duplicate"):
            self.accepted(self.index["accepted"])

    def test_bypass_requires_absent_classifier_metadata(self):
        response = Response("accepted", 200, 0.1, None, "accepted", True)
        events = self.index["accepted"]
        options = dict(pool="small", model="small-model", pods=self.worker)
        with self.assertRaisesRegex(RuntimeError, "classifier ran"):
            assert_route(events, response, **options)
        events["gateway"][0][CLASSIFIER + "outcome"] = "-"
        assert_route(events, response, **options)

    def test_readiness_needs_warmup_before_the_ready_transition(self):
        warm = ["2026-12-27T12:00:01.500Z"]
        ready = [{"lastTransitionTime": "2026-12-27T12:00:02Z"}]
        assert_ready_order(warm, ready, "2026-12-27T12:00:01Z")
        with self.assertRaisesRegex(RuntimeError, "became Ready before warmup"):
            assert_ready_order(warm, [{"lastTransitionTime": "2026-12-27T12:00:00Z"}])
        with self.assertRaisesRegex(RuntimeError, "init completed after"):
            assert_ready_order(warm, ready, "2026-12-27T12:00:02Z")
        with self.assertRaisesRegex(RuntimeError, "missing or ambiguous"):
            assert_ready_order([], ready)

    def test_missing_latency_samples_cannot_pass(self):
        self.assertEqual(percentile([5, 15, 10], 0.95), 15)
        for samples in ([], [float("nan")], [0]):
            with (
                self.subTest(samples=samples),
                self.assertRaisesRegex(RuntimeError, "timing samples"),
            ):
                percentile(samples, 0.95)


class FixtureTests(unittest.TestCase):
    def test_disabled_has_no_producer_and_picker_names_are_pool_scoped(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML is needed only to render the local fixture")
        example = yaml.safe_load((EXAMPLES / "embedded-classifier.yaml").read_text())
        hosts = {
            "small": "picker-small.default.svc",
            "reasoning": "picker-reasoning.default.svc",
        }
        for enabled in (False, True):
            rendered = config(example, hosts, enabled=enabled)
            for chain in rendered["filter_chains"]:
                filters = chain["filters"]
                names = [item["filter"] for item in filters]
                if not enabled or chain["name"] == "respect":
                    self.assertNotIn("semantic_classifier", names)
                self.assertLess(names.index("policy"), names.index("intelligent_route"))
                self.assertNotIn("conditions", filters[names.index("policy")])
                self.assertEqual(
                    {
                        item["required_pool"]
                        for item in filters
                        if item["filter"] == "ext_proc"
                    },
                    set(hosts),
                )
        template = yaml.safe_load_all((FIXTURE / "workloads.yaml").read_text())
        pools = [
            item
            for item in workload_resources(template, "fixture", "default")
            if item["kind"] == "InferencePool"
        ]
        self.assertEqual(
            {item["spec"]["endpointPickerRef"]["name"] for item in pools},
            {"picker-small", "picker-reasoning"},
        )
        self.assertEqual(
            {item["spec"]["selector"]["matchLabels"]["app"] for item in pools},
            {"worker-small", "worker-reasoning"},
        )

    def test_local_workers_share_the_pinned_model_cache(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML is needed only to render the local fixture")
        template = yaml.safe_load_all((FIXTURE / "workloads.yaml").read_text())
        resources = list(workload_resources(template, "fixture", "default"))
        (claim,) = [
            item["metadata"]["name"]
            for item in resources
            if item["kind"] == "PersistentVolumeClaim"
        ]
        workers = [
            item["spec"]["template"]["spec"]
            for item in resources
            if item["kind"] == "Deployment"
            and item["metadata"]["name"].startswith("worker-")
        ]
        self.assertEqual(len(workers), 2)
        for worker in workers:
            self.assertIn(
                {"name": claim, "persistentVolumeClaim": {"claimName": claim}},
                worker["volumes"],
            )
            self.assertIn(
                {"name": claim, "mountPath": "/tmp/huggingface"},
                worker["containers"][0]["volumeMounts"],
            )

    def test_release_requires_independent_pins(self):
        settings = {
            "release": {
                "gateway_image": "gateway:latest",
                "modelcar_image": "model:latest",
                "manifest_sha256": "sha256:" + "0" * 64,
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "release.json").write_text(json.dumps(settings))
            with self.assertRaisesRegex(RuntimeError, "digest-pinned"):
                load_release(directory)


class MountedModelTests(unittest.TestCase):
    def setUp(self):
        self.binding = {
            "model_delivery": "mounted_files",
            "gateway_image": "registry.example/gateway@sha256:" + "1" * 64,
            "model_revision": "pinned-model-revision",
            "model_artifact_digest": "blake3:" + "2" * 64,
            **dict.fromkeys(
                (
                    "gateway_revision",
                    "deployment_revision",
                    "classifier_revision",
                    "policy_revision",
                    "overlay_revision",
                    "workload_revisions",
                ),
                "revision",
            ),
        }
        self.container = {
            "volumeMounts": [
                {"name": "model", "mountPath": "/models", "readOnly": True}
            ]
        }
        self.event = {
            "fields": {
                "message": "semantic_classifier_model_warmed",
                "model_revision": self.binding["model_revision"],
                "artifact_digest": f'Some("{self.binding["model_artifact_digest"]}")',
            }
        }

    def log(self):
        return ["2026-12-28T08:00:00Z " + json.dumps(self.event)]

    def test_mounted_delivery_requires_no_modelcar_oci_image(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "release.json"
            path.write_text(
                json.dumps(
                    {
                        "release": self.binding,
                        "pools": {"small": {"model": "a"}, "reasoning": {"model": "b"}},
                    }
                )
            )
            self.assertEqual(load_release(directory)["release"], self.binding)
        proof = check_mounted_files(self.container, self.log(), self.binding)
        self.assertEqual(
            proof["artifact_digest"], self.binding["model_artifact_digest"]
        )

    def test_mounted_delivery_checks_the_effective_mount_and_the_warmed_identity(self):
        self.container["volumeMounts"].append(
            {"name": "override", "mountPath": "/models/complexity"}
        )
        with self.assertRaisesRegex(RuntimeError, "read-only"):
            check_mounted_files(self.container, self.log(), self.binding)
        self.container["volumeMounts"].pop()
        self.event["fields"]["artifact_digest"] = "wrong"
        with self.assertRaisesRegex(RuntimeError, "files differ"):
            check_mounted_files(self.container, self.log(), self.binding)

    def test_managed_delivery_still_requires_a_separate_pin(self):
        self.binding.update(
            model_delivery="modelcar_oci",
            modelcar_image="registry.example/model:latest",
        )
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "release.json").write_text(
                json.dumps({"release": self.binding})
            )
            with self.assertRaisesRegex(
                RuntimeError, "modelcar_image must be a digest-pinned"
            ):
                load_release(directory)
