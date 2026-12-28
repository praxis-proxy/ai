# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

"""Qualify embedded classification and pool-specific real EPP selection."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict
from datetime import datetime
import ipaddress
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import signal
import subprocess
import time
import uuid

from request_log import WORKER_INGRESS
from run import (
    REPO,
    READY,
    Cluster,
    build_gateway,
    chat,
    interrupted,
    kind_cluster,
    metric_total,
    require,
    run,
    stream_chat,
    wait_for,
    worker_counters,
)
from semantic_fixture import FIELDS, POOLS, PORTS, deploy, model_image

PROMPTS = {
    "small": "What is the capital of Portugal?",
    "reasoning": (
        "Prove by mathematical induction that the sum of the first n odd "
        "positive integers equals n squared."
    ),
}
LABELS = {"small": "SIMPLE", "reasoning": "REASONING"}
CLASSIFIER = "metadata.semantic_classifier."
POLICY = "metadata.complexity_policy."
MODEL = "metadata.model_selection.effective_model"
POOL = "metadata.intelligent_route.cluster"
RUN_CASES = (
    "simple",
    "reasoning",
    "respect-client",
    "disabled",
    "low-margin",
    "overload",
    "timeout",
    "header",
    "affinity",
    "readiness",
    "latency",
)


def records(log):
    for line in log.splitlines():
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict):
            yield data


def add_receipts(index, pod, pool, kind, log):
    """Keep an allowlist of fields and index inputs by the client's request ID."""
    if kind == "worker":
        for line in log.splitlines():
            if line.startswith(WORKER_INGRESS):
                request_id = json.loads(line.removeprefix(WORKER_INGRESS))
                if request_id:
                    index[request_id]["worker"].append({"pool": pool, "pod": pod})
        return
    for event in records(log):
        if kind == "gateway":
            fields = event.get("fields", event)
            if fields.get("message") == "access" and "record" in fields:
                fields = json.loads(fields["record"])
            key = fields.get("request_header.x-request-id")
            if key:
                record = {name: fields[name] for name in FIELDS if name in fields}
                index[key][kind].append(record)
        else:
            # llm-d-router uses the OpenTelemetry "body" field for messages.
            message = event.get("body", event.get("msg"))
            key = event.get("x-request-id")
            if key and message in ("EPP received request", "Request handled"):
                phase = "epp_ingress" if message == "EPP received request" else "pick"
                index[key][phase].append(
                    {"pool": pool, "pod": pod, "endpoint": event.get("endpoint")}
                )


def endpoint_of(pod, port):
    address = ipaddress.ip_address(pod["status"]["podIP"])
    return f"[{address}]:{port}" if address.version == 6 else f"{address}:{port}"


def assert_route(
    events,
    response,
    *,
    pool=None,
    model=None,
    label=None,
    outcome=None,
    error=None,
    pods=None,
):
    gateway = events.get("gateway", [])
    require(len(gateway) == 1, f"{response.request_id}: expected one gateway record")
    record = gateway[0]
    require(
        str(record.get("status")) == str(response.status),
        "gateway and client status differ",
    )
    if error:
        require(
            response.status == 503 and response.error_code == error,
            f"expected 503/{error}",
        )
        require(
            record.get(POLICY + "degrade_reason") == error,
            f"policy did not record {error}",
        )
        causes = {"overload": "local_admission", "timeout": "local_deadline"}
        if error in causes:
            require(
                record.get(POLICY + "classifier_cause") == causes[error],
                f"expected classifier cause {causes[error]}",
            )
        if error == "timeout":
            require(
                record.get(POLICY + "caller_deadline_expired") in (None, "-"),
                "this listener must exercise a classifier-local timeout",
            )
        require(
            not any(events.get(stage) for stage in ("epp_ingress", "pick", "worker")),
            f"{response.request_id}: rejected request reached EPP or a worker",
        )
        return record
    require(
        response.has_completion and response.response_id == response.request_id,
        f"{response.request_id}: completion or request ID missing",
    )
    require(
        record.get(MODEL) == model and record.get(POOL) == pool,
        f"{response.request_id}: expected {model}/{pool}, got {record}",
    )
    if label is None:
        require(
            record.get(CLASSIFIER + "outcome") in (None, "-"),
            f"{response.request_id}: classifier ran on a bypass path",
        )
    else:
        if label != "*":
            require(
                record.get(CLASSIFIER + "label") == label,
                f"{response.request_id}: expected classifier label {label}",
            )
        require(
            record.get(CLASSIFIER + "outcome") == "classified",
            f"{response.request_id}: classifier did not produce usable evidence",
        )
        require(
            record.get(POLICY + "outcome") == outcome,
            f"{response.request_id}: expected policy outcome {outcome}",
        )
    names = ("epp_ingress", "pick", "worker")
    require(
        all(len(events.get(stage, [])) == 1 for stage in names),
        f"{response.request_id}: missing or duplicate EPP/worker receipt",
    )
    ingress, pick, worker = (events[stage][0] for stage in names)
    require(
        {ingress["pool"], pick["pool"], worker["pool"]} == {pool},
        f"{response.request_id}: EPP or worker belongs to a different pool",
    )
    require(
        ingress["pod"] == pick["pod"],
        "picker ingress and decision came from different pods",
    )
    require(
        pick["endpoint"] == pods[worker["pod"]]["endpoint"],
        f"{response.request_id}: worker differs from the EPP endpoint",
    )
    require(
        record.get("upstream") == pick["endpoint"],
        f"{response.request_id}: gateway upstream differs from the EPP endpoint",
    )
    return record


class Environment:
    def __init__(self, cluster, settings, output):
        self.cluster = cluster
        self.settings = settings
        self.output = output

    def logs(self, pod, container, *, timestamps=False):
        flags = ["--timestamps"] if timestamps else []
        return run(
            *self.cluster.kube,
            "logs",
            f"pod/{pod}",
            "-c",
            container,
            *flags,
            capture=True,
        )

    def pods(self, selector):
        return self.cluster.get("pods", "-l", selector)["items"]

    def snapshot(self):
        inventory = {}
        for pool, settings in self.settings["pools"].items():
            inference_pool = self.cluster.get(
                "inferencepool", settings["inference_pool"]
            )
            spec = inference_pool["spec"]
            selector = ",".join(
                f"{key}={value}"
                for key, value in (
                    spec["selector"].get("matchLabels") or spec["selector"]
                ).items()
            )
            require(
                spec["endpointPickerRef"]["name"] == settings["picker_service"],
                f"{pool}: InferencePool points at another picker Service",
            )
            service = self.cluster.get("service", settings["picker_service"])
            service_selector = ",".join(
                f"{k}={v}" for k, v in service["spec"]["selector"].items()
            )
            groups = (
                ("worker", selector, settings.get("worker_container", "worker")),
                (
                    "picker",
                    service_selector,
                    settings.get("picker_container", "picker"),
                ),
            )
            for kind, query, container in groups:
                pods = self.pods(query)
                require(
                    len(pods) >= (2 if kind == "worker" else 1),
                    f"{pool}: insufficient {kind} pods",
                )
                for pod in pods:
                    name = pod["metadata"]["name"]
                    require(
                        name not in inventory,
                        f"worker or picker {name} belongs to overlapping pools",
                    )
                    status = pod["status"]
                    require(
                        any(
                            item["type"] == "Ready" and item["status"] == "True"
                            for item in status.get("conditions", [])
                        ),
                        f"{name}: not Ready",
                    )
                    entry = {
                        "kind": kind,
                        "pool": pool,
                        "container": container,
                        "uid": pod["metadata"]["uid"],
                        "images": image_receipts(pod),
                    }
                    if kind == "worker":
                        (port,) = spec["targetPorts"]
                        entry["endpoint"] = endpoint_of(pod, port["number"])
                    inventory[name] = entry
        required_workers = [
            item for item in inventory.values() if item["kind"] == "worker"
        ]
        require(
            len({item["endpoint"] for item in required_workers})
            == len(required_workers),
            "worker endpoints appear in multiple pools",
        )
        return inventory

    def gateway(self, mode):
        listener = self.settings["listeners"][mode]
        (pod,) = self.pods(listener["selector"])
        return pod, listener

    def receipts(self, gateway, container, inventory):
        index = defaultdict(lambda: defaultdict(list))
        add_receipts(index, gateway, None, "gateway", self.logs(gateway, container))
        for name, pod in inventory.items():
            add_receipts(
                index, name, pod["pool"], pod["kind"], self.logs(name, pod["container"])
            )
        return index

    def save(self, name, data):
        (self.output / name).write_text(json.dumps(data, indent=2) + "\n")

    def batch(
        self,
        mode,
        requests,
        *,
        concurrency=1,
        rate=None,
        streaming=False,
        expected_error=None,
        alternate_error=None,
        requested_model=None,
        routing_hint=None,
        max_tokens=None,
    ):
        """Collect logs once per batch. Every success and rejection has its own receipt."""
        gateway, listener = self.gateway(mode)
        gateway_name = gateway["metadata"]["name"]
        container = listener.get("container", "praxis")
        inventory = self.snapshot()
        request = stream_chat if streaming else chat
        with self.cluster.port_forward(f"pod/{gateway_name}", listener["port"]) as port:
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = []
                in_flight = set()
                start = time.monotonic()
                for position, (pool, prompt, _, _) in enumerate(requests):
                    if rate:
                        time.sleep(max(0, start + position / rate - time.monotonic()))
                        in_flight = {
                            future for future in in_flight if not future.done()
                        }
                        require(
                            len(in_flight) < concurrency,
                            "the load generator reached its concurrency limit at the offered rate",
                        )
                    options = {
                        "model": requested_model
                        or self.settings["pools"][pool]["model"]
                    }
                    if routing_hint is not None:
                        options["routing_hint"] = routing_hint
                    if max_tokens is not None:
                        options["max_tokens"] = max_tokens
                    future = executor.submit(request, port, mode, prompt, **options)
                    futures.append(future)
                    if rate:
                        in_flight.add(future)
                responses = [future.result() for future in futures]
        rows = []

        def observations(_deadline):
            index = self.receipts(gateway_name, container, inventory)
            # On success, wait for the independent worker log as well as the gateway record.
            if all(
                index[r.request_id].get("gateway")
                and (
                    not r.has_completion
                    or (
                        index[r.request_id].get("worker")
                        and index[r.request_id].get("pick")
                    )
                )
                for r in responses
            ):
                return index
            return None

        try:
            index = wait_for("semantic request log receipts", observations, timeout=45)
        except RuntimeError:
            index = self.receipts(gateway_name, container, inventory)
        with (self.output / "requests.jsonl").open("a") as artifact:
            for response in responses:
                receipts = index[response.request_id]
                artifact.write(
                    json.dumps(
                        {
                            "mode": mode,
                            "response": asdict(response),
                            "receipts": receipts,
                            "gateway_uid": gateway["metadata"]["uid"],
                            "pods": {
                                item["pod"]: inventory[item["pod"]]
                                for stage in ("worker", "pick", "epp_ingress")
                                for item in receipts.get(stage, [])
                            },
                        }
                    )
                    + "\n"
                )
        current = self.snapshot()
        require(
            inventory == current,
            f"{mode}: pod IDs or images changed during attribution",
        )
        require(
            gateway["metadata"]["uid"] == self.gateway(mode)[0]["metadata"]["uid"],
            f"{mode}: gateway was replaced during attribution",
        )
        for response, (pool, _, label, outcome) in zip(
            responses, requests, strict=True
        ):
            error = expected_error
            if alternate_error and response.status == 503:
                error = alternate_error
            rows.append(
                (
                    response,
                    assert_route(
                        index[response.request_id],
                        response,
                        pool=pool,
                        model=self.settings["pools"][pool]["model"],
                        label=label,
                        outcome=outcome,
                        error=error,
                        pods=inventory,
                    ),
                    index[response.request_id],
                )
            )
        return rows


def image_receipts(pod):
    spec = pod["spec"]
    status = pod["status"]
    return {
        field: [
            {
                "name": container["name"],
                "image": container["image"],
                "imageID": by_name.get(container["name"], {}).get("imageID"),
                "restarts": by_name.get(container["name"], {}).get("restartCount"),
            }
            for container in spec.get(field, [])
        ]
        for field, status_field in (
            ("containers", "containerStatuses"),
            ("initContainers", "initContainerStatuses"),
        )
        for by_name in [
            {entry["name"]: entry for entry in status.get(status_field, [])}
        ]
    }


def local_settings():
    return {
        "namespace": "default",
        "listeners": {
            mode: {
                "selector": f"app={'praxis-disabled' if mode == 'disabled' else 'praxis'}",
                "port": port,
            }
            for mode, port in PORTS.items()
        },
        "pools": {
            pool: {
                "model": model,
                "inference_pool": f"model-{pool}",
                "picker_service": f"picker-{pool}",
            }
            for pool, model in POOLS.items()
        },
    }


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def assert_ready_order(warm, ready, init_completed=None):
    require(
        len(warm) == len(ready) == 1, "missing or ambiguous warmup and Ready events"
    )
    # Kubelet timestamps transitions at second precision.
    require(
        timestamp(warm[0]).replace(microsecond=0)
        <= timestamp(ready[0]["lastTransitionTime"]),
        "gateway became Ready before warmup",
    )
    if init_completed:
        require(
            timestamp(init_completed) <= timestamp(warm[0]),
            "ModelCar init completed after startup warmup",
        )


def check_managed_modelcar(gateway, images, container, binding):
    (init,) = [
        item
        for item in images["initContainers"]
        if item["name"] == binding.get("modelcar_container", "modelcar")
    ]
    require(
        init["image"] == binding["modelcar_image"] and init["imageID"],
        "ModelCar differs from the release pullspec or has no runtime image ID",
    )
    (ended,) = [
        item["state"].get("terminated")
        for item in gateway["status"]["initContainerStatuses"]
        if item["name"] == init["name"]
    ]
    require(ended and ended["exitCode"] == 0, "ModelCar init container did not succeed")
    values = {
        item["name"]: item.get("value")
        for workload in gateway["spec"]["containers"]
        if workload["name"] == container
        for item in workload.get("env", [])
    }
    require(
        values.get("PRAXIS_MODELCAR_DIGEST")
        == binding["modelcar_image"].split("@", 1)[1]
        and values.get("PRAXIS_MODELCAR_MANIFEST_SHA256") == binding["manifest_sha256"],
        "managed ModelCar environment pins differ from release",
    )
    return ended["finishedAt"]


def check_mounted_files(container, log_lines, binding):
    model_directory = PurePosixPath("/models/complexity")
    covering_mounts = [
        mount
        for mount in container.get("volumeMounts", [])
        if model_directory.is_relative_to(mount["mountPath"])
    ]
    require(covering_mounts, "the gateway must mount /models/complexity")
    mount = max(
        covering_mounts, key=lambda entry: len(PurePosixPath(entry["mountPath"]).parts)
    )
    require(mount.get("readOnly") is True, "the model volume must be read-only")
    warm = []
    for line in log_lines:
        _, _, body = line.partition(" ")
        for event in records(body):
            fields = event.get("fields", event)
            if fields.get("message") == "semantic_classifier_model_warmed":
                warm.append(fields)
    require(len(warm) == 1, "expected one structured classifier warmup record")
    record = warm[0]
    require(
        record.get("model_revision") == binding["model_revision"],
        "the warmed classifier model revision differs from the recorded revision",
    )
    expected_digest = binding["model_artifact_digest"]
    require(
        record.get("artifact_digest")
        in (expected_digest, f'Some("{expected_digest}")'),
        "the warmed model files differ from the recorded artifact digest",
    )
    return {
        "mount": mount,
        "model_revision": record["model_revision"],
        "artifact_digest": expected_digest,
    }


def check_readiness(env):
    gateway, listener = env.gateway("auto")
    name = gateway["metadata"]["name"]
    container = listener.get("container", "praxis")
    lines = env.logs(name, container, timestamps=True).splitlines()
    warm = [
        line.split(" ", 1)[0]
        for line in lines
        if "semantic_classifier_model_warmed" in line
    ]
    ready = [
        item
        for item in gateway["status"]["conditions"]
        if item["type"] == "Ready" and item["status"] == "True"
    ]
    images = image_receipts(gateway)
    evidence = {
        "pod": name,
        "uid": gateway["metadata"]["uid"],
        "warm": warm,
        "ready": ready,
        "images": images,
    }
    binding = env.settings.get("release")
    if binding:
        (gateway_image,) = [
            item for item in images["containers"] if item["name"] == container
        ]
        require(
            gateway_image["image"] == binding["gateway_image"]
            and gateway_image["imageID"],
            "gateway differs from the release pullspec or has no runtime image ID",
        )
        if binding["model_delivery"] == "mounted_files":
            (workload,) = [
                item
                for item in gateway["spec"]["containers"]
                if item["name"] == container
            ]
            evidence["mounted_model"] = check_mounted_files(workload, lines, binding)
        else:
            evidence["init_completed"] = check_managed_modelcar(
                gateway, images, container, binding
            )
        slices = env.cluster.get(
            "endpointslices", "-l", f"kubernetes.io/service-name={binding['service']}"
        )["items"]
        evidence["ready_endpoints"] = [
            endpoint["targetRef"]["uid"]
            for item in slices
            for endpoint in item["endpoints"]
            if endpoint.get("targetRef") and endpoint["conditions"].get("ready")
        ]
        require(
            evidence["uid"] in evidence["ready_endpoints"],
            "gateway not Ready in EndpointSlice",
        )
    env.save("startup.json", evidence)
    assert_ready_order(warm, ready, evidence.get("init_completed"))
    require(
        all(item["restarts"] == 0 for item in images["containers"]),
        "restarted gateway cannot establish initial readiness",
    )
    with env.cluster.port_forward(
        f"pod/{name}", listener.get("admin_port", 9901)
    ) as port:
        run(
            "curl",
            "-fsS",
            "--max-time",
            "5",
            f"http://127.0.0.1:{port}/ready",
            capture=True,
        )
        if binding and binding["model_delivery"] == "modelcar_oci":
            metrics = run(
                "curl",
                "-fsS",
                "--max-time",
                "5",
                f"http://127.0.0.1:{port}/metrics",
                capture=True,
            )
            require(
                metric_total(metrics, "praxis_ai_modelcar_info") == 1,
                "gateway did not verify the managed ModelCar",
            )


def percentile(samples, quantile):
    require(
        samples and all(math.isfinite(value) and value > 0 for value in samples),
        "missing or invalid timing samples",
    )
    return sorted(samples)[math.ceil(quantile * len(samples)) - 1]


def check_latency(env):
    settings = env.settings.get("load", {})
    count = settings.get("requests_per_pool", 5)
    repeats = settings.get("paired_runs", 3)
    rate = settings.get("requests_per_second", 0.5)
    concurrency = settings.get("concurrency", 4)
    max_tokens = settings.get("max_tokens", 24)
    require(
        type(count) is int
        and count > 0
        and type(repeats) is int
        and repeats > 0
        and type(concurrency) is int
        and concurrency > 0
        and type(max_tokens) is int
        and max_tokens >= 2
        and math.isfinite(rate)
        and rate > 0,
        "invalid load profile",
    )
    samples = []
    for trial in range(repeats):
        corpus = [
            (pool, f"{prompt} Reference {trial}-{i}.", LABELS[pool], "ok")
            for i in range(count)
            for pool, prompt in PROMPTS.items()
        ]
        random.Random(trial).shuffle(corpus)
        modes = ("auto", "respect") if trial % 2 == 0 else ("respect", "auto")
        for mode in modes:
            requests = (
                corpus
                if mode == "auto"
                else [(p, q, None, None) for p, q, _, _ in corpus]
            )
            # Prime each arm in the same order. Report this as a warm-cache comparison.
            env.batch(
                mode,
                requests,
                streaming=True,
                rate=rate,
                concurrency=concurrency,
                max_tokens=max_tokens,
            )
            results = env.batch(
                mode,
                requests,
                streaming=True,
                rate=rate,
                concurrency=concurrency,
                max_tokens=max_tokens,
            )
            for (pool, _, _, _), (response, record, _) in zip(
                requests, results, strict=True
            ):
                samples.append(
                    {
                        "trial": trial,
                        "mode": mode,
                        "pool": pool,
                        "id": response.request_id,
                        "ttft_ms": response.first_text * 1000,
                        "classifier_ms": (
                            float(record[CLASSIFIER + "elapsed_us"]) / 1000
                            if mode == "auto"
                            else None
                        ),
                    }
                )
    with (env.output / "samples.csv").open("w", newline="") as artifact:
        writer = csv.DictWriter(artifact, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    p95 = percentile(
        [row["classifier_ms"] for row in samples if row["mode"] == "auto"], 0.95
    )
    report = {
        "classifier_p95_ms": p95,
        "samples": len(samples),
        "cache": "warm",
        "requests_per_second": rate,
        "concurrency": concurrency,
        "max_tokens": max_tokens,
        "ttft": {},
    }
    slo = settings.get("classifier_p95_ms")
    if slo is not None:
        require(math.isfinite(slo) and slo > 0, "invalid documented classifier p95 SLO")
    for pool in POOLS:
        for label, quantile in (("p50", 0.50), ("p95", 0.95)):
            on, off = [
                percentile(
                    [
                        row["ttft_ms"]
                        for row in samples
                        if row["pool"] == pool and row["mode"] == mode
                    ],
                    quantile,
                )
                for mode in ("auto", "respect")
            ]
            report["ttft"][f"{pool}/{label}"] = {
                "on_ms": on,
                "off_ms": off,
                "delta_ms": on - off,
                "delta_percent": (on - off) * 100 / off,
            }
    report["slo_ms"] = slo
    report["slo_source"] = settings.get("slo_source")
    env.save("latency.json", report)
    if env.settings.get("release"):
        if slo is None or not settings.get("slo_source"):
            raise Blocked(
                "documented classifier p95 SLO and source are required for sign-off"
            )
        require(p95 <= slo, f"classifier p95 {p95:.2f} ms exceeds {slo} ms")


def cache_probe(env, mode, pool, pods, prompt, *, expected_worker=None):
    before = worker_counters(env.cluster, pods)
    label, outcome = (LABELS[pool], "ok") if mode == "auto" else (None, None)
    response, _, events = env.batch(mode, [(pool, prompt, label, outcome)])[0]
    worker = events["worker"][0]["pod"]

    def completed(deadline):
        after = worker_counters(env.cluster, pods, deadline=deadline)
        if after[worker][0] > before[worker][0]:
            return after
        return None

    after = wait_for(
        f"worker counters for {response.request_id}", completed, timeout=15
    )
    delta = {name: after[name][1] - before[name][1] for name in pods}
    with (env.output / "affinity.jsonl").open("a") as artifact:
        artifact.write(
            json.dumps(
                {
                    "mode": mode,
                    "pool": pool,
                    "pod": worker,
                    "request_id": response.request_id,
                    "expected_worker": expected_worker,
                    "cache_hit_delta": delta,
                }
            )
            + "\n"
        )
    if expected_worker is None:
        require(
            not any(delta.values()),
            f"{mode}/{pool}: novel prefix unexpectedly hit the cache",
        )
    else:
        require(
            worker == expected_worker and delta[worker] > 0,
            f"{mode}/{pool}: shared prefix did not hit on its warmed worker",
        )
    return worker


def check_affinity(env):
    inventory = env.snapshot()
    for pool, prompt in PROMPTS.items():
        pods = [
            name
            for name, item in inventory.items()
            if item["kind"] == "worker" and item["pool"] == pool
        ]
        # The pinned CPU worker needs a full 128-token cache block. Keep
        # the pool's prompt within the embedded classifier's 256-token cap.
        repeats = 22 if pool == "small" else 8
        for mode in ("auto", "respect"):
            prefixes = {}
            for _ in range(16):
                prefix = f"Reference {uuid.uuid4().hex}. " + (prompt + " ") * repeats
                worker = cache_probe(env, mode, pool, pods, prefix + "Please answer.")
                prefixes[worker] = prefix
                if len(prefixes) == 2:
                    break
            require(len(prefixes) == 2, f"{mode}/{pool}: could not warm two workers")
            for worker, prefix in prefixes.items():
                for suffix in ("Reply now.", "Please continue."):
                    cache_probe(
                        env, mode, pool, pods, prefix + suffix, expected_worker=worker
                    )


class Blocked(RuntimeError):
    """A release prerequisite or observation is missing."""


def run_case(env, case):
    simple = [("small", PROMPTS["small"], "SIMPLE", "ok")]
    reasoning = [("reasoning", PROMPTS["reasoning"], "REASONING", "ok")]
    bypass = [("small", PROMPTS["reasoning"], None, None)]
    if case == "simple":
        env.batch(
            "auto", simple, requested_model=env.settings["pools"]["reasoning"]["model"]
        )
    elif case == "reasoning":
        env.batch(
            "auto", reasoning, requested_model=env.settings["pools"]["small"]["model"]
        )
    elif case == "respect-client":
        env.batch("respect", bypass)
    elif case == "disabled":
        gateway, listener = env.gateway("disabled")
        name = gateway["metadata"]["name"]
        require(
            not any(
                "modelcar" in item["name"]
                for item in gateway["spec"].get("initContainers", [])
            ),
            "classification-disabled installation started a ModelCar",
        )
        require(
            not any(
                mount["mountPath"].startswith("/models/complexity")
                for container in gateway["spec"]["containers"]
                for mount in container.get("volumeMounts", [])
            ),
            "classification-disabled installation still mounts a ModelCar",
        )
        require(
            not any(
                variable["name"].startswith("PRAXIS_MODELCAR_")
                for container in gateway["spec"]["containers"]
                for variable in container.get("env", [])
            ),
            "classification-disabled installation still carries managed pins",
        )
        require(
            "semantic_classifier_model_warmed"
            not in env.logs(name, listener.get("container", "praxis")),
            "classification-disabled installation warmed a model",
        )
        env.batch("ordinary", bypass)
        env.batch("disabled", bypass)
    elif case == "low-margin":
        env.batch("auto", simple + reasoning)
        env.batch("low_margin", reasoning, expected_error="low_margin")
        record = env.batch(
            "fallback", [("small", PROMPTS["reasoning"], "REASONING", "degraded")]
        )[0][1]
        require(
            record.get(POLICY + "degrade_reason") == "low_margin",
            "wrong fallback reason",
        )
        env.batch("auto", simple + reasoning)
    elif case in ("overload", "timeout"):
        env.batch("auto", simple + reasoning)
        if case == "overload":
            requests = [
                ("small", PROMPTS["small"] + f" Confirm country {i}.", "*", "ok")
                for i in range(32)
            ]
            outcomes = env.batch(
                "overload", requests, concurrency=32, alternate_error="overload"
            )
        else:
            # A timed-out forward retains admission until it finishes. Use one
            # novel input so a later admission rejection cannot stand in for it.
            prompt = PROMPTS["small"] + f" Reference {uuid.uuid4().hex}."
            outcomes = env.batch(
                "timeout", [("small", prompt, "*", "ok")], expected_error="timeout"
            )
        require(
            any(response.status == 503 for response, _, _ in outcomes),
            f"failed to induce a real classifier {case}",
        )
        if case == "timeout":
            wait_for(
                "native worker admission to recover",
                lambda _: all(
                    response.has_completion
                    for response, _, _ in env.batch(
                        "auto", simple + reasoning, alternate_error="overload"
                    )
                ),
                timeout=45,
            )
        else:
            env.batch("auto", simple + reasoning)
    elif case == "header":
        for pool, expected in (("small", simple), ("reasoning", reasoning)):
            other = "reasoning" if pool == "small" else "small"
            env.batch(
                "auto", expected, routing_hint=env.settings["pools"][other]["model"]
            )
    elif case == "readiness":
        check_readiness(env)
    elif case == "affinity":
        check_affinity(env)
    elif case == "latency":
        check_latency(env)


def load_release(directory):
    path = Path(directory) / "release.json"
    settings = json.loads(path.read_text())
    binding = settings["release"]
    require(
        re.fullmatch(r"[^\s@]+@sha256:[a-f0-9]{64}", binding["gateway_image"]),
        "gateway_image must be a digest-pinned OCI pullspec",
    )
    delivery = binding["model_delivery"]
    require(
        delivery in ("mounted_files", "modelcar_oci"),
        "model_delivery must be mounted_files or modelcar_oci",
    )
    if delivery == "modelcar_oci":
        require(
            re.fullmatch(r"[^\s@]+@sha256:[a-f0-9]{64}", binding["modelcar_image"]),
            "modelcar_image must be a digest-pinned OCI pullspec",
        )
        require(
            re.fullmatch(r"sha256:[a-f0-9]{64}", binding["manifest_sha256"]),
            "manifest_sha256 must be independently pinned",
        )
    else:
        require(
            binding.get("model_revision"),
            "mounted files require the pinned model_revision",
        )
        require(
            re.fullmatch(r"blake3:[a-f0-9]{64}", binding["model_artifact_digest"]),
            "mounted files require the qualified model_artifact_digest",
        )
    require(
        set(settings["pools"]) == set(POOLS),
        "release must identify the two expected pools",
    )
    for key in (
        "gateway_revision",
        "deployment_revision",
        "classifier_revision",
        "policy_revision",
        "overlay_revision",
        "workload_revisions",
    ):
        require(binding.get(key), f"release evidence requires {key}")
    require(
        len({pool["model"] for pool in settings["pools"].values()}) == 2,
        "each pool needs its own public model",
    )
    return settings


def execute(cluster, settings, output, cases):
    failures = []
    for case in cases:
        directory = output / case
        directory.mkdir()
        env = Environment(cluster, settings, directory)
        try:
            run_case(env, case)
        except Blocked as failure:
            failures.append(case)
            result = {"status": "blocked", "detail": str(failure)}
        except (
            RuntimeError,
            ValueError,
            KeyError,
            OSError,
            subprocess.SubprocessError,
        ) as failure:
            failures.append(case)
            result = {"status": "fail", "detail": str(failure)}
        else:
            result = {"status": "pass"}
        env.save("result.json", {"case": case, **result})
        print(f"{case}: {result}", flush=True)
    require(not failures, f"semantic qualification incomplete: {', '.join(failures)}")


def main():
    case = os.environ.get("REAL_EPP_CASE", "smoke")
    case_sets = {
        "smoke": (
            "simple",
            "reasoning",
            "respect-client",
            "disabled",
            "header",
            "readiness",
        ),
        "all": RUN_CASES,
        **{name: (name,) for name in RUN_CASES},
    }
    require(
        case in case_sets, f"unknown REAL_EPP_CASE {case!r}. Use {', '.join(case_sets)}"
    )
    root = Path(os.environ.get("REAL_EPP_OUTPUT_DIR", REPO / "target" / "semantic-epp"))
    output = root / uuid.uuid4().hex
    output.mkdir(parents=True)
    print(f"Semantic EPP artifacts: {output}", flush=True)
    directory = os.environ.get("REAL_EPP_RELEASE_DIR")
    signal.signal(signal.SIGTERM, interrupted)
    if directory:
        kubeconfig = os.environ.get("KUBECONFIG")
        require(
            kubeconfig and Path(kubeconfig).is_file(),
            "supply one explicit KUBECONFIG file",
        )
        settings = load_release(directory)
        (output / "release.json").write_text(json.dumps(settings, indent=2) + "\n")
        execute(
            Cluster(kubeconfig, namespace=settings["namespace"]),
            settings,
            output,
            case_sets[case],
        )
    else:
        settings = local_settings()
        (output / "local.json").write_text(json.dumps(settings, indent=2) + "\n")
        image = build_gateway(
            features="full,llmd-semantic-classifier,llmd-ext-proc", tag="semantic-epp"
        )
        image = model_image(image)
        with kind_cluster(image) as (cluster, directory):
            deploy(cluster, image, directory)
            # Wait for each EPP to observe both workers before collecting any probe receipts.
            for pool in POOLS:
                wait_for(
                    f"{pool} picker endpoints",
                    lambda deadline: any(
                        metric_total(
                            cluster.metrics(pod, 9090, deadline=deadline), READY
                        )
                        == 2
                        for pod in cluster.ready_pods(
                            f"picker-{pool}", deadline=deadline
                        )
                    ),
                    timeout=90,
                )
            execute(cluster, settings, output, case_sets[case])


if __name__ == "__main__":
    main()
