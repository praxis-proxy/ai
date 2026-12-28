# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

"""Read the first Ready transition from a Kubernetes rollout watch."""

from contextlib import contextmanager
from datetime import datetime
from pathlib import PurePosixPath
import json
import re
import subprocess

from run import json_log_records, metric_total, require, run, stop_process, wait_for


class Blocked(RuntimeError):
    """A release prerequisite or observation is missing."""


# kubectl emits one projected watch event per line, including the admission event
# for the new Pod. Pod specs and container environments never enter the evidence.
POD_EVENTS = (
    r'{.type}{"|"}{.object.metadata.uid}{"|"}'
    r'{.object.status.conditions[?(@.type=="Ready")].status}{"|"}'
    r'{.object.status.conditions[?(@.type=="Ready")].lastTransitionTime}{"\n"}'
)


@contextmanager
def capture_pod_history(cluster, path):
    with path.open("w") as watch_log:
        watcher = subprocess.Popen(
            (
                *cluster.kube[:-1],
                "get",
                "pods",
                "-l",
                "app=praxis",
                "--watch",
                "--output-watch-events",
                "-o",
                "jsonpath=" + POD_EVENTS,
            ),
            stdout=watch_log,
        )
        try:
            yield watcher
        finally:
            stop_process(watcher)


def timestamp(value):
    # Kubernetes can emit nanoseconds; Python 3.10 accepts microseconds.
    value = re.sub(r"(\.\d{6})\d+", r"\1", value)
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def first_pod_ready(path, uid, *, watcher=None):
    if not path.is_file():
        raise Blocked("missing pod-watch.log from the start of this rollout")

    def observe(_deadline):
        # Read after polling so an exited watch can still supply its last event.
        exit_code = watcher.poll() if watcher is not None else None
        added = False
        for line in path.read_text().splitlines(keepends=True):
            if watcher is not None and not line.endswith("\n"):
                break
            event, pod, ready, transition = line.rstrip("\n").split("|")
            if event == "ERROR":
                raise Blocked("Pod watch interrupted before first Ready")
            if pod != uid:
                continue
            if not added:
                if event != "ADDED" or ready:
                    raise Blocked(
                        "Pod watch must include creation before readiness conditions exist"
                    )
                added = True
            elif event == "ADDED":
                raise Blocked("Pod watch restarted before the first Ready transition")
            if event == "DELETED":
                raise Blocked("Pod deleted before Ready")
            if ready == "True":
                return {"lastTransitionTime": transition}
        if exit_code is not None:
            raise Blocked(
                f"Pod watch exited with status {exit_code} before first Ready for Pod {uid}"
            )
        return None

    if watcher is None:
        result = observe(None)
        if result is None:
            raise Blocked(f"missing first Ready transition for Pod {uid}")
        return result
    try:
        return wait_for(f"first Ready transition for Pod {uid}", observe, timeout=15)
    except Blocked:
        raise
    except RuntimeError as error:
        raise Blocked(str(error)) from error


def first_service_endpoint(path, uid, service, created):
    if not path.is_file():
        raise Blocked("missing endpoint-watch.jsonl from the start of this rollout")
    with path.open() as stream:
        header = json.loads(next(stream, "{}"))
        if (
            header.get("service") != service
            or header.get("started", float("inf")) >= timestamp(created).timestamp()
        ):
            raise Blocked(
                "EndpointSlice capture must start before creation of the gateway Pod"
            )
        for line in stream:
            event = json.loads(line)
            if event["type"] == "ERROR":
                raise Blocked(
                    "EndpointSlice watch interrupted before first ready endpoint"
                )
            if (
                event["type"] in ("ADDED", "MODIFIED")
                and event.get("service") == service
                and uid in event["ready_uids"]
            ):
                observed = event["observed"]
                if event.get("managed_by") == "endpointslice-controller.k8s.io":
                    # Native Service endpoints follow Pod Ready when publishNotReadyAddresses is off.
                    return observed
                if trigger := event.get("triggered_at"):
                    changed = timestamp(trigger).timestamp()
                    require(
                        changed <= observed,
                        "EndpointSlice change time is after its observation",
                    )
                    return changed
                raise Blocked(
                    "custom EndpointSlice controller needs a timestamp for the ready update"
                )
    raise Blocked(f"missing ready EndpointSlice observation for Pod {uid}")


def assert_ready_order(warm, ready, init_completed=None):
    require(
        len(warm) == len(ready) == 1, "missing or ambiguous warmup and Ready events"
    )
    warmed = timestamp(warm[0])
    first_ready = timestamp(ready[0]["lastTransitionTime"])
    if warmed.replace(microsecond=0) == first_ready:
        raise Blocked("warmup and Ready fall in the same kubelet timestamp second")
    require(warmed < first_ready, "gateway became Ready before warmup")
    if init_completed:
        require(
            timestamp(init_completed) <= warmed,
            "ModelCar init completed after startup warmup",
        )


def image_receipts(pod):
    spec = pod["spec"]
    status = pod["status"]
    return {
        field: [
            {
                "name": container["name"],
                "image": container["image"],
                "runtime_image": by_name.get(container["name"], {}).get("image"),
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


def gateway_receipt(pod, listener):
    (container,) = [
        c
        for c in image_receipts(pod)["containers"]
        if c["name"] == listener.get("container", "praxis")
    ]
    return {"pod": pod["metadata"]["name"], "uid": pod["metadata"]["uid"], **container}


def verify_pinned_image(receipt, expected, component):
    digest = expected.rsplit("@", 1)[-1]
    runtime_id = (receipt["imageID"] or "").rsplit("://", 1)[-1]
    # The status can identify the pinned manifest while the ID refers to the
    # resolved platform image. At least one runtime field must attest the pin.
    require(
        receipt["image"] == expected
        and runtime_id
        and (
            receipt["runtime_image"] == expected
            or runtime_id.rsplit("@", 1)[-1] == digest
        ),
        f"{component} differs from the release image or runtime identity is unverified",
    )


def check_managed_modelcar(gateway, images, container, binding):
    (init,) = [
        item
        for item in images["initContainers"]
        if item["name"] == binding.get("modelcar_container", "modelcar")
    ]
    verify_pinned_image(init, binding["modelcar_image"], "ModelCar")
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
        for event in json_log_records(body):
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
    env.save("startup.json", evidence)
    binding = env.settings.get("release")
    if binding:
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
    require(ready, "gateway is not currently Ready")
    if env.rollout_dir is None:
        raise Blocked("missing rollout observation directory")
    first = first_pod_ready(
        env.rollout_dir / "pod-watch.log", evidence["uid"], watcher=env.pod_watch
    )
    evidence["first_ready"] = first
    env.save("startup.json", evidence)
    assert_ready_order(warm, [first], evidence.get("init_completed"))
    if binding:
        service = binding["service"]
        service_spec = env.cluster.get("service", service)["spec"]
        require(
            not service_spec.get("publishNotReadyAddresses"),
            "Service publishes unready addresses",
        )
        observed = first_service_endpoint(
            env.rollout_dir / "endpoint-watch.jsonl",
            evidence["uid"],
            service,
            gateway["metadata"]["creationTimestamp"],
        )
        evidence["first_ready_endpoint_time"] = observed
        env.save("startup.json", evidence)
        require(
            observed >= timestamp(warm[0]).timestamp(),
            "Service endpoint observed ready before warmup",
        )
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
