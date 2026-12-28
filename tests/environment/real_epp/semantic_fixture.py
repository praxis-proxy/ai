# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

"""Render the disposable semantic fixture from the existing real-EPP manifests."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile

from run import FIXTURE, REPO, install_crds, install_picker_certificates, run

POOLS = {"small": "small-model", "reasoning": "reasoning-model"}
PORTS = {
    "auto": 8080,
    "respect": 8081,
    "disabled": 8082,
    "low_margin": 8083,
    "overload": 8084,
    "timeout": 8085,
    "fallback": 8086,
    "ordinary": 8087,
}
EXAMPLES = REPO / "examples" / "configs"
MOUNT = "/etc/praxis"
OVERLAY = "complexity-routing-overlay.json"
CACHE_CLAIM = "semantic-model-cache"
CLASSIFIER = "metadata.semantic_classifier."
FIELDS = [
    "request_header.x-request-id",
    "status",
    "upstream",
    "metadata.semantic_classifier.outcome",
    "metadata.semantic_classifier.label",
    "metadata.semantic_classifier.elapsed_us",
    CLASSIFIER + "cache_hits",
    CLASSIFIER + "cache_misses",
    "metadata.model_selection.effective_model",
    "metadata.intelligent_route.cluster",
    "metadata.complexity_policy.outcome",
    "metadata.complexity_policy.degrade_reason",
    "metadata.complexity_policy.classifier_cause",
    "metadata.complexity_policy.caller_deadline_expired",
]


def config(example, hosts, *, enabled):
    config = {
        "admin": {"metrics_address": "127.0.0.1:9901"},
        "listeners": [],
        "filter_chains": [],
        "clusters": [],
        "insecure_options": {"allow_private_endpoints": True},
    }
    pickers = []
    for pool, model in POOLS.items():
        host = hosts[pool]
        config["clusters"].append(
            {
                "name": f"{pool}-picker",
                "endpoints": [f"{host}:9002"],
                "trusted_private_endpoints": [host],
                "http": {"version": "h2"},
                "tls": {
                    "sni": host,
                    "ca": {"ca_path": "/etc/praxis-tls/ca.crt"},
                    "client_cert": {
                        "cert_path": "/etc/praxis-tls/client.crt",
                        "key_path": "/etc/praxis-tls/client.key",
                    },
                },
            }
        )
        pickers.append(
            {
                "filter": "ext_proc",
                "cluster": f"{pool}-picker",
                "required_pool": pool,
                "conditions": [{"when": {"headers": {"x-gateway-model-name": model}}}],
                "defer_request_processing": True,
                "endpoint_picker_protocol": True,
                "status_on_error": 503,
                "message_timeout_ms": 5000,
                "lifecycle_timeout_ms": 10000,
                "processing_mode": {
                    "request_body_mode": "full_duplex_streamed",
                    "response_header_mode": "send",
                    "response_body_mode": "full_duplex_streamed",
                },
            }
        )
    for mode, port in PORTS.items():
        if enabled == (mode == "disabled"):
            continue
        filters = deepcopy(example["filter_chains"][0]["filters"][:-1])
        producer, selection, router = filters[-3:]
        router["overlay_file"] = f"{MOUNT}/{OVERLAY}"
        if mode in ("respect", "ordinary", "disabled"):
            filters.remove(producer)
            selection["mode"] = "respect_client"
            selection.pop("complexity_policy")
        else:
            producer["workers"] = producer["queue_bound"] = 1
            policy = selection["complexity_policy"]
            policy["overlay_file"] = router["overlay_file"]
            policy["on_failure"]["low_margin"] = {"action": "reject", "status": 503}
            policy["on_failure"]["unavailable"] = {
                "action": "fallback",
                "model": POOLS["small"],
            }
            if mode in ("low_margin", "fallback"):
                for mapping in policy["mappings"].values():
                    mapping["min_margin"] = 10.0
            if mode == "fallback":
                policy["on_failure"]["low_margin"] = {
                    "action": "fallback",
                    "model": POOLS["small"],
                }
            if mode == "timeout":
                producer["timeout_ms"] = 1
        filters.insert(0, {"filter": "ai_operation"})
        filters.insert(
            -1,
            {
                "filter": "policy",
                "body_access": "read_only",
                "config_path": f"{MOUNT}/policy.yaml",
            },
        )
        filters.insert(
            0,
            {
                "filter": "access_log",
                "fields": FIELDS,
                "request_headers": ["x-request-id"],
                "sink": {"type": "stdout"},
            },
        )
        filters.extend(deepcopy(pickers))
        filters.append(
            {
                "filter": "endpoint_selector",
                "required": True,
                "source_header": "x-gateway-destination-endpoint",
                "status_on_required_failure": 503,
                "strip_header": True,
            }
        )
        config["listeners"].append(
            {"name": mode, "address": f"0.0.0.0:{port}", "filter_chains": [mode]}
        )
        config["filter_chains"].append({"name": mode, "filters": filters})
    return config


def workload_resources(template, image, namespace):
    """Use the same versions and worker middleware as the real-EPP suite."""
    # All local workers load the same pinned weights on the one kind node.
    yield {
        "apiVersion": "v1",
        "kind": "PersistentVolumeClaim",
        "metadata": {"name": CACHE_CLAIM},
        "spec": {
            "accessModes": ["ReadWriteOnce"],
            "resources": {"requests": {"storage": "4Gi"}},
        },
    }
    for resource in template:
        kind, name = resource["kind"], resource["metadata"]["name"]
        if kind not in ("Service", "InferencePool", "Deployment"):
            yield resource
        elif name != "praxis":
            for pool, model in POOLS.items():
                entry = deepcopy(resource)
                entry["metadata"]["name"] = f"{name}-{pool}"
                spec = entry["spec"]
                if kind == "Service":
                    spec["selector"]["app"] = f"picker-{pool}"
                elif kind == "InferencePool":
                    spec["selector"]["matchLabels"]["app"] = f"worker-{pool}"
                    spec["endpointPickerRef"]["name"] = f"picker-{pool}"
                else:
                    spec["selector"]["matchLabels"]["app"] = f"{name}-{pool}"
                    pod = spec["template"]
                    pod["metadata"]["labels"]["app"] = f"{name}-{pool}"
                    args = pod["spec"]["containers"][0]["args"]
                    if name == "picker":
                        args[args.index("--pool-name=model")] = (
                            f"--pool-name=model-{pool}"
                        )
                        args[args.index("--pool-namespace=default")] = (
                            f"--pool-namespace={namespace}"
                        )
                        args.extend(["--v=3", "--zap-encoder=json"])
                    else:
                        spec["strategy"] = {"type": "Recreate"}
                        args[args.index("--served-model-name=test-model")] = (
                            f"--served-model-name={model}"
                        )
                        container = pod["spec"]["containers"][0]
                        container["volumeMounts"].append(
                            {"name": CACHE_CLAIM, "mountPath": "/tmp/huggingface"}
                        )
                        pod["spec"]["volumes"].append(
                            {
                                "name": CACHE_CLAIM,
                                "persistentVolumeClaim": {"claimName": CACHE_CLAIM},
                            }
                        )
                yield entry
        else:
            for name, cfg in (
                ("praxis", "praxis-config"),
                ("praxis-disabled", "praxis-disabled"),
            ):
                entry = deepcopy(resource)
                entry["metadata"]["name"] = name
                spec = entry["spec"]
                spec["selector"]["matchLabels"]["app"] = name
                pod = spec["template"]
                pod["metadata"]["labels"]["app"] = name
                container = pod["spec"]["containers"][0]
                container["image"] = image
                container["env"] = [
                    {"name": key, "value": value}
                    for key, value in (
                        ("PRAXIS_LOG_FORMAT", "json"),
                        ("RAYON_NUM_THREADS", "1"),
                        ("RUST_LOG", "info"),
                    )
                ]
                container["readinessProbe"] = {
                    "exec": {
                        "command": [
                            "wget",
                            "-qO",
                            "/dev/null",
                            "http://127.0.0.1:9901/ready",
                        ]
                    },
                    "timeoutSeconds": 3,
                }
                pod["spec"]["volumes"][0]["configMap"]["name"] = cfg
                yield entry


def model_image(base):
    with tempfile.TemporaryDirectory(prefix="real-epp-model-") as directory:
        recipe = Path(directory) / "Containerfile"
        run(
            "python3",
            "scripts/fetch-classifier-model.py",
            f"{directory}/model",
            timeout=600,
        )
        recipe.write_text(f"FROM {base}\nCOPY model/ /models/complexity/\n")
        image = f"{base}-fixture"
        run(
            "podman",
            "build",
            "--pull=never",
            "-t",
            image,
            "-f",
            str(recipe),
            directory,
            timeout=600,
        )
        return image


def deploy(cluster, image, directory):
    import yaml

    install_crds(cluster, directory)
    hosts = {pool: f"picker-{pool}.{cluster.namespace}.svc" for pool in POOLS}
    install_picker_certificates(cluster, directory, hosts=tuple(hosts.values()))
    cluster.config_map(
        "picker-config", "picker.yaml", (FIXTURE / "picker.yaml").read_text()
    )
    cluster.config_map(
        "worker-ingress", "request_log.py", (FIXTURE / "request_log.py").read_text()
    )
    example = yaml.safe_load((EXAMPLES / "embedded-classifier.yaml").read_text())
    for name, enabled in (("praxis-config", True), ("praxis-disabled", False)):
        payload = {
            "praxis.yaml": json.dumps(config(example, hosts, enabled=enabled)),
            OVERLAY: (EXAMPLES / "data" / OVERLAY).read_text(),
            "policy.yaml": yaml.safe_dump(
                {
                    "routes": [
                        {
                            "llm": model,
                            "authorization": {
                                "pre_invocation": ["llm.input.max_tokens > 4096: deny"]
                            },
                        }
                        for model in POOLS.values()
                    ]
                }
            ),
        }
        resource = {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": name},
            "data": payload,
        }
        run(*cluster.kube, "apply", "-f", "-", input_text=json.dumps(resource))
    template = yaml.safe_load_all((FIXTURE / "workloads.yaml").read_text())
    resource_list = {
        "apiVersion": "v1",
        "kind": "List",
        "items": list(workload_resources(template, image, cluster.namespace)),
    }
    run(*cluster.kube, "apply", "-f", "-", input_text=json.dumps(resource_list))
    for pool in POOLS:
        cluster.rollout(f"worker-{pool}", timeout=660)
        cluster.rollout(f"picker-{pool}")
    cluster.rollout("praxis")
    cluster.rollout("praxis-disabled")
