# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

"""Exercise Praxis's llm-d routing against real EPP worker topologies."""

import concurrent.futures
import contextlib
import dataclasses
from http.client import parse_headers
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time
import uuid

from request_log import WORKER_ERROR, WORKER_INGRESS

FIXTURE = Path(__file__).resolve().parent
REPO = FIXTURE.parents[2]
KIND_NODE_IMAGE = (
    "docker.io/kindest/node:v1.37.0@"
    "sha256:a1ed56cfb0e7b93589bdf97c8cd566405a265939e3620fc4f5de89adff580ae5"
)
GIE_CRDS = "https://raw.githubusercontent.com/kubernetes-sigs/gateway-api-inference-extension/v1.6.2/config/crd/bases"
ROUTER_CRDS = (
    "https://raw.githubusercontent.com/llm-d/llm-d-router/"
    "16d145f3078621f2ed4a7b795259be4692c58505/config/crd/bases"
)
CRDS = {
    "inferencepools.inference.networking.k8s.io": f"{GIE_CRDS}/inference.networking.k8s.io_inferencepools.yaml",
    "inferenceobjectives.llm-d.ai": f"{ROUTER_CRDS}/llm-d.ai_inferenceobjectives.yaml",
    "inferencemodelrewrites.llm-d.ai": f"{ROUTER_CRDS}/llm-d.ai_inferencemodelrewrites.yaml",
}
READY = "llm_d_epp_ready_endpoints"
PICKS = "llm_d_epp_scheduler_attempts_total"
RUNNING = "llm_d_epp_request_running"
QUEUED = "llm_d_epp_flow_control_queue_size"
SUCCESS = "vllm:request_success_total"
CACHE_HITS = "vllm:prefix_cache_hits_total"
ENGINE_STOPPING = "[shutdown] API server: stopping engine client "
# vLLM v0.34.0 serializes EngineDeadError with this client message even
# when error stack logging is disabled.
ENGINE_DEAD_MESSAGE = "The server had an error while processing your request."

# The example allows 10 seconds for the picker lifecycle. Allow a further
# 5 seconds for failure delivery and scheduling overhead on the test host.
FAILURE_TIMEOUT = 15
COMPLETION_TIMEOUT = 120
PICKER_HOST = "picker.default.svc"
PICKER_MISSING_CERTIFICATE = "tls: client didn't provide a certificate"
PRAXIS_TLS_DIR = "/etc/praxis-tls"
PICKER_CLIENT_IDENTITY = (
    "      client_cert:\n"
    f"        cert_path: {PRAXIS_TLS_DIR}/client.crt\n"
    f"        key_path: {PRAXIS_TLS_DIR}/client.key\n"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def remaining_time(deadline, limit):
    if deadline is None:
        return limit
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("phase deadline expired")
    return min(remaining, limit)


def run(*args, timeout=30, capture=False, input_text=None, deadline=None):
    return subprocess.run(
        args,
        cwd=REPO,
        check=True,
        timeout=remaining_time(deadline, timeout),
        text=True,
        stdout=subprocess.PIPE if capture else None,
        input=input_text,
    ).stdout


def wait_for(description, check, timeout=60, *, deadline=None):
    expires = time.monotonic() + timeout
    deadline = expires if deadline is None else min(deadline, expires)
    try:
        while True:
            # Check the budget before starting another poll.
            remaining_time(deadline, timeout)
            observation = check(deadline)
            if observation:
                return observation
            time.sleep(remaining_time(deadline, 0.1))
    except (TimeoutError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"timed out waiting for {description}") from error


@contextlib.contextmanager
def restore_after(restore, *args):
    try:
        yield
    except BaseException:
        try:
            restore(*args)
        except Exception as error:
            print(f"Cleanup failed: {error}", flush=True)
        raise
    else:
        restore(*args)


def stop_process(process):
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def json_log_records(log):
    """Yield structured records from a log that may also contain plain text."""
    for line in log.splitlines():
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict):
            yield data


def metric_samples(metrics, name):
    pattern = rf"^{re.escape(name)}(?:\{{([^\n]*)\}})?\s+(\S+)"
    return [
        (labels, float(value)) for labels, value in re.findall(pattern, metrics, re.M)
    ]


def metric_total(metrics, name):
    samples = metric_samples(metrics, name)
    # Labelled counters and queue gauges may not exist before the first request.
    # Require the metric family so a renamed metric cannot look like zero.
    require(
        samples or re.search(rf"^# TYPE {re.escape(name)} ", metrics, re.M),
        f"missing metrics family {name}",
    )
    return sum(value for _, value in samples)


def picker_counts(metrics):
    counts = {}
    for labels, value in metric_samples(metrics, PICKS):
        endpoint = re.search(r'(?:^|,)endpoint_name="([^"]+)"', labels)
        if endpoint:
            pod = endpoint[1]
            counts[pod] = counts.get(pod, 0) + value
    return counts


@dataclasses.dataclass(frozen=True)
class Response:
    request_id: str
    status: int
    elapsed: float
    drop_reason: str | None
    response_id: str | None
    has_completion: bool
    engine_dead: bool = False
    first_text: float | None = None
    error_code: str | None = None


def is_chat_completion(payload):
    try:
        body = json.loads(payload)
    except ValueError:
        return False
    if not isinstance(body, dict) or body.get("object") != "chat.completion":
        return False
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    for choice in choices:
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict) or message.get("role") != "assistant":
            return False
        if not any(
            isinstance(message.get(field), str) for field in ("content", "reasoning")
        ):
            return False
    return True


def is_engine_dead_error(payload):
    try:
        body = json.loads(payload)
    except ValueError:
        return False
    error = body.get("error") if isinstance(body, dict) else None
    return error == {
        "type": "InternalServerError",
        "code": 500,
        "message": ENGINE_DEAD_MESSAGE,
        "param": None,
    }


def chat_command(port, request_id, timeout):
    return [
        "curl",
        "--disable",
        "--silent",
        "--show-error",
        "--noproxy",
        "127.0.0.1",
        "--max-time",
        str(timeout),
        "--header",
        "Content-Type: application/json",
        "--header",
        f"X-Request-ID: {request_id}",
        "--data-binary",
        "@-",
        f"http://127.0.0.1:{port}/v1/chat/completions",
    ]


def chat(
    port,
    case,
    prompt,
    *,
    max_tokens=1,
    ignore_eos=False,
    timeout=COMPLETION_TIMEOUT,
    model="test-model",
    routing_hint=None,
):
    request_id = str(uuid.uuid4())
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": 0,
        "max_tokens": max_tokens,
        "ignore_eos": ignore_eos,
    }
    start = time.monotonic()
    try:
        output = run(
            *chat_command(port, request_id, timeout),
            *(
                ["--header", f"X-Gateway-Model-Name: {routing_hint}"]
                if routing_hint is not None
                else []
            ),
            "--write-out",
            "\n%{http_code}\n%header{x-llm-d-request-dropped-reason}\n%header{x-request-id}",
            capture=True,
            input_text=json.dumps(body),
            timeout=timeout,
        )
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
        if isinstance(error, subprocess.TimeoutExpired) or error.returncode == 28:
            raise RuntimeError(
                f"{case} request {request_id} exceeded its {timeout}s deadline"
            ) from error
        raise RuntimeError(f"{case} request {request_id}: {error}") from error
    # curl appends status and headers after the body, which may contain newlines.
    payload, code, drop_reason, response_id = output.rsplit("\n", 3)
    status = int(code)
    error_code = None
    if status >= 400:
        try:
            error_code = json.loads(payload)["error"]["code"]
        except (ValueError, KeyError, TypeError):
            pass
    result = Response(
        request_id,
        status,
        time.monotonic() - start,
        drop_reason or None,
        response_id or None,
        status == 200 and is_chat_completion(payload),
        engine_dead=status == 500 and is_engine_dead_error(payload),
        error_code=error_code,
    )
    print(f"{case}: {result}", flush=True)
    require(
        result.elapsed < timeout,
        f"{case} request {request_id} exceeded its {timeout}s deadline",
    )
    return result


def read_chat_events(stream, label, start):
    completion_id = None
    first_text = None
    text_events = 0
    finished = False
    done = False
    data = []
    for line in stream:
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            data.append(line.removeprefix(b"data:").removeprefix(b" "))
        if line or not data:
            continue
        require(not done, f"{label}: received another event after [DONE]")
        event = b"\n".join(data)
        data.clear()
        if event == b"[DONE]":
            require(
                finished,
                f"{label}: received [DONE] before choice 0 reported a finish reason",
            )
            done = True
            continue
        try:
            chunk = json.loads(event)
        except ValueError as error:
            raise RuntimeError(f"{label}: invalid SSE JSON") from error
        require(
            isinstance(chunk, dict)
            and chunk.get("object") == "chat.completion.chunk"
            and "error" not in chunk,
            f"{label}: expected a chat completion chunk",
        )
        chunk_id = chunk.get("id")
        require(
            isinstance(chunk_id, str) and chunk_id,
            f"{label}: expected a nonempty completion ID",
        )
        if completion_id is None:
            completion_id = chunk_id
        require(
            chunk_id == completion_id,
            f"{label}: completion ID changed within the stream",
        )
        choices = chunk.get("choices")
        require(
            isinstance(choices, list) and len(choices) == 1,
            f"{label}: expected exactly one choice per chat chunk",
        )
        require(not finished, f"{label}: received a choice after it finished")
        choice = choices[0]
        index = choice.get("index") if isinstance(choice, dict) else None
        require(type(index) is int and index == 0, f"{label}: expected choice 0")
        delta = choice.get("delta")
        require(isinstance(delta, dict), f"{label}: expected a choice delta")
        content = delta.get("content")
        require(
            content is None or isinstance(content, str),
            f"{label}: expected text or null in delta.content",
        )
        if content:
            if first_text is None:
                first_text = time.monotonic() - start
            text_events += 1
        reason = choice.get("finish_reason")
        if reason is not None:
            require(
                reason in ("stop", "length"), f"{label}: invalid text finish reason"
            )
            finished = True
    require(done and not data, f"{label}: missing terminal [DONE] or incomplete SSE")
    require(text_events >= 2, f"{label}: expected multiple generated text events")
    return first_text, text_events


def stream_chat(port, case, prompt, *, model="test-model", max_tokens=24):
    request_id = str(uuid.uuid4())
    label = f"{case} request {request_id}"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "n": 1,
        "temperature": 0,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    start = time.monotonic()
    with subprocess.Popen(
        [
            *chat_command(port, request_id, COMPLETION_TIMEOUT),
            "--include",
            "--no-buffer",
        ],
        cwd=REPO,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as client:
        try:
            with client.stdin:
                client.stdin.write(json.dumps(body).encode())
            status_line = client.stdout.readline().split()
            require(
                status_line[1:2] == [b"200"],
                f"{label}: expected HTTP 200, got {status_line}",
            )
            headers = parse_headers(client.stdout)
            require(
                headers.get_content_type() == "text/event-stream",
                f"{label}: expected a text/event-stream response",
            )
            first_text, text_events = read_chat_events(client.stdout, label, start)
            code = client.wait()
            require(code == 0, f"{label}: curl exited with status {code}")
        finally:
            if client.poll() is None:
                client.kill()
    elapsed = time.monotonic() - start
    print(
        f"{label}: text_events={text_events} first_text={first_text:.3f}s "
        f"elapsed={elapsed:.3f}s done=True",
        flush=True,
    )
    return Response(
        request_id,
        200,
        elapsed,
        None,
        headers.get("x-request-id"),
        True,
        first_text=first_text,
    )


class Cluster:
    def __init__(self, kubeconfig, *, namespace="default"):
        self.namespace = namespace
        self.kubeconfig = Path(kubeconfig)
        self._diagnostics_attempted = False
        self.kube = (
            "kubectl",
            "--kubeconfig",
            str(self.kubeconfig),
            "--namespace",
            namespace,
            "--request-timeout=10s",
        )

    def get(self, *args, deadline=None):
        return json.loads(
            run(*self.kube, "get", *args, "-o", "json", capture=True, deadline=deadline)
        )

    def pods(self, app, *, deadline=None):
        return self.get("pods", "-l", f"app={app}", deadline=deadline)["items"]

    def ready_pods(self, app, *, deadline=None):
        return self.ready_pods_matching(f"app={app}", deadline=deadline)

    def ready_pods_matching(self, selector, *, deadline=None):
        return [
            pod["metadata"]["name"]
            for pod in self.get("pods", "-l", selector, deadline=deadline)["items"]
            if "deletionTimestamp" not in pod["metadata"]
            and any(
                c["type"] == "Ready" and c["status"] == "True"
                for c in pod["status"].get("conditions", [])
            )
        ]

    def rollout(self, name, timeout=180):
        start = time.monotonic()
        # The command's watch should be bounded by rollout status itself.
        run(
            *self.kube[:-1],
            "rollout",
            "status",
            f"deployment/{name}",
            f"--timeout={timeout}s",
            timeout=timeout + 15,
        )
        print(f"{name} rollout ready in {time.monotonic() - start:.1f}s", flush=True)

    def scale(self, deployment, replicas, *, deadline=None):
        run(
            *self.kube,
            "scale",
            f"deployment/{deployment}",
            f"--replicas={replicas}",
            deadline=deadline,
        )

    def config_map(self, name, key, value):
        data = {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": name},
            "data": {key: value},
        }
        run(*self.kube, "apply", "-f", "-", input_text=json.dumps(data))

    def apply_file(self, path):
        run(*self.kube, "apply", "-f", "-", input_text=Path(path).read_text())

    def delete(self, resource):
        run(*self.kube, "delete", resource)

    def metrics(self, pod, port, *, deadline=None):
        path = f"/api/v1/namespaces/{self.namespace}/pods/{pod}:{port}/proxy/metrics"
        return run(
            *self.kube,
            "get",
            "--raw",
            path,
            capture=True,
            timeout=15,
            deadline=deadline,
        )

    def worker_requests(self, pod):
        logs = run(*self.kube, "logs", f"pod/{pod}", "-c", "worker", capture=True)
        requests = []
        for line in logs.splitlines():
            if line.startswith(WORKER_INGRESS):
                requests.append(json.loads(line.removeprefix(WORKER_INGRESS)))
        return requests

    @contextlib.contextmanager
    def follow_worker_logs(self, *, deadline):
        with contextlib.ExitStack() as cleanup:
            captures = {}
            followers = {}
            for pod in self.pods("worker", deadline=deadline):
                name = pod["metadata"]["name"]
                log = cleanup.enter_context(tempfile.TemporaryFile())
                # Drop kubectl's per-request timeout for the streaming call.
                follower = subprocess.Popen(
                    (
                        *self.kube[:-1],
                        "logs",
                        f"pod/{name}",
                        "-c",
                        "worker",
                        "--follow",
                        "--tail=1",
                    ),
                    stdout=log,
                )
                cleanup.enter_context(restore_after(stop_process, follower))
                captures[name] = log
                followers[name] = follower

            def attached(_deadline):
                for name, follower in followers.items():
                    require(
                        follower.poll() is None,
                        f"kubectl logs exited before scale-down for {name}: {follower.returncode}",
                    )
                # The backlog line confirms each follower has attached.
                return all(os.fstat(log.fileno()).st_size for log in captures.values())

            try:
                wait_for("worker log followers to attach", attached, deadline=deadline)
                yield captures
            except BaseException:
                limit = 16 * 1024
                for name, log in captures.items():
                    exit_code = followers[name].poll()
                    if exit_code is not None:
                        print(
                            f"Worker log follower for {name} exited with status {exit_code}",
                            flush=True,
                        )
                    try:
                        size = os.fstat(log.fileno()).st_size
                        tail = os.pread(log.fileno(), limit, max(0, size - limit))
                        if tail:
                            print(
                                f"Captured worker log tail for {name}:\n"
                                f"{tail.decode(errors='replace').rstrip()}",
                                flush=True,
                            )
                    except OSError as error:
                        print(
                            f"Could not read captured logs for {name}: {error}",
                            flush=True,
                        )
                raise

    def picker_metrics(self, *, deadline=None):
        pods = self.ready_pods("picker", deadline=deadline)
        require(len(pods) == 1, f"expected one ready EPP pod, got {pods}")
        return self.metrics(pods[0], 9090, deadline=deadline)

    def picker_observes(self, name, count, *, deadline=None):
        samples = metric_samples(self.picker_metrics(deadline=deadline), name)
        return bool(samples) and sum(value for _, value in samples) == count

    def wait_for_workers(self, count):
        wait_for(
            f"EPP to see {count} ready workers",
            lambda deadline: (
                len(self.ready_pods("worker", deadline=deadline)) == count
                and self.picker_observes(READY, count, deadline=deadline)
            ),
        )

    def wait_for_pd_workers(self, count):
        selector = "llm-d.ai/pd-contract=true"
        wait_for(
            f"EPP to see {count} ready P/D workers",
            lambda deadline: (
                len(self.ready_pods_matching(selector, deadline=deadline)) == count
                and self.picker_observes(READY, count, deadline=deadline)
            ),
        )

    @contextlib.contextmanager
    def port_forward(self, resource, remote_port):
        # kubectl writes a line for every connection throughout the suite.
        with tempfile.TemporaryFile() as log:
            process = subprocess.Popen(
                (
                    *self.kube[:-1],
                    "port-forward",
                    "--address=127.0.0.1",
                    resource,
                    f":{remote_port}",
                ),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            output = bytearray()

            def find_port(_deadline):
                # Read without changing the child's write offset.
                output.extend(os.pread(log.fileno(), 4096, len(output)))
                require(
                    process.poll() is None, f"kubectl exited with {process.returncode}"
                )
                match = re.search(rb"Forwarding from 127\.0\.0\.1:(\d+)", output)
                return int(match[1]) if match else None

            try:
                try:
                    port = wait_for(f"{resource} port-forward", find_port, timeout=30)
                except RuntimeError as error:
                    raise RuntimeError(
                        f"{resource} port-forward failed: {output.decode(errors='replace')}"
                    ) from error
                yield port
            finally:
                stop_process(process)

    @contextlib.contextmanager
    def gateway_port(self):
        with self.port_forward("deployment/praxis", 8080) as port:
            yield port

    @contextlib.contextmanager
    def collect_diagnostics_on_failure(self):
        try:
            yield
        except BaseException:
            if not self._diagnostics_attempted and self.kubeconfig.exists():
                # The first failure ends the suite. Nested guards share one dump.
                self._diagnostics_attempted = True
                try:
                    self.diagnostics()
                except Exception as error:
                    print(f"Diagnostics failed: {error}", flush=True)
            raise

    def diagnostics(self):
        # The dedicated cluster contains only synthetic requests.
        def collect(*args):
            try:
                run(*self.kube, *args, timeout=15)
            except (subprocess.SubprocessError, OSError) as error:
                print(f"Could not collect {args}: {error}", flush=True)

        collect("get", "pods", "-o", "wide")
        collect("get", "events")
        for pod in self.get("pods")["items"]:
            name = pod["metadata"]["name"]
            self.report_pod_images(pod)
            collect("logs", f"pod/{name}", "--all-containers", "--tail=40", "--prefix")
            for container in pod["status"].get("containerStatuses", []):
                if container.get("restartCount", 0):
                    collect(
                        "logs",
                        f"pod/{name}",
                        "-c",
                        container["name"],
                        "--previous",
                        "--tail=40",
                        "--prefix",
                    )

    @staticmethod
    def report_pod_images(pod):
        name = pod["metadata"]["name"]
        for container in pod["status"].get("containerStatuses", []):
            print(
                f"{name}/{container['name']}: image={container['image']} "
                f"imageID={container.get('imageID', '')} restarts={container['restartCount']} "
                f"state={container['state']} lastState={container.get('lastState', {})}",
                flush=True,
            )


def worker_counters(cluster, pods, *, ports=None, deadline=None):
    counters = {}
    for pod in pods:
        port = ports[pod] if ports else 8000
        metrics = cluster.metrics(pod, port, deadline=deadline)
        counters[pod] = (
            metric_total(metrics, SUCCESS),
            metric_total(metrics, CACHE_HITS),
        )
    return counters


def checked_pick(cluster, port, case, prompt, *, request=None):
    if request is None:
        request = chat
    pods = cluster.ready_pods("worker")
    require(len(pods) == 2, f"{case}: expected two ready workers, got {pods}")
    before = worker_counters(cluster, pods)
    picks_before = picker_counts(cluster.picker_metrics())
    response = request(port, case, prompt)
    require(response.has_completion, f"{case}: expected HTTP 200 with a completion")
    require(
        response.response_id == response.request_id,
        f"{case}: worker did not echo the request ID",
    )

    def completed(deadline):
        after = worker_counters(cluster, pods, deadline=deadline)
        return after if any(after[pod][0] != before[pod][0] for pod in pods) else None

    after = wait_for(
        f"worker counters for {response.request_id}", completed, timeout=15
    )
    picks_after = picker_counts(cluster.picker_metrics())
    picked = {
        pod: count - picks_before.get(pod, 0)
        for pod, count in picks_after.items()
        if count != picks_before.get(pod, 0)
    }
    served = {
        pod: after[pod][0] - before[pod][0]
        for pod in pods
        if after[pod][0] != before[pod][0]
    }
    hits = {pod: after[pod][1] - before[pod][1] for pod in pods}
    print(
        f"{case} {response.request_id}: picked={picked} served={served} cache_hits={hits}",
        flush=True,
    )
    require(
        picked == served and list(served.values()) == [1],
        f"{case}: expected exactly one completion at the EPP-selected pod",
    )
    worker = next(iter(served))
    require(
        response.request_id in cluster.worker_requests(worker),
        f"{case}: missing ingress record for {response.request_id} on {worker}",
    )
    return worker, hits


def check_affinity(cluster, port):
    prefixes = {}
    # The picker breaks ties on fresh prefixes. Warm distinct prefixes until
    # both workers have a cache entry, with a bound on the number of probes.
    for attempt in range(1, 17):
        prefix = f"Document {uuid.uuid4()}. " + "The notebook sits near the lamp. " * 96
        worker, hits = checked_pick(
            cluster, port, f"fresh prefix {attempt}", prefix + "Say yes."
        )
        require(
            all(count == 0 for count in hits.values()),
            f"fresh prefix {attempt}: unexpectedly reused cache blocks: {hits}",
        )
        prefixes[worker] = prefix
        if len(prefixes) == 2:
            break
    require(
        len(prefixes) == 2,
        f"expected to warm prefixes on both workers, got {list(prefixes)}",
    )

    # Consecutive repeats on each worker also reject a round-robin picker.
    for warmed, prefix in prefixes.items():
        for ending in ("Say no.", "Say maybe."):
            worker, hits = checked_pick(
                cluster, port, f"shared prefix on {warmed}", prefix + ending
            )
            require(
                worker == warmed and hits[worker] > 0,
                f"expected cache reuse on {warmed}, got {worker}, {hits}",
            )


def worker_returned_shutdown_error(logs, request_id):
    error = WORKER_ERROR + json.dumps(request_id)
    shutting_down = False
    for line in logs.splitlines():
        if line == error:
            return shutting_down
        if ENGINE_STOPPING in line:
            shutting_down = True
    return False


def confirm_shutdown_response(cluster, captures, response, *, deadline):
    def terminating_worker(check_deadline):
        for name, log in captures.items():
            output = os.pread(log.fileno(), os.fstat(log.fileno()).st_size, 0)
            if not worker_returned_shutdown_error(
                output.decode(errors="replace"), response.request_id
            ):
                continue
            live_workers = {
                pod["metadata"]["name"]
                for pod in cluster.pods("worker", deadline=check_deadline)
                if not pod["metadata"].get("deletionTimestamp")
            }
            # The follower can retain the evidence even after the pod disappears.
            if name not in live_workers:
                return name
        return None

    description = f"terminating worker evidence for {response}"
    try:
        return wait_for(
            description, terminating_worker, timeout=FAILURE_TIMEOUT, deadline=deadline
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"could not collect {description}: {error}") from error


def check_empty_pool(cluster, port):
    def probe_until_empty(deadline):
        if not cluster.pods("worker", deadline=deadline) and cluster.picker_observes(
            READY, 0, deadline=deadline
        ):
            return True
        # EPP can still advertise a worker while it is shutting down.
        response = chat(
            port,
            "scale down",
            "Say yes.",
            timeout=remaining_time(deadline, FAILURE_TIMEOUT),
        )
        if response.engine_dead and response.response_id == response.request_id:
            pod = confirm_shutdown_response(
                cluster, captures, response, deadline=deadline
            )
            print(
                f"scale down: {pod} returned HTTP 500 during engine shutdown "
                f"for {response.request_id}",
                flush=True,
            )
            return False
        require(
            response.has_completion or response.status in (502, 503),
            "expected a bounded completion, HTTP 502/503, or an HTTP 500 confirmed "
            f"by terminating worker logs during scale-down, got {response}",
        )
        return False

    with (
        restore_after(cluster.scale, "worker", 2),
        cluster.collect_diagnostics_on_failure(),
    ):
        deadline = time.monotonic() + 90
        with cluster.follow_worker_logs(deadline=deadline) as captures:
            cluster.scale("worker", 0, deadline=deadline)
            wait_for(
                "Kubernetes and EPP to report an empty pool",
                probe_until_empty,
                timeout=90,
                deadline=deadline,
            )
            response = chat(port, "empty pool", "Say yes.", timeout=FAILURE_TIMEOUT)
            require(
                response.status == 503
                and response.drop_reason == "rejected-no-endpoints",
                f"expected EPP to reject the empty pool with HTTP 503, got {response}",
            )
    cluster.rollout("worker", timeout=660)
    cluster.wait_for_workers(2)
    checked_pick(cluster, port, "empty pool recovery", "Say yes.")


def check_picker_outage(cluster, port):
    pods = cluster.ready_pods("worker")
    require(len(pods) == 2, "both workers must be ready before the picker outage")
    ingress_before = {pod: cluster.worker_requests(pod) for pod in pods}
    with (
        restore_after(cluster.scale, "picker", 1),
        cluster.collect_diagnostics_on_failure(),
    ):
        cluster.scale("picker", 0)
        wait_for(
            "picker pods to terminate",
            lambda deadline: not cluster.pods("picker", deadline=deadline),
        )
        response = chat(port, "picker outage", "Say yes.", timeout=FAILURE_TIMEOUT)
        require(
            response.status == 503, "expected HTTP 503 while the picker is unavailable"
        )
        require(
            set(cluster.ready_pods("worker")) == set(pods),
            "workers must remain ready during outage",
        )
        require(
            all(cluster.worker_requests(pod) == ingress_before[pod] for pod in pods),
            f"worker received traffic during picker outage, request {response.request_id}",
        )
    cluster.rollout("picker")
    cluster.wait_for_workers(2)
    checked_pick(cluster, port, "picker recovery", "Say yes.")


def configure_picker(cluster, configuration, *, pd_workers=False):
    old_pods = {pod["metadata"]["uid"] for pod in cluster.pods("picker")}
    cluster.config_map("picker-config", "picker.yaml", configuration)
    run(*cluster.kube, "rollout", "restart", "deployment/picker")
    cluster.rollout("picker")
    # Deployment availability can precede termination of the old pod.
    # A pooled gRPC connection can still reach that pod during shutdown.
    wait_for(
        "previous picker pods to terminate",
        lambda deadline: (
            not any(
                pod["metadata"]["uid"] in old_pods
                for pod in cluster.pods("picker", deadline=deadline)
            )
        ),
    )
    if pd_workers:
        cluster.wait_for_pd_workers(2)
    else:
        cluster.wait_for_workers(2)


def queue_configuration(baseline, *, full):
    configuration = baseline.replace(
        "plugins:\n",
        "plugins:\n"
        "  - type: concurrency-detector\n"
        "    parameters:\n"
        "      maxConcurrency: 1\n"
        "      headroom: 0.0\n",
        1,
    )
    configuration += (
        "featureGates: [flowControl]\nflowControl:\n"
        f"  defaultRequestTTL: {'8s' if full else '1s'}\n"
    )
    if full:
        configuration += "  maxRequests: 1\n"
    configuration += "  saturationDetector:\n    pluginRef: concurrency-detector\n"

    return configuration


def check_queue(cluster, port, baseline, *, full):
    case = "queue full" if full else "queue expiry"
    reason = "rejected-saturated" if full else "rejected-ttl-expired"
    with (
        restore_after(configure_picker, cluster, baseline),
        cluster.collect_diagnostics_on_failure(),
    ):
        configure_picker(cluster, queue_configuration(baseline, full=full))
        pods = cluster.ready_pods("worker")
        before = worker_counters(cluster, pods)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as threads:
            holders = []
            for index in range(2):
                holders.append(
                    threads.submit(
                        chat,
                        port,
                        f"{case} holder {index}",
                        f"Run {index}. Count until you run out of tokens.",
                        max_tokens=32,
                        ignore_eos=True,
                    )
                )
                # Allow EPP to account for the first worker's load before
                # submitting the second request. Both workers must stay busy.
                expected = index + 1

                def admitted(deadline):
                    require(
                        not any(holder.done() for holder in holders),
                        f"{case}: a holder finished before saturating both workers",
                    )
                    return cluster.picker_observes(RUNNING, expected, deadline=deadline)

                wait_for(f"{case}: {expected} running requests", admitted, timeout=15)
            queued = None
            if full:
                queued = threads.submit(
                    chat, port, "waiter", "Say queued.", timeout=FAILURE_TIMEOUT
                )
                wait_for(
                    "request to fill the queue",
                    lambda deadline: cluster.picker_observes(
                        QUEUED, 1, deadline=deadline
                    ),
                    timeout=5,
                )
            result = chat(port, case, "Say yes.", timeout=FAILURE_TIMEOUT)
            require(
                result.status == 429 and result.drop_reason == reason,
                f"{case}: expected EPP 429 with {reason}, got {result}",
            )
            require(
                not any(holder.done() for holder in holders),
                f"{case}: a holder finished before the rejection",
            )
            require(
                all(holder.result().has_completion for holder in holders),
                f"{case}: expected both holders to complete",
            )
            completions = 2
            if queued:
                waiter = queued.result()
                require(
                    waiter.has_completion
                    or (
                        waiter.status == 429
                        and waiter.drop_reason == "rejected-ttl-expired"
                    ),
                    f"unexpected waiter result: {waiter}",
                )
                completions += int(waiter.has_completion)

        def completions_observed(deadline):
            after = worker_counters(cluster, pods, deadline=deadline)
            observed = sum(after[pod][0] - before[pod][0] for pod in pods)
            require(
                observed <= completions,
                f"{case}: got {observed} completions, expected {completions} after rejecting {result.request_id}",
            )
            return observed == completions

        wait_for(
            f"{case}: {completions} worker completions after rejecting {result.request_id}",
            completions_observed,
            timeout=15,
        )
        require(
            set(cluster.ready_pods("worker")) == set(pods),
            f"{case}: worker set changed",
        )
        require(
            all(result.request_id not in cluster.worker_requests(pod) for pod in pods),
            f"{case}: worker received rejected request {result.request_id}",
        )
    checked_pick(cluster, port, f"{case} recovery", "Say yes.")


def completion(port, case, prompt, *, headers=()):
    request_id = str(uuid.uuid4())
    body = {
        "model": "test-model",
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0,
    }
    arguments = [
        "curl",
        "--disable",
        "--silent",
        "--show-error",
        "--noproxy",
        "127.0.0.1",
        "--max-time",
        str(FAILURE_TIMEOUT),
        "--header",
        "Content-Type: application/json",
        "--header",
        f"X-Request-ID: {request_id}",
    ]
    for name, value in headers:
        arguments.extend(("--header", f"{name}: {value}"))
    arguments.extend(
        (
            "--data-binary",
            "@-",
            "--write-out",
            "\n%{http_code}",
            f"http://127.0.0.1:{port}/v1/completions",
        )
    )
    output = run(*arguments, capture=True, input_text=json.dumps(body))
    payload, code = output.rsplit("\n", 1)
    status = int(code)
    print(f"{case} {request_id}: HTTP {status}", flush=True)
    return status, payload


def pd_prefiller(case, status, payload):
    require(status == 200, f"{case}: expected HTTP 200, got {status}: {payload}")
    try:
        body = json.loads(payload)
    except ValueError as error:
        raise RuntimeError(f"{case}: expected JSON, got {payload!r}") from error
    require(
        body.get("path") == "prefill-decode",
        f"{case}: expected P/D response, got {body}",
    )
    prefiller = body.get("prefiller")
    require(
        isinstance(prefiller, str) and not prefiller.startswith("192.0.2."),
        f"{case}: EPP did not replace the client Prefill target: {body}",
    )
    return prefiller


def check_pd_contract(cluster):
    # Run after the CPU-vLLM cases: this reuses their Kind cluster, Praxis image,
    # EPP deployment, CRDs, diagnostics, and port-forward machinery. The P/D
    # topology has lightweight workers because CPU Kind cannot prove NIXL.
    cluster.scale("worker", 0)
    wait_for(
        "CPU vLLM workers to terminate",
        lambda deadline: not cluster.pods("worker", deadline=deadline),
        timeout=90,
    )
    # Recreate the identically named pool before restarting the picker, so it
    # discovers the P/D topology through the same InferencePool contract.
    cluster.delete("inferencepool/model")
    cluster.apply_file(FIXTURE / "pd_pool.yaml")
    cluster.apply_file(FIXTURE / "pd_workers.yaml")
    cluster.rollout("pd-prefill")
    cluster.rollout("pd-decode")
    configure_picker(cluster, (FIXTURE / "pd_picker.yaml").read_text(), pd_workers=True)

    with cluster.gateway_port() as port:
        normal = pd_prefiller(
            "P/D route",
            *completion(
                port,
                "P/D route",
                "A prompt with enough tokens to select the prefill worker.",
            ),
        )
        spoofed = pd_prefiller(
            "P/D client spoof",
            *completion(
                port,
                "P/D client spoof",
                "A prompt with enough tokens to select the prefill worker.",
                headers=(("x-llm-d-prefiller-host-port", "192.0.2.1:9999"),),
            ),
        )
    require(
        spoofed == normal,
        f"P/D client spoof: EPP selected a different Prefill target: {normal} != {spoofed}",
    )

    with cluster.port_forward("deployment/pd-decode", 8000) as port:
        status, payload = completion(
            port,
            "P/D direct Decode spoof",
            "This request bypasses EPP and must be rejected.",
            headers=(("x-llm-d-prefiller-host-port", "192.0.2.1:9999"),),
        )
    require(
        status == 403,
        f"P/D direct Decode spoof: expected HTTP 403, got {status}: {payload}",
    )

    prefill_log = run(*cluster.kube, "logs", "deployment/pd-prefill", capture=True)
    decode_log = run(*cluster.kube, "logs", "deployment/pd-decode", capture=True)
    require(
        prefill_log.count("prefill request received") >= 2,
        "P/D: Prefill did not receive both gateway requests",
    )
    require("path=prefill-decode" in decode_log, "P/D: Decode did not call Prefill")
    require(
        "SSRF protection: prefill target not in allowlist" in decode_log,
        "P/D: Decode did not reject the direct spoofed Prefill target",
    )
    print(
        "P/D contract: EPP selected P/D, Praxis preserved EPP Prefill, "
        "Decode called Prefill, and direct spoofing was rejected.",
        flush=True,
    )


def install_picker_certificates(cluster, directory, *, hosts=(PICKER_HOST,)):
    ca_cert, ca_key = directory / "ca.crt", directory / "ca.key"
    run(
        "openssl",
        "req",
        "-x509",
        "-newkey",
        "ec",
        "-pkeyopt",
        "ec_paramgen_curve:P-256",
        "-noenc",
        "-days",
        "1",
        "-subj",
        "/CN=Praxis real EPP test CA",
        "-addext",
        "basicConstraints=critical,CA:TRUE,pathlen:0",
        "-addext",
        "keyUsage=critical,keyCertSign,cRLSign",
        "-keyout",
        str(ca_key),
        "-out",
        str(ca_cert),
    )
    dns_names = ",".join(f"DNS:{host}" for host in hosts)
    for name, subject, usage, san in (
        ("picker", hosts[0], "serverAuth", f"subjectAltName={dns_names}\n"),
        ("praxis", "praxis", "clientAuth", ""),
    ):
        cert, key = directory / f"{name}.crt", directory / f"{name}.key"
        csr, extensions = directory / f"{name}.csr", directory / f"{name}.ext"
        extensions.write_text(
            "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\n"
            f"extendedKeyUsage={usage}\n{san}"
        )
        run(
            "openssl",
            "req",
            "-new",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:P-256",
            "-noenc",
            "-subj",
            f"/CN={subject}",
            "-keyout",
            str(key),
            "-out",
            str(csr),
        )
        run(
            "openssl",
            "x509",
            "-req",
            "-days",
            "1",
            "-in",
            str(csr),
            "-CA",
            str(ca_cert),
            "-CAkey",
            str(ca_key),
            "-CAcreateserial",
            "-extfile",
            str(extensions),
            "-out",
            str(cert),
        )
    for secret, source, target in (
        ("picker-tls", "picker", "tls"),
        ("praxis-picker-tls", "praxis", "client"),
    ):
        run(
            *cluster.kube,
            "create",
            "secret",
            "generic",
            secret,
            f"--from-file=ca.crt={ca_cert}",
            f"--from-file={target}.crt={directory / (source + '.crt')}",
            f"--from-file={target}.key={directory / (source + '.key')}",
        )


def check_missing_picker_client_certificate(cluster):
    pods = cluster.ready_pods("worker")
    require(
        len(pods) == 2,
        "both workers must be ready for the missing client certificate case",
    )
    pickers = cluster.ready_pods("picker")
    require(
        len(pickers) == 1,
        "one picker must be ready for the missing client certificate case",
    )
    (picker,) = pickers

    def rejected_handshakes(deadline=None):
        logs = run(
            *cluster.kube,
            "logs",
            f"pod/{picker}",
            "-c",
            "picker",
            capture=True,
            deadline=deadline,
        )
        return logs.count(PICKER_MISSING_CERTIFICATE)

    ingress_before = {pod: cluster.worker_requests(pod) for pod in pods}
    picks_before = picker_counts(cluster.picker_metrics())
    rejections_before = rejected_handshakes()
    with cluster.gateway_port() as port:
        response = chat(
            port, "missing EPP client certificate", "Say yes.", timeout=FAILURE_TIMEOUT
        )
    require(
        response.status == 503,
        f"expected EPP client authentication to fail, got {response}",
    )
    wait_for(
        f"EPP to log a new missing client certificate rejection for {response.request_id}",
        lambda deadline: rejected_handshakes(deadline) > rejections_before,
        timeout=FAILURE_TIMEOUT,
    )
    require(
        picker_counts(cluster.picker_metrics()) == picks_before,
        "EPP picked a worker without a client certificate",
    )
    require(
        all(cluster.worker_requests(pod) == ingress_before[pod] for pod in pods),
        f"worker received traffic without an EPP client certificate, request {response.request_id}",
    )


def install_crds(cluster, directory):
    # Retry transient download failures before passing local manifests to kubectl.
    manifests = []
    for crd, url in CRDS.items():
        manifest = directory / f"{crd}.yaml"
        run(
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--proto-redir",
            "=https",
            "--retry",
            "3",
            "--retry-max-time",
            "45",
            "--connect-timeout",
            "10",
            "--max-time",
            "15",
            "--output",
            str(manifest),
            url,
            timeout=65,
        )
        manifests.extend(("-f", str(manifest)))
    run(
        *cluster.kube,
        "apply",
        *manifests,
        timeout=90,
    )
    for crd in CRDS:
        run(
            *cluster.kube,
            "wait",
            "--for=condition=Established",
            f"crd/{crd}",
            "--timeout=60s",
            timeout=75,
        )


def deploy(cluster, image, directory):
    install_crds(cluster, directory)
    install_picker_certificates(cluster, directory)
    picker = (FIXTURE / "picker.yaml").read_text()
    cluster.config_map("picker-config", "picker.yaml", picker)

    example = (REPO / "examples/configs/llmd-ext-proc-routing.yaml").read_text()
    for src, dst in [
        ("127.0.0.1:8080", "0.0.0.0:8080"),
        (
            'endpoints: ["127.0.0.1:3001"]',
            f'endpoints: ["{PICKER_HOST}:9002"]\n'
            f'    trusted_private_endpoints: ["{PICKER_HOST}"]',
        ),
        ("insecure_options:\n  allow_private_endpoints: true\n\n", ""),
        (
            "    http: {version: h2}",
            "    http: {version: h2}\n"
            f"    tls:\n      sni: {PICKER_HOST}\n"
            f"      ca: {{ca_path: {PRAXIS_TLS_DIR}/ca.crt}}",
        ),
    ]:
        require(
            example.count(src) == 1, f"could not adapt {src} from the llm-d example"
        )
        example = example.replace(src, dst)
    cluster.config_map("praxis-config", "praxis.yaml", example)
    cluster.config_map(
        "worker-ingress", "request_log.py", (FIXTURE / "request_log.py").read_text()
    )
    workloads = (FIXTURE / "workloads.yaml").read_text()
    run(
        *cluster.kube,
        "apply",
        "-f",
        "-",
        input_text=workloads.replace("localhost/praxis-ai:real-epp", image),
    )
    cluster.rollout("praxis")
    cluster.rollout("worker", timeout=660)
    cluster.rollout("picker")
    cluster.wait_for_workers(2)
    check_missing_picker_client_certificate(cluster)

    sni_line = f"      sni: {PICKER_HOST}\n"
    authenticated_config = "praxis-config-mtls"
    cluster.config_map(
        authenticated_config,
        "praxis.yaml",
        example.replace(sni_line, sni_line + PICKER_CLIENT_IDENTITY),
    )
    config_volume = {"name": "config", "configMap": {"name": authenticated_config}}
    patch = {"spec": {"template": {"spec": {"volumes": [config_volume]}}}}
    run(
        *cluster.kube,
        "patch",
        "deployment/praxis",
        "--type=strategic",
        "--patch",
        json.dumps(patch),
    )
    cluster.rollout("praxis")
    for app in ("praxis", "picker", "worker"):
        for pod in cluster.pods(app):
            cluster.report_pod_images(pod)
    return picker


def build_gateway(*, features="full,llmd-ext-proc", tag="real-epp"):
    revision = run("git", "rev-parse", "HEAD", capture=True).strip()
    image = f"localhost/praxis-ai:{tag}-{revision[:8]}"
    print(f"Praxis source revision {revision}", flush=True)
    run(
        "podman",
        "build",
        "--build-arg",
        f"PRAXIS_AI_FEATURES={features}",
        "-t",
        image,
        "-f",
        "Containerfile",
        ".",
        timeout=5400,
    )

    return image


@contextlib.contextmanager
def kind_cluster(image):
    os.environ["KIND_EXPERIMENTAL_PROVIDER"] = "podman"
    cluster_name = f"praxis-real-epp-{uuid.uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory(prefix="praxis-real-epp-") as directory:
        kubeconfig = Path(directory) / "kubeconfig"
        cluster = Cluster(kubeconfig)
        # Delete even a partially created cluster. The name and kubeconfig
        # belong to this invocation.
        with (
            restore_after(delete_cluster, cluster_name, kubeconfig),
            cluster.collect_diagnostics_on_failure(),
        ):
            run(
                "kind",
                "create",
                "cluster",
                "--name",
                cluster_name,
                "--kubeconfig",
                str(kubeconfig),
                "--image",
                KIND_NODE_IMAGE,
                "--wait",
                "120s",
                timeout=420,
            )
            load_podman_image(cluster_name, image, Path(directory))
            yield cluster, Path(directory)


def main():
    started = time.monotonic()
    image = build_gateway()
    with kind_cluster(image) as (cluster, directory):
        picker = deploy(cluster, image, Path(directory))
        with cluster.gateway_port() as port:
            checked_pick(cluster, port, "authenticated EPP pick", "Say yes.")
            check_affinity(cluster, port)
            checked_pick(
                cluster,
                port,
                "streaming pick",
                "Count from one to ten.",
                request=stream_chat,
            )
            check_empty_pool(cluster, port)
            check_picker_outage(cluster, port)
            check_queue(cluster, port, picker, full=True)
            check_queue(cluster, port, picker, full=False)
        check_pd_contract(cluster)
    print(
        f"PASS: all nine real-EPP cases in {time.monotonic() - started:.1f}s",
        flush=True,
    )


def load_podman_image(cluster_name, image, directory):
    # kind's docker-image command inspects the Docker store even with
    # KIND_EXPERIMENTAL_PROVIDER=podman.
    archive = directory / "praxis-ai.tar"
    run(
        "podman",
        "save",
        "--format",
        "docker-archive",
        "-o",
        str(archive),
        image,
        timeout=120,
    )
    run(
        "kind",
        "load",
        "image-archive",
        str(archive),
        "--name",
        cluster_name,
        timeout=120,
    )
    archive.unlink()


def delete_cluster(name, kubeconfig):
    run(
        "kind",
        "delete",
        "cluster",
        "--name",
        name,
        "--kubeconfig",
        str(kubeconfig),
        timeout=180,
    )


def interrupted(signum, _frame):
    raise KeyboardInterrupt(f"received signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    main()
