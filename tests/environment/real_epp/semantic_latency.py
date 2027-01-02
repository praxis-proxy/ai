# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

"""Measure paired streaming latency and check both cache cohorts."""

from collections import Counter
import csv
import math
import random
import subprocess
import uuid

from run import CACHE_HITS, SUCCESS, metric_total, require, wait_for
from semantic_fixture import CLASSIFIER
from semantic_rollout import Blocked, gateway_receipt


VLLM_COUNTERS = {
    "completed": SUCCESS,
    "queried_tokens": "vllm:prefix_cache_queries_total",
    "cached_tokens": CACHE_HITS,
}


def percentile(samples, quantile):
    require(
        samples and all(math.isfinite(value) and value > 0 for value in samples),
        "missing or invalid timing samples",
    )
    return sorted(samples)[math.ceil(quantile * len(samples)) - 1]


def cache_counter(record, name):
    field = CLASSIFIER + name
    value = record.get(field)
    if value in (None, "-"):
        raise Blocked(f"include {field} in the auto listener access log")
    return int(value)


def worker_cache_counters(cluster, workers, *, deadline=None):
    counters = {}
    for pod, worker in workers.items():
        port = int(worker["endpoint"].rsplit(":", 1)[-1])
        try:
            metrics = cluster.metrics(pod, port, deadline=deadline)
        except (OSError, subprocess.SubprocessError) as error:
            raise Blocked(
                f"{pod}:{port}: vLLM cache metrics unavailable: {error}"
            ) from error
        counters[pod] = {}
        for key, metric in VLLM_COUNTERS.items():
            try:
                value = metric_total(metrics, metric)
            except (RuntimeError, ValueError) as error:
                raise Blocked(
                    f"{pod}: vLLM cache metrics unavailable: {error}"
                ) from error
            require(
                math.isfinite(value) and value >= 0 and value == int(value),
                f"{pod}: invalid value for {metric}",
            )
            counters[pod][key] = int(value)
    return counters


def completed_cache_window(env, inventory, workers, before, results):
    served = Counter(events["worker"][0]["pod"] for _, _, events in results)
    require(served.keys() <= workers.keys(), "worker outside the latency inventory")

    def settled(deadline):
        after = worker_cache_counters(env.cluster, workers, deadline=deadline)
        deltas = {
            pod: {key: value - before[pod][key] for key, value in counts.items()}
            for pod, counts in after.items()
        }
        for pod, counts in deltas.items():
            require(
                all(value >= 0 for value in counts.values()),
                f"{pod}: vLLM counters reset",
            )
            if counts["completed"] > served[pod]:
                raise Blocked(f"{pod}: unattributed requests during the latency run")
        if all(counts["completed"] == served[pod] for pod, counts in deltas.items()):
            return after, deltas
        return None

    after, deltas = wait_for(
        "vLLM completion metrics for the latency window", settled, timeout=15
    )
    require(
        env.snapshot() == inventory,
        "worker or picker inventory changed during the latency run",
    )
    for pod, counts in deltas.items():
        queried, cached = counts["queried_tokens"], counts["cached_tokens"]
        if (served[pod] and not queried) or (not served[pod] and queried):
            raise Blocked(
                f"{pod}: vLLM prefix cache queries are missing or unattributed"
            )
        require(cached <= queried, f"{pod}: more cached tokens than queried tokens")
    return after, deltas


def measure_latency(env, prompts, labels):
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
    fraction = settings.get("classifier_cache_hit_fraction", 0)
    require(
        type(fraction) in (int, float) and 0 <= fraction <= 1,
        "classifier_cache_hit_fraction must be between 0 and 1",
    )
    inventory = env.snapshot()
    workers = {pod: item for pod, item in inventory.items() if item["kind"] == "worker"}
    counters = worker_cache_counters(env.cluster, workers)
    samples = []
    classifier_trials = []
    worker_trials = []
    mismatches = []
    run_id = uuid.uuid4().hex[:12]
    for trial in range(repeats):
        corpus = [
            (pool, f"{prompt} Reference {run_id}-{trial}-{i}.", labels[pool], "ok")
            for i in range(count)
            for pool, prompt in prompts.items()
        ]
        random.Random(trial).shuffle(corpus)
        modes = ("auto", "respect") if trial % 2 == 0 else ("respect", "auto")
        bypass = [(p, q, None, None) for p, q, _, _ in corpus]
        options = dict(
            streaming=True, rate=rate, concurrency=concurrency, max_tokens=max_tokens
        )
        expected_hits = round(len(corpus) * fraction)
        require(
            math.isclose(expected_hits, len(corpus) * fraction),
            "requests_per_pool must represent the selected classifier cache hit fraction",
        )
        # Seed only the chosen native hit cohort. Prime vLLM equally for both arms
        # through the bypass listener, which leaves the classifier cache untouched.
        warmup = (
            env.batch("auto", corpus[:expected_hits], **options)
            if expected_hits
            else []
        )
        control = [
            (
                "small",
                f"{prompts['small']} Reference {run_id}-{trial}-control.",
                labels["small"],
                "ok",
            )
        ]
        identity = gateway_receipt(*env.gateway("auto"))
        control_results = env.batch("auto", control)
        ((_, classifier_before, _),) = control_results
        warmup.extend(control_results)
        arms = {}
        for mode in modes:
            requests = corpus if mode == "auto" else bypass
            warmup.extend(env.batch("respect", bypass, **options))
            counters, _ = completed_cache_window(
                env, inventory, workers, counters, warmup
            )
            warmup.clear()
            results = env.batch(mode, requests, **options)
            counters, per_worker = completed_cache_window(
                env, inventory, workers, counters, results
            )
            per_pool = {
                pool: {
                    key: sum(
                        per_worker[pod][key]
                        for pod, worker in workers.items()
                        if worker["pool"] == pool
                    )
                    for key in VLLM_COUNTERS
                }
                for pool in prompts
            }
            arms[mode] = {"pools": per_pool, "workers": per_worker}
            if mode == "auto":
                require(
                    gateway_receipt(*env.gateway("auto")) == identity,
                    "classifier pod changed during measurement",
                )
                deltas = {}
                for counter in ("cache_hits", "cache_misses"):
                    # Concurrent completions need not arrive in submission order.
                    deltas[counter] = max(
                        cache_counter(record, counter) for _, record, _ in results
                    ) - cache_counter(classifier_before, counter)
                classifier_trials.append(
                    {"trial": trial, "expected_hits": expected_hits, **deltas}
                )
            for (pool, _, _, _), (response, record, _) in zip(
                requests, results, strict=True
            ):
                require(
                    response.first_text is not None, "missing first-text timing sample"
                )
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
        worker_trials.append({"trial": trial, **arms})
        for pool in prompts:
            if arms["auto"]["pools"][pool] != arms["respect"]["pools"][pool]:
                mismatches.append(f"trial {trial}/{pool}")
    with (env.output / "samples.csv").open("w", newline="") as artifact:
        writer = csv.DictWriter(artifact, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    p95 = percentile(
        [row["classifier_ms"] for row in samples if row["mode"] == "auto"], 0.95
    )
    slo = settings.get("classifier_p95_ms")
    report = {
        "classifier_p95_ms": p95,
        "slo_ms": slo,
        "slo_source": settings.get("slo_source"),
        "samples": len(samples),
        "classifier_cache_hit_fraction": fraction,
        "classifier_cache_trials": classifier_trials,
        "vllm_prefix_cache_trials": worker_trials,
        "vllm_prefix_cache_matched": not mismatches,
        "vllm_prefix_cache_mismatches": mismatches,
        "requests_per_pool": count,
        "paired_runs": repeats,
        "requests_per_second": rate,
        "concurrency": concurrency,
        "max_tokens": max_tokens,
        "ttft": None,
    }
    if mismatches:
        env.save("latency.json", report)
        raise Blocked(
            f"vLLM prefix cache differs between measurement arms: {', '.join(mismatches)}"
        )
    if slo is not None:
        require(
            type(slo) in (int, float) and math.isfinite(slo) and slo > 0,
            "invalid documented classifier p95 SLO",
        )
    report["ttft"] = {}
    for pool in prompts:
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
    env.save("latency.json", report)
    for trial in classifier_trials:
        require(
            trial["cache_hits"] == trial["expected_hits"]
            and trial["cache_misses"] == len(prompts) * count - trial["expected_hits"],
            f"classifier cache cohort differs from the load profile: {trial}",
        )
    return report
