# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = (ROOT / ".github/workflows/vllm-integration.yaml").read_text()
CODEX_JOB = "vllm-gpu-codex-acceptance"
CODEX_PIN = tomllib.loads((ROOT / "tests/integration/fixtures/codex-cli/pin.toml").read_text())["vllm"]
CANDIDATE_CRON = "42 7 * * 1"
CANDIDATE_WORKFLOW = ROOT / ".github/workflows/codex-candidate-qualification.yaml"


def job_body(job):
    return re.split(r"\n  [a-z][a-z0-9-]*:\n", WORKFLOW.split(f"\n  {job}:\n", 1)[1], maxsplit=1)[0]


def step_script(job, step):
    job_body_text = job_body(job)
    body = job_body_text.split(f"      - name: {step}\n", 1)[1].split("\n      - ", 1)[0]
    return "\n".join(line.removeprefix("          ") for line in body.split("        run: |\n", 1)[1].splitlines())


def step_block(job, step):
    body = job_body(job)
    return body.split(f"      - name: {step}\n", 1)[1].split("\n      - ", 1)[0]


class CodexGpuScheduleTest(unittest.TestCase):
    def test_opt_in_schedule_only_runs_candidate_lane(self):
        self.assertNotIn(f'- cron: "{CANDIDATE_CRON}"', WORKFLOW)
        self.assertIn('- cron: "17 4 * * *"', WORKFLOW)
        candidate = " ".join(CANDIDATE_WORKFLOW.read_text().split())
        self.assertIn(f'- cron: "{CANDIDATE_CRON}"', candidate)
        self.assertIn(
            "github.repository == 'praxis-proxy/ai' && "
            "github.ref == 'refs/heads/main' && "
            "vars.CODEX_GPT_OSS_120B_SCHEDULE == 'true'",
            candidate,
        )
        self.assertIn("uses: ./.github/workflows/vllm-integration.yaml", candidate)
        self.assertIn("scheduled_codex_candidate: true", candidate)
        start = " ".join(job_body("gpu-start-runner").split())
        self.assertIn("github.event_name == 'schedule' ||", start)
        self.assertIn(
            "github.event_name == 'schedule' && !inputs.scheduled_codex_candidate",
            " ".join(job_body("gpu-start-suite-runner").split()),
        )
        self.assertIn("inputs.scheduled_codex_candidate && 'g6e.12xlarge'", start)
        for job in ("vllm-responses", "vllm-live-cpu", "vllm-responses-postgres"):
            with self.subTest(job=job):
                self.assertIn("github.event_name != 'schedule'", job_body(job).split("    steps:", 1)[0])
        # The pins job MUST still run on scheduled candidate runs because
        # vllm-gpu-codex-acceptance requires its exported base image and flags.
        pins_condition = " ".join(job_body("pins").split("    steps:", 1)[0].split())
        self.assertIn("github.event_name == 'schedule'", pins_condition)
        self.assertNotIn("!inputs.scheduled_codex_candidate", pins_condition)
        for job in ("vllm-gpu-claude-acceptance", "vllm-gpu-opencode-acceptance",
                    "vllm-gpu-pi-acceptance"):
            with self.subTest(job=job):
                condition = " ".join(job_body(job).split("    steps:", 1)[0].split())
                self.assertIn("github.event_name == 'schedule' && !inputs.scheduled_codex_candidate", condition)
        codex = " ".join(job_body(CODEX_JOB).split())
        self.assertIn("needs.gpu-start-runner.result == 'success'", codex)
        self.assertIn("timeout-minutes: 90", codex)
        for value in ("openai/gpt-oss-120b", "gpt-oss-120b", "openai", "openai_gptoss", "4"):
            self.assertIn(f"inputs.scheduled_codex_candidate && '{value}'", codex)
        self.assertIn("CODEX_CANDIDATE: >- ${{ inputs.scheduled_codex_candidate ||", codex)
        self.assertIn("inputs.scheduled_codex_candidate || inputs.codex_skip_translated", codex)
        self.assertIn("env.CODEX_SKIP_TRANSLATED != 'true'", codex)
        for search_case in ("codex_native_search", "codex_translated_search"):
            with self.subTest(case=search_case):
                step = job_body(CODEX_JOB).split(f"        id: {search_case}\n", 1)[1].split("\n      - ", 1)[0]
                self.assertIn("(env.CODEX_CANDIDATE != 'true' || inputs.codex_search_only)", step)
        for case in ("codex_native", "codex_compaction"):
            with self.subTest(case=case):
                step = job_body(CODEX_JOB).split(f"        id: {case}\n", 1)[1].split("\n      - ", 1)[0]
                self.assertIn("PRAXIS_TEST_CODEX_CANDIDATE: ${{ env.CODEX_CANDIDATE }}", step)
                self.assertNotIn("CODEX_SKIP_TRANSLATED", step)
        stop = job_body("gpu-stop-runner")
        self.assertIn(CODEX_JOB, stop)
        self.assertIn("always() &&", stop)
        self.assertIn("needs.gpu-start-runner.result != 'skipped'", stop)
        self.assertNotIn(
            "needs.gpu-start-runner.outputs.ec2-instance-id != ''",
            stop,
        )
        summary = " ".join(job_body("gpu-qualification-summary").split())
        self.assertIn(CODEX_JOB, summary)
        self.assertIn("if: always()", summary)
        self.assertIn(
            "GPU_REQUESTED: >- ${{ github.repository_owner == 'praxis-proxy' && "
            "((github.event_name == 'schedule' && !inputs.scheduled_codex_candidate)",
            summary,
        )


class GpuRunnerSplitTest(unittest.TestCase):
    def test_full_suite_and_acceptance_run_independently(self):
        suite = "vllm-gpu-full-suite"
        self.assertIn("!cancelled() && needs.gpu-start-suite-runner.result == 'success'",
                      job_body(suite).split("    steps:", 1)[0])
        clients = ("vllm-gpu-claude-acceptance", CODEX_JOB,
                   "vllm-gpu-opencode-acceptance", "vllm-gpu-pi-acceptance")
        for launch, stop, jobs in (
            ("gpu-start-suite-runner", "gpu-stop-suite-runner", (suite,)),
            ("gpu-start-runner", "gpu-stop-runner", clients),
        ):
            with self.subTest(launch=launch):
                start_header = job_body(launch).split("    steps:", 1)[0]
                self.assertIn("needs: [gpu-validate-dispatch]", start_header)
                self.assertIn("needs.gpu-validate-dispatch.result == 'success'", start_header)
                teardown = job_body(stop)
                self.assertIn("always() &&", teardown)
                for output in ("label", "ec2-instance-id", "ec2-instance-region"):
                    self.assertIn(f"needs.{launch}.outputs.{output}", teardown)
                for name in (suite, *clients):
                    if name in jobs:
                        header = job_body(name).split("    steps:", 1)[0]
                        self.assertIn(f"runs-on: ${{{{ needs.{launch}.outputs.label }}}}", header)
                        self.assertIn(name, teardown)
                        if name != suite:
                            self.assertNotIn(suite, header)
                    else:
                        self.assertNotIn(name, teardown)

    def test_client_builds_survive_checkout_between_full_suite_jobs(self):
        for client in ("claude", "codex", "opencode", "pi"):
            with self.subTest(client=client):
                job = job_body(f"vllm-gpu-{client}-acceptance")
                self.assertIn("needs.gpu-start-runner.outputs.shared-builds == 'true'", job)
                self.assertIn("format('{0}/../gpu-acceptance-target', github.workspace)", job)
                self.assertIn("cache-target: ${{ needs.gpu-start-runner.outputs.shared-builds != 'true' }}", job)
        claude_build = step_script("vllm-gpu-claude-acceptance", "Build Praxis and acceptance test")
        self.assertIn('praxis_binary="$CARGO_TARGET_DIR/debug/praxis-ai"', claude_build)
        self.assertIn('test -x "$praxis_binary"', claude_build)
        self.assertIn('echo "PRAXIS_AI_BIN=$praxis_binary" >> "$GITHUB_ENV"', claude_build)

    def test_responses_runner_only_launches_for_full_qualification(self):
        header = " ".join(job_body("gpu-start-suite-runner").split("    steps:", 1)[0].split())
        self.assertIn("github.event_name == 'workflow_dispatch' && inputs.run_live_vllm", header)
        self.assertIn("github.event.pull_request.head.repo.full_name == github.repository", header)
        self.assertIn("github.event.pull_request.user.login != 'dependabot[bot]'", header)
        self.assertNotIn("inputs.run_compaction_only", header)
        self.assertNotIn("inputs.run_codex_acceptance", header)


class CodexGpuDispatchTest(unittest.TestCase):
    def validate(self, **overrides):
        env = {
            **os.environ,
            "CODEX_MODEL": "openai/gpt-oss-120b",
            "CODEX_VLLM_MODEL": "gpt-oss-120b",
            "CODEX_TENSOR_PARALLEL_SIZE": "1",
            "CODEX_MAX_MODEL_LEN": "16384",
            "RUN_CODEX": "true",
            "RUN_LIVE": "false",
            "RUN_CLAUDE": "false",
            "RUN_OPENCODE": "false",
            "RUN_PI": "false",
            "RUN_DEGRADATION": "false",
            "RUN_COMPACTION_ONLY": "false",
            "GPU_PRIMARY_INSTANCE_TYPE": "g5.xlarge",
            "GPU_FALLBACK_INSTANCE_TYPE": "",
            "CODEX_FALLBACK_TENSOR_PARALLEL_SIZE": "",
            **overrides,
        }
        return subprocess.run(
            ["bash", "-c", step_script("gpu-validate-dispatch", "Validate Codex dispatch")],
            env=env, capture_output=True, text=True, check=False,
        )

    def test_candidate_checkpoints_can_dispatch_without_other_gpu_suites(self):
        for model, alias, tp in (("openai/gpt-oss-120b", "gpt-oss-120b", "1"),
                                 ("google/gemma-4-31B-it", "gemma-4", "4"),
                                 ("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", "nemotron-3", "4")):
            with self.subTest(model=model):
                result = self.validate(CODEX_MODEL=model, CODEX_VLLM_MODEL=alias, CODEX_TENSOR_PARALLEL_SIZE=tp)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_legacy_qwen_dispatch_still_accepts_full_suite(self):
        result = self.validate(CODEX_MODEL="", CODEX_VLLM_MODEL="", RUN_LIVE="true")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_candidate_rejects_other_gpu_suites_and_missing_codex_flag(self):
        for flag in ("RUN_LIVE", "RUN_CLAUDE", "RUN_OPENCODE", "RUN_PI", "RUN_DEGRADATION", "RUN_COMPACTION_ONLY"):
            with self.subTest(flag=flag):
                self.assertNotEqual(self.validate(**{flag: "true"}).returncode, 0)
        self.assertNotEqual(self.validate(RUN_CODEX="false").returncode, 0)

    def test_candidate_rejects_invalid_alias_and_context_length(self):
        for overrides in ({"CODEX_VLLM_MODEL": ""}, {"CODEX_VLLM_MODEL": "org/checkpoint"},
                          {"CODEX_MAX_MODEL_LEN": "16000"}, {"CODEX_TENSOR_PARALLEL_SIZE": "0"}):
            with self.subTest(overrides=overrides):
                self.assertNotEqual(self.validate(**overrides).returncode, 0)

    def test_dispatch_rejects_bad_fallback_pairs_before_any_launch(self):
        for fallback, tp, expected in (
            ("", "", 0),
            ("g6e.12xlarge", "4", 0),
            ("g6e.12xlarge", "", 1),
            ("g5.xlarge", "4", 1),
            ("not-a-type", "4", 1),
            ("", "4", 1),
        ):
            with self.subTest(fallback=fallback, tp=tp):
                result = self.validate(
                    GPU_FALLBACK_INSTANCE_TYPE=fallback,
                    CODEX_FALLBACK_TENSOR_PARALLEL_SIZE=tp,
                )
                self.assertEqual(result.returncode, expected, result.stderr)
        # A Claude-only dispatch never reads the fallback tensor-parallel
        # size, so it may omit it.
        result = self.validate(
            RUN_CODEX="false", CODEX_MODEL="", CODEX_VLLM_MODEL="",
            RUN_CLAUDE="true", GPU_FALLBACK_INSTANCE_TYPE="g6e.12xlarge",
            CODEX_FALLBACK_TENSOR_PARALLEL_SIZE="")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_fallback_validation_precedes_launch_for_all_callers(self):
        job = job_body("gpu-start-runner")
        step = "Validate GPU fallback profile"
        self.assertIn(f"- name: {step}", job)
        self.assertLess(job.index("id: runner-config"), job.index(step))
        self.assertLess(job.index(step), job.index("uses: ./.github/actions/start-ec2-runner"))
        block = step_block("gpu-start-runner", step)
        self.assertNotIn("if:", block)
        self.assertIn("GPU_PRIMARY_INSTANCE_TYPE: ${{ steps.runner-config.outputs.instance-type }}", block)
        self.assertIn("GPU_FALLBACK_INSTANCE_TYPE: ${{ inputs.gpu_fallback_instance_type }}", block)
        self.assertIn("CODEX_FALLBACK_TENSOR_PARALLEL_SIZE: ${{ inputs.codex_fallback_tensor_parallel_size }}", block)
        self.assertIn("GITHUB_EVENT_NAME: ${{ github.event_name }}", block)
        self.assertIn("RUN_LIVE: ${{ inputs.run_live_vllm }}", block)
        self.assertIn("RUN_CODEX: ${{ inputs.run_codex_acceptance }}", block)
        self.assertIn("RUN_COMPACTION_ONLY: ${{ inputs.run_compaction_only }}", block)

    def test_instance_profile_fallback_inputs_are_validated(self):
        script = step_script("gpu-start-runner", "Validate GPU fallback profile")
        base_env = {
            **os.environ,
            "GITHUB_EVENT_NAME": "workflow_dispatch",
            "RUN_LIVE": "false",
            "RUN_CODEX": "true",
            "RUN_COMPACTION_ONLY": "false",
        }
        for primary, fallback, tp, expected in (
            ("g5.xlarge", "", "", 0),
            ("p5.4xlarge", "g6e.12xlarge", "4", 0),
            ("g6e.12xlarge", "p5.4xlarge", "1", 0),
            ("g6e.12xlarge", "g6e.12xlarge", "4", 1),
            ("p5.4xlarge", "p5.4xlarge", "1", 1),
            ("p5.4xlarge", "not-a-type", "4", 1),
            ("p5.4xlarge", "g6e.12xlarge", "", 1),
            ("p5.4xlarge", "g6e.12xlarge", "0", 1),
            ("p5.4xlarge", "g6e.12xlarge", "abc", 1),
            ("p5.4xlarge", "", "4", 1),
        ):
            with self.subTest(primary=primary, fallback=fallback, tp=tp):
                result = subprocess.run(
                    ["bash", "-c", script],
                    env={**base_env, "GPU_PRIMARY_INSTANCE_TYPE": primary,
                         "GPU_FALLBACK_INSTANCE_TYPE": fallback,
                         "CODEX_FALLBACK_TENSOR_PARALLEL_SIZE": tp},
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, expected, result.stderr)
        # The tensor-parallel size is only required when a Codex acceptance
        # run is selected; schedule, workflow_call, and pull_request events
        # always select Codex, a dispatch must pick a Codex lane.
        for event, live, codex, compaction, expected in (
            ("workflow_dispatch", "false", "false", "false", 0),
            ("workflow_dispatch", "false", "true", "false", 1),
            ("workflow_dispatch", "true", "false", "false", 1),
            ("workflow_dispatch", "false", "false", "true", 1),
            ("schedule", "false", "false", "false", 1),
        ):
            with self.subTest(event=event, live=live, codex=codex,
                              compaction=compaction):
                result = subprocess.run(
                    ["bash", "-c", script],
                    env={**base_env, "GPU_PRIMARY_INSTANCE_TYPE": "g5.xlarge",
                         "GPU_FALLBACK_INSTANCE_TYPE": "g6e.12xlarge",
                         "CODEX_FALLBACK_TENSOR_PARALLEL_SIZE": "",
                         "GITHUB_EVENT_NAME": event, "RUN_LIVE": live,
                         "RUN_CODEX": codex,
                         "RUN_COMPACTION_ONLY": compaction},
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_gpu_runner_cleans_orphans_before_fallback_and_on_failure(self):
        start = job_body("gpu-start-runner")
        primary_cleanup = step_block(
            "gpu-start-runner", "Clean up failed primary GPU runner"
        )
        fallback = step_block(
            "gpu-start-runner", "Start EC2 GPU runner (fallback)"
        )
        self.assertLess(start.index(primary_cleanup), start.index(fallback))
        self.assertIn("steps.start.outcome == 'failure'", primary_cleanup)
        self.assertIn(
            "steps.start.outputs.ec2-instance-id == ''",
            primary_cleanup,
        )
        self.assertNotIn("continue-on-error:", primary_cleanup)
        acceptance_tag = (
            "run-tag: >- ${{ format( '{0}-{1}-{2}-acceptance', "
            "github.repository_id, github.run_id, github.run_attempt ) }}"
        )
        suite_tag = (
            "run-tag: >- ${{ format( '{0}-{1}-{2}-suite', "
            "github.repository_id, github.run_id, github.run_attempt ) }}"
        )
        self.assertIn(acceptance_tag, " ".join(primary_cleanup.split()))
        self.assertIn(acceptance_tag, " ".join(fallback.split()))
        self.assertNotIn(suite_tag, " ".join(primary_cleanup.split()))

        for stop_job, start_job, expected_tag in (
            ("gpu-stop-runner", "gpu-start-runner", acceptance_tag),
            ("gpu-stop-suite-runner", "gpu-start-suite-runner", suite_tag),
        ):
            stop = job_body(stop_job)
            normalized_stop = " ".join(stop.split())
            condition = normalized_stop.split("runs-on:", 1)[0]
            self.assertIn("always()", condition)
            self.assertIn(f"needs.{start_job}.result != 'skipped'", condition)
            self.assertIn("uses: ./.github/actions/stop-ec2-runner", stop)
            # Stop reuses the exact start tag so rerunning only the stop job keeps the original attempt.
            self.assertIn(f"run-tag: ${{{{ needs.{start_job}.outputs.run-tag }}}}", normalized_stop)

    def test_gpu_runner_falls_back_across_instance_profiles(self):
        start = " ".join(job_body("gpu-start-runner").split())
        self.assertIn(
            "continue-on-error: ${{ inputs.gpu_fallback_instance_type != '' }}", start)
        self.assertIn(
            "steps.start.outcome == 'failure'"
            " && steps.start.outputs.ec2-instance-id == ''"
            " && inputs.gpu_fallback_instance_type != ''",
            start)
        self.assertIn("instance-type: ${{ inputs.gpu_fallback_instance_type }}", start)
        self.assertIn(
            "label: ${{ steps.start.outputs.label || steps.start-fallback.outputs.label }}",
            start)
        self.assertIn(
            "instance-type: ${{ steps.start-fallback.outcome == 'success'"
            " && inputs.gpu_fallback_instance_type"
            " || steps.runner-config.outputs.instance-type }}", start)
        self.assertIn(
            "tensor-parallel-size: ${{ steps.start-fallback.outcome == 'success'"
            " && inputs.codex_fallback_tensor_parallel_size"
            " || steps.runner-config.outputs.tensor-parallel-size }}", start)
        self.assertIn(
            "ec2-instance-id: ${{ steps.start.outputs.ec2-instance-id"
            " || steps.start-fallback.outputs.ec2-instance-id }}", start)
        # A primary failure that kept its instance id skips the retry; the
        # guard step must still fail the job so the stop job can terminate
        # that instance, and a failed fallback must fail the job too.
        self.assertIn(
            "steps.start.outcome == 'failure'"
            " && steps.start-fallback.outcome != 'success'",
            start)
        self.assertIn("Fail the job unless a runner started", start)
        # Bind each orchestration property to the step that must own it;
        # whole-job substring checks cannot detect a mis-bound condition
        # or a neutered guard.
        primary = step_block("gpu-start-runner", "Start EC2 GPU runner")
        self.assertIn(
            "continue-on-error: ${{ inputs.gpu_fallback_instance_type != '' }}",
            primary)
        fallback = step_block("gpu-start-runner", "Start EC2 GPU runner (fallback)")
        self.assertNotIn("continue-on-error:", fallback)
        self.assertIn("steps.start.outputs.ec2-instance-id == ''", fallback)
        self.assertIn("inputs.gpu_fallback_instance_type != ''", fallback)
        self.assertIn("inputs.codex_fallback_tensor_parallel_size != ''", fallback)
        self.assertIn("(inputs.codex_fallback_tensor_parallel_size != ''", fallback)
        self.assertIn("github.event_name == 'workflow_dispatch'", fallback)
        self.assertIn("!inputs.run_live_vllm && !inputs.run_codex_acceptance", fallback)
        guard = step_block("gpu-start-runner", "Fail the job unless a runner started")
        self.assertNotIn("continue-on-error:", guard)
        self.assertIn("steps.start.outcome == 'failure'", guard)
        self.assertIn("steps.start-fallback.outcome != 'success'", guard)
        self.assertIn("PRIMARY_INSTANCE_ID: ${{ steps.start.outputs.ec2-instance-id }}", guard)
        self.assertIn("FALLBACK_OUTCOME: ${{ steps.start-fallback.outcome }}", guard)
        self.assertIn("the retry was skipped so cleanup can terminate the instance", guard)
        self.assertIn("the fallback profile also failed to start a runner", guard)
        self.assertIn("no fallback retry ran", guard)
        self.assertIn("exit 1", guard)
        codex = " ".join(job_body(CODEX_JOB).split())
        self.assertIn(
            "CODEX_TENSOR_PARALLEL_SIZE: >- ${{"
            " needs.gpu-start-runner.outputs.tensor-parallel-size ||", codex)

    def test_candidate_vllm_argv_uses_dispatch_settings(self):
        for runtime, device in (("docker", ["--gpus", "all"]), ("podman", ["--device", "nvidia.com/gpu=all"])):
            with self.subTest(runtime=runtime), tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                executable = directory / runtime
                executable.write_text('#!/bin/bash\nprintf "%s\\0" "$@" >> "$ARGV_CAPTURE"\n')
                executable.chmod(0o755)
                capture = directory / "argv"
                env = {
                    **os.environ,
                    "PATH": f"{directory}:{os.environ['PATH']}",
                    "ARGV_CAPTURE": str(capture),
                    "GITHUB_ENV": str(directory / "github-env"),
                    "VLLM_SERVED_IMAGE": "",
                    "CONTAINER_RUNTIME": runtime,
                    "GPU_HF_CACHE_DIR": str(directory / "hf"),
                    "CODEX_VLLM_BASE_IMAGE": "vllm-test-image",
                    "CODEX_VLLM_FLAGS": " ".join(CODEX_PIN["launch"]["flags"]),
                    "CODEX_CANDIDATE": "true",
                    "CODEX_MODEL": "openai/gpt-oss-120b",
                    "CODEX_MODEL_REVISION": "a" * 40,
                    "CODEX_VLLM_MODEL": "gpt-oss-120b",
                    "CODEX_BACKEND_TOKEN": "synthetic-credential",
                    "CODEX_MAX_MODEL_LEN": "24576",
                    "CODEX_TENSOR_PARALLEL_SIZE": "4",
                    "CODEX_TOOL_CALL_PARSER": "openai",
                    "CODEX_REASONING_PARSER": "openai_gptoss",
                }
                script = step_script(CODEX_JOB, "Start keyed vLLM for Codex")
                subprocess.run(["bash", "-c", script], env=env, check=True)
                argv = capture.read_text().split("\0")[:-1]
                self.assertEqual(argv[:6], ["pull", "vllm-test-image", "run", "-d", "--name", "vllm"])
                self.assertEqual(argv[6:9], [*device, "--ipc=host"])
                self.assertIn("--pull=never", argv)
                mount = f"{directory}/hf:/root/.cache/huggingface" + (":Z" if runtime == "podman" else "")
                self.assertEqual(argv[argv.index("-v") + 1], mount)
                self.assertEqual(argv[argv.index("-e") + 1], "HUGGING_FACE_HUB_TOKEN")
                self.assertEqual(argv[argv.index("--model") - 1], "vllm-test-image")
                self.assertEqual(argv[argv.index("--model"):], [
                    "--model", "openai/gpt-oss-120b", "--max-model-len", "24576",
                    "--enable-auto-tool-choice", "--tool-call-parser", "openai",
                    "--reasoning-parser", "openai_gptoss", "--gpu-memory-utilization", "0.9", "--seed", "0",
                    "--revision", "a" * 40, "--tokenizer-revision", "a" * 40, "--tensor-parallel-size", "4",
                    "--served-model-name", "gpt-oss-120b", "--api-key", "synthetic-credential",
                ])

                # check-pins accepts the equals form for these options as well.
                for option in ("--model", "--max-model-len", "--tool-call-parser", "--reasoning-parser"):
                    env["CODEX_VLLM_FLAGS"] = env["CODEX_VLLM_FLAGS"].replace(f"{option} ", f"{option}=")
                capture.unlink()
                subprocess.run(["bash", "-c", script], env=env, check=True)
                self.assertEqual(capture.read_text().split("\0")[:-1], argv)

                capture.unlink()
                env.update(CODEX_TENSOR_PARALLEL_SIZE="1", CODEX_TOOL_CALL_PARSER="none",
                           CODEX_REASONING_PARSER="none")
                subprocess.run(["bash", "-c", script], env=env, check=True)
                single_gpu_argv = capture.read_text().split("\0")
                for absent in ("--ipc=host", "--tensor-parallel-size", "--enable-auto-tool-choice",
                               "--tool-call-parser", "--reasoning-parser"):
                    self.assertNotIn(absent, single_gpu_argv)

    def test_baked_codex_launch_preserves_pins_and_dispatch_overrides(self):
        flags = CODEX_PIN["launch"]["flags"]
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            runtime = directory / "docker"
            runtime.write_text('#!/bin/bash\nprintf "%s\\0" "$@" >> "$ARGV_CAPTURE"\n')
            runtime.chmod(0o755)
            capture = directory / "argv"
            env = {
                **os.environ,
                "PATH": f"{directory}:{os.environ['PATH']}",
                "ARGV_CAPTURE": str(capture),
                "GITHUB_ENV": str(directory / "github-env"),
                "CONTAINER_RUNTIME": "docker",
                "CODEX_CANDIDATE": "false",
                "CODEX_VLLM_FLAGS": " ".join(flags),
                "CODEX_VLLM_MODEL": CODEX_PIN["served_model_name"],
                "CODEX_BACKEND_TOKEN": "synthetic-credential",
                "VLLM_SERVED_IMAGE": "test-baked-image",
                "CODEX_MAX_MODEL_LEN": "",
                "CODEX_TOOL_CALL_PARSER": "",
                "CODEX_REASONING_PARSER": "",
                "CODEX_TENSOR_PARALLEL_SIZE": "1",
            }
            script = step_script(CODEX_JOB, "Start keyed vLLM for Codex")
            for overrides in (False, True):
                with self.subTest(overrides=overrides):
                    if overrides:
                        env.update(CODEX_MAX_MODEL_LEN="24576", CODEX_TOOL_CALL_PARSER="none",
                                   CODEX_REASONING_PARSER="openai_gptoss", CODEX_TENSOR_PARALLEL_SIZE="4",
                                   CODEX_VLLM_MODEL="custom-qwen")
                    subprocess.run(["bash", "-c", script], env=env, check=True)
                    argv = capture.read_text().split("\0")[:-1]
                    capture.unlink()
                    self.assertEqual(argv[0], "run")
                    self.assertIn("--pull=never", argv)
                    self.assertNotIn("-v", argv)
                    self.assertNotIn("-e", argv)
                    args = argv[argv.index("test-baked-image") + 1:]
                    effective = env.copy()
                    github_env = Path(env["GITHUB_ENV"])
                    if github_env.exists():
                        effective.update(line.split("=", 1) for line in github_env.read_text().splitlines())
                        github_env.unlink()
                    for variable, option in (("CODEX_MAX_MODEL_LEN", "--max-model-len"),
                                             ("CODEX_TOOL_CALL_PARSER", "--tool-call-parser"),
                                             ("CODEX_REASONING_PARSER", "--reasoning-parser")):
                        expected = args[args.index(option) + 1] if option in args else "none"
                        self.assertEqual(effective[variable], expected)
                    self.assertEqual(args[args.index("--model") + 1], flags[flags.index("--model") + 1])
                    self.assertEqual(args[args.index("--served-model-name") + 1], env["CODEX_VLLM_MODEL"])
                    self.assertEqual(args[args.index("--api-key") + 1], env["CODEX_BACKEND_TOKEN"])
                    if overrides:
                        self.assertIn("--ipc=host", argv)
                        for option, expected in (("--tensor-parallel-size", "4"), ("--max-model-len", "24576"),
                                                 ("--reasoning-parser", "openai_gptoss")):
                            self.assertEqual(args.count(option), 1)
                            self.assertEqual(args[args.index(option) + 1], expected)
                        self.assertNotIn("--enable-auto-tool-choice", args)
                        self.assertNotIn("--tool-call-parser", args)
                    else:
                        for index, flag in enumerate(flags):
                            if flag.startswith("--"):
                                self.assertEqual(args.count(flag), 1)
                                if index + 1 < len(flags) and not flags[index + 1].startswith("--"):
                                    self.assertEqual(args[args.index(flag) + 1], flags[index + 1])

    def test_codex_preflight_preserves_qwen_budget_and_can_skip_chat(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            curl = directory / "curl"
            curl.write_text('#!/bin/bash\nprintf "%s\\n" "$@" >> "$ARGV_CAPTURE"\n')
            curl.chmod(0o755)
            capture = directory / "argv"
            script = step_script(CODEX_JOB, "Preflight vLLM Responses and Chat Completions")
            for candidate, skip_chat, chat_budget in (("false", "false", 1),
                                                       ("true", "false", 16),
                                                       ("true", "true", None)):
                with self.subTest(candidate=candidate, skip_chat=skip_chat):
                    capture.unlink(missing_ok=True)
                    env = {
                        **os.environ,
                        "PATH": f"{directory}:{os.environ['PATH']}",
                        "ARGV_CAPTURE": str(capture),
                        "CODEX_BACKEND_TOKEN": "synthetic-credential",
                        "CODEX_VLLM_MODEL": "gpt-oss-120b" if candidate == "true" else "qwen3-8b",
                        "CODEX_CANDIDATE": candidate,
                        "CODEX_SKIP_TRANSLATED": skip_chat,
                    }
                    subprocess.run(["bash", "-c", script], env=env, check=True)
                    args = capture.read_text().splitlines()
                    urls = [arg for arg in args if arg.startswith("http://127.0.0.1:8000/")]
                    paths = ["health", "v1/models", "v1/responses"]
                    if chat_budget is not None:
                        paths.append("v1/chat/completions")
                        self.assertEqual(json.loads(args[-2])["max_tokens"], chat_budget)
                    self.assertEqual(urls, [f"http://127.0.0.1:8000/{path}" for path in paths])

    def test_provenance_records_chains_only_from_executed_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            native_chain = ["ai_operation", "openai_client_tool_compat", "credential_injection", "load_balancer"]
            (directory / "codex-acceptance-native.log").write_text(
                f"Codex acceptance filter chain: {json.dumps(native_chain)}\n"
            )
            env = {
                **os.environ,
                "RUNNER_TEMP": str(directory),
                "GITHUB_RUN_ID": "123",
                "GITHUB_RUN_ATTEMPT": "2",
                "CODEX_CANDIDATE": "true",
                "CODEX_VERSION": "0.170.0",
                "CODEX_MODEL_REVISION": "a" * 40,
                "CODEX_MODEL": "openai/gpt-oss-120b",
                "CODEX_VLLM_MODEL": "gpt-oss-120b",
                "VLLM_SERVED_IMAGE": "vllm-test-image",
                "CODEX_MAX_MODEL_LEN": "24576",
                "CODEX_TENSOR_PARALLEL_SIZE": "4",
                "CODEX_TOOL_CALL_PARSER": "openai",
                "CODEX_REASONING_PARSER": "openai_gptoss",
                "CODEX_GPU_INSTANCE_TYPE": "g6e.12xlarge",
                "CODEX_NATIVE": "success",
                "CODEX_TRANSLATED": "skipped",
                "CODEX_COMPACTION": "failure",
            }
            (directory / "codex-vllm-image.json").write_text(json.dumps({"image_tag": "stale"}))
            script = step_script(CODEX_JOB, "Capture Codex acceptance scenarios")
            subprocess.run(["bash", "-c", script], cwd=ROOT, env=env, check=True)
            result = json.loads((directory / "codex-acceptance.json").read_text())
            self.assertEqual((result["run_id"], result["attempt"]), (123, 2))
            self.assertEqual(result["provenance"]["filter_chains"], {"codex_native": native_chain})
            self.assertTrue(result["provenance"]["candidate"])
            self.assertNotIn("backend", result)
            self.assertEqual(result["provenance"]["backend"]["vllm_image"], "vllm-test-image")
            self.assertEqual(result["provenance"]["backend"]["model"], "openai/gpt-oss-120b")
            self.assertEqual(result["provenance"]["backend"]["max_model_len"], 24576)
            self.assertEqual(result["provenance"]["backend"]["resolved_revision"], "a" * 40)
            self.assertEqual(result["provenance"]["runner"]["instance_type"], "g6e.12xlarge")
            self.assertEqual([case["status"] for case in result["cases"]], ["success", "skipped", "failure", "unexecuted", "unexecuted"])

            # The prepare step supplies the baked checkpoint, revision, and image identity.
            baked = {"model": "Qwen/Qwen3-8B", "model_revision": "b" * 40,
                     "image_tag": "test-baked-image", "image_source": "registry",
                     "local_image_id": "sha256:test-baked", "registry_digest": "sha256:test-registry"}
            (directory / "codex-vllm-image.json").write_text(json.dumps(baked))
            env.update(CODEX_CANDIDATE="false", CODEX_MODEL=baked["model"], CODEX_MODEL_REVISION="",
                       BAKED_REVISION=baked["model_revision"],
                       CODEX_VLLM_MODEL="custom-qwen", VLLM_SERVED_IMAGE=baked["image_tag"])
            subprocess.run(["bash", "-c", script], cwd=ROOT, env=env, check=True)
            result = json.loads((directory / "codex-acceptance.json").read_text())
            self.assertFalse(result["provenance"]["candidate"])
            self.assertEqual(result["backend"], baked)
            backend = result["provenance"]["backend"]
            for key, expected in (("model", baked["model"]), ("resolved_revision", baked["model_revision"]),
                                  ("vllm_image", baked["image_tag"]), ("served_model_name", "custom-qwen"),
                                  ("max_model_len", 24576), ("tensor_parallel_size", 4),
                                  ("tool_call_parser", "openai"), ("reasoning_parser", "openai_gptoss")):
                self.assertEqual(backend[key], expected, key)

            env["CODEX_COMPACTION"] = "success"
            missing = subprocess.run(["bash", "-c", script], cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("Missing filter-chain evidence for: codex_compaction", missing.stderr)

            # If preparation failed before launch, the effective context is unknown.
            (directory / "codex-vllm-image.json").unlink()
            env.update(CODEX_NATIVE="skipped", CODEX_COMPACTION="skipped", CODEX_MAX_MODEL_LEN="",
                       VLLM_SERVED_IMAGE="", CODEX_MODEL="", BAKED_REVISION="")
            subprocess.run(["bash", "-c", script], cwd=ROOT, env=env, check=True)
            result = json.loads((directory / "codex-acceptance.json").read_text())
            self.assertIsNone(result["provenance"]["backend"]["max_model_len"])
            self.assertNotIn("backend", result)
