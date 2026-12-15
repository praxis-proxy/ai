"""Focused checks for native GPU report and release-note behavior."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[2] / ".github/scripts/vllm_qualification.py"
spec = importlib.util.spec_from_file_location("vllm_qualification", SCRIPT)
qualification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qualification)
plugin_spec = importlib.util.spec_from_file_location(
    "qualification_plugin", Path(__file__).resolve().parents[1] / "integration/sdk/openai/qualification_plugin.py"
)
plugin = importlib.util.module_from_spec(plugin_spec)
plugin_spec.loader.exec_module(plugin)
support_spec = importlib.util.spec_from_file_location(
    "support_report", SCRIPT.parent / "support_report.py"
)
support = importlib.util.module_from_spec(support_spec)
support_spec.loader.exec_module(support)


def result(cases, exit_code=0):
    return {"selected": [{"id": name, "outcome": outcome, "reason": reason}
                         for name, outcome, reason in cases],
            "deselected": [{"id": "excluded", "reason": "excluded by test selection"}],
            "exit_code": exit_code, "dependencies": {"openai": "2.9.0"}}


def report():
    return {
        "schema_version": qualification.VERSION, "profile": qualification.PROFILE,
        "requested": True, "status": "passed", "reason": "native and translation cases completed",
        "workflow": {"run_id": 17, "attempt": 2, "url": "https://github.com/praxis-proxy/ai/actions/runs/17"},
        "gateway": {"checkout_sha": "a" * 40, "binary_sha256": "b" * 64,
                    "praxis_version": "0.7.2"},
        "backend": {"version": "0.30.0", "local_image_id": "sha256:" + "c" * 64},
        "model": {"identifier": "Qwen/Qwen3-8B", "resolved_revision": None},
        "configuration": {"reference_path": "examples/configs/openai/responses/full-flow-agentic.yaml",
                          "sha256": "d" * 64, "storage_backend": "postgresql"},
        "suites": {"native_responses": {"status": "passed",
                                        "selected": [{"id": "native text", "profile": "native", "outcome": "passed", "reason": "", "sdk_version": "2.9.0", "sdk_lane": "2.x"}],
                                        "totals": {"passed": 1, "xfailed": 0},
                                        "dependencies": {"openai": "2.9.0"}},
                   "translation": {"status": "passed",
                                   "selected": [{"id": "translated stream", "profile": "translation", "outcome": "passed", "reason": "", "sdk_version": "2.9.0", "sdk_lane": "2.x"}],
                                   "totals": {"passed": 1, "xfailed": 0}},
                   "supporting": {"status": "passed",
                                  "selected": [{"id": "stubbed replay", "profile": "supporting", "outcome": "passed", "reason": "", "sdk_version": "2.9.0", "sdk_lane": "2.x"}],
                                  "totals": {"passed": 1, "xfailed": 0}},
                   "unclassified": {"status": "empty", "selected": []},
                   "credentialed_tools": {"status": "skipped"},
                   "claude_acceptance": {"status": "success"},
                   "codex_acceptance": {"status": "skipped"}},
        "limitations": qualification.LIMITATIONS,
    }


class QualificationTest(unittest.TestCase):
    def test_codex_capture_keeps_assertion_results_and_lane_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            evidence = Path(directory, "native.json")
            evidence.write_text(json.dumps({"example": "client-tool-compat.yaml", "client_version": "0.172.0",
                                            "client_model": "gpt-5.5", "transport": "HTTP/SSE",
                                            "sandbox": "danger-full-access", "web_search": "disabled",
                                            "gateway_filters": ["basic_auth", "iterative_request_router"],
                                            "outcomes": [["verified file edit", "passed"]]}))
            output = Path(directory, "acceptance.json")
            search = Path(directory, "search.json")
            search.write_text(json.dumps({"example": "client-tool-compat.yaml", "client_version": "0.172.0",
                                          "client_model": "gpt-5.5", "transport": "HTTP",
                                          "sandbox": "read-only", "web_search": "live",
                                          "gateway_filters": ["basic_auth", "iterative_request_router"],
                                          "outcomes": [["cited live search source", "passed"]]}))
            env = {"GITHUB_RUN_ID": "17", "GITHUB_RUN_ATTEMPT": "2", "VLLM_GPU_MODEL": "checkpoint",
                   "CODEX_VLLM_MODEL": "served", "VLLM_GPU_IMAGE": "image", "CODEX_TOOL_CALL_PARSER": "hermes",
                   "CODEX_REASONING_PARSER": "deepseek_r1", "CODEX_NATIVE": "success",
                   "CODEX_NATIVE_EVIDENCE": str(evidence), "CODEX_TRANSLATED": "skipped",
                   "CODEX_NATIVE_SEARCH": "success", "CODEX_NATIVE_SEARCH_EVIDENCE": str(search),
                   "CODEX_TRANSLATED_SEARCH": "failure"}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                qualification, "model_revision", return_value=None
            ), mock.patch.object(subprocess, "check_output", return_value="abcd"):
                qualification.capture_codex(output)
            suite = qualification.acceptance(output, "success", 17, 2, "abcd", "Codex")
            native, translated, compaction, native_search, translated_search = suite["cases"]
            self.assertEqual(native_search["capabilities"]["outcomes"], [["cited live search source", "passed"]])
            self.assertEqual(translated_search, {"id": "codex_translated_search", "status": "failure"})
            self.assertEqual(suite["cases"][0]["capabilities"]["checkpoint"], "checkpoint")
            self.assertNotIn("checkout_sha", native["capabilities"])
            self.assertEqual(native["capabilities"]["outcomes"], [["verified file edit", "passed"]])
            self.assertEqual(native["capabilities"]["gateway_filters"], ["basic_auth", "iterative_request_router"])
            self.assertEqual(native["capabilities"]["served_model"], "served")
            self.assertIsNone(native["capabilities"]["resolved_revision"])
            self.assertEqual(translated, {"id": "codex_translated", "status": "skipped"})
            self.assertEqual(compaction, {"id": "codex_compaction", "status": "unexecuted"})

    def test_codex_capture_keeps_step_status_without_enrichment(self):
        with tempfile.TemporaryDirectory() as directory:
            invalid = Path(directory, "invalid.json")
            invalid.write_text("[]")
            output = Path(directory, "acceptance.json")
            env = {"GITHUB_RUN_ID": "17", "GITHUB_RUN_ATTEMPT": "2", "CODEX_NATIVE": "failure",
                   "CODEX_NATIVE_EVIDENCE": str(invalid)}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                subprocess, "check_output", return_value="abcd"
            ):
                qualification.capture_codex(output)
            suite = qualification.acceptance(output, "failure", 17, 2, "abcd", "Codex")
            self.assertEqual(suite["cases"][0], {"id": "codex_native", "status": "failure"})

    def test_claude_capture_adds_lane_backend_to_each_scenario(self):
        with tempfile.TemporaryDirectory() as directory:
            evidence = Path(directory, "native.json")
            evidence.write_text(json.dumps({"client_version": "2.1.332", "client_model": "qwen3-8b",
                                            "permission_mode": "acceptEdits", "example": "anthropic/messages-native-vllm.yaml",
                                            "gateway_filters": ["basic_auth"],
                                            "outcomes": [["verified coding task", "passed"]]}))
            invalid = Path(directory, "invalid.json")
            invalid.write_text("[]")
            image = Path(directory, "image.json")
            image.write_text(json.dumps({"image_tag": "registry/image:tag", "model": "Qwen/Qwen3-8B",
                                         "model_revision": None}))
            output = Path(directory, "acceptance.json")
            env = {"GITHUB_RUN_ID": "17", "GITHUB_RUN_ATTEMPT": "2", "CLAUDE_IMAGE_RECORD": str(image),
                   "VLLM_SERVED_MODEL": "qwen3-8b", "RUNNER_TEMP": directory,
                   "VLLM_FLAGS": "--model /opt/m --tool-call-parser hermes --reasoning-parser qwen3",
                   "CLAUDE_NATIVE_EDITS": "success", "CLAUDE_NATIVE_EDITS_EVIDENCE": str(evidence),
                   "CLAUDE_TRANSLATED_EDITS": "failure", "CLAUDE_TRANSLATED_EDITS_EVIDENCE": str(invalid)}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                subprocess, "check_output", return_value="abcd"
            ):
                qualification.capture_claude(output)
            suite = qualification.acceptance(output, "success", 17, 2, "abcd", "Claude")
            native, translated, *rest = suite["cases"]
            self.assertEqual(native["capabilities"], {
                "client_version": "2.1.332", "client_model": "qwen3-8b", "permission_mode": "acceptEdits",
                "gateway_filters": ["basic_auth"], "example": "anthropic/messages-native-vllm.yaml",
                "outcomes": [["verified coding task", "passed"]], "checkpoint": "Qwen/Qwen3-8B",
                "resolved_revision": None, "served_model": "qwen3-8b", "image": "registry/image:tag",
                "tool_parser": "hermes", "reasoning_parser": "qwen3",
            })
            self.assertEqual(translated, {"id": "claude_translated_edits", "status": "failure"})
            self.assertEqual([case["id"] for case in rest],
                             ["claude_native_auto", "claude_translated_auto", "claude_planning",
                              "claude_web_search", "claude_compaction",
                              "anthropic_messages", "anthropic_stubbed_web_search", "anthropic_mcp_connector",
                              "anthropic_credentialed_web_search", "selected_anthropic_openai_chat"])
            self.assertTrue(all(case["status"] == "unexecuted" for case in rest))
            self.assertEqual(suite["backend"]["image_tag"], "registry/image:tag")

    def test_claude_capture_assembles_sdk_cases_in_one_write(self):
        with tempfile.TemporaryDirectory() as directory:
            pytest_cases = Path(directory, "anthropic-messages-cases.json")
            pytest_cases.write_text(json.dumps({"selected": [{"id": "messages_basic", "outcome": "passed"}]}))
            output = Path(directory, "acceptance.json")
            env = {"GITHUB_RUN_ID": "17", "GITHUB_RUN_ATTEMPT": "2", "RUNNER_TEMP": directory,
                   "VLLM_SERVED_MODEL": "qwen3-8b", "VLLM_FLAGS": "",
                   "ANTHROPIC_MESSAGES": "success", "ANTHROPIC_STUBBED_WEB_SEARCH": "failure"}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                subprocess, "check_output", return_value="abcd"
            ):
                qualification.capture_claude(output)
            cases = json.loads(output.read_text())["cases"]
            self.assertEqual(len(cases), 12)
            messages = next(case for case in cases if case["id"] == "anthropic_messages")
            self.assertEqual(messages["status"], "success")
            self.assertEqual(messages["pytest"], {"selected": [{"id": "messages_basic", "outcome": "passed"}]})
            search = next(case for case in cases if case["id"] == "anthropic_stubbed_web_search")
            self.assertEqual(search["status"], "failure")
            self.assertNotIn("pytest", search)

    def test_claude_capture_writes_nothing_when_sdk_cases_are_malformed(self):
        with tempfile.TemporaryDirectory() as directory:
            pytest_cases = Path(directory, "anthropic-messages-cases.json")
            pytest_cases.write_text("{not json")
            output = Path(directory, "acceptance.json")
            env = {"GITHUB_RUN_ID": "17", "GITHUB_RUN_ATTEMPT": "2", "RUNNER_TEMP": directory,
                   "ANTHROPIC_MESSAGES": "success"}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                subprocess, "check_output", return_value="abcd"
            ):
                with self.assertRaises(SystemExit):
                    qualification.capture_claude(output)
            self.assertFalse(output.exists())

    def test_claude_capture_reads_the_equals_flag_spelling(self):
        with tempfile.TemporaryDirectory() as directory:
            evidence = Path(directory, "native.json")
            evidence.write_text(json.dumps({"client_version": "2.1.332", "client_model": "qwen3-8b",
                                            "permission_mode": "acceptEdits", "example": "anthropic/messages-native-vllm.yaml",
                                            "gateway_filters": ["basic_auth"],
                                            "outcomes": [["verified coding task", "passed"]]}))
            image = Path(directory, "image.json")
            image.write_text(json.dumps({"image_tag": "registry/image:tag", "model": "Qwen/Qwen3-8B",
                                         "model_revision": None}))
            output = Path(directory, "acceptance.json")
            env = {"GITHUB_RUN_ID": "17", "GITHUB_RUN_ATTEMPT": "2", "CLAUDE_IMAGE_RECORD": str(image),
                   "RUNNER_TEMP": directory,
                   "VLLM_SERVED_MODEL": "qwen3-8b",
                   "VLLM_FLAGS": "--model=/opt/m --tool-call-parser=hermes --reasoning-parser=qwen3",
                   "CLAUDE_NATIVE_EDITS": "success", "CLAUDE_NATIVE_EDITS_EVIDENCE": str(evidence)}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                subprocess, "check_output", return_value="abcd"
            ):
                qualification.capture_claude(output)
            suite = qualification.acceptance(output, "success", 17, 2, "abcd", "Claude")
            self.assertEqual(suite["cases"][0]["capabilities"]["tool_parser"], "hermes")
            self.assertEqual(suite["cases"][0]["capabilities"]["reasoning_parser"], "qwen3")

    def test_successful_claude_scenario_with_incomplete_evidence_fails_the_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            invalid = Path(directory, "invalid.json")
            invalid.write_text("[]")
            output = Path(directory, "acceptance.json")
            env = {"GITHUB_RUN_ID": "17", "GITHUB_RUN_ATTEMPT": "2", "RUNNER_TEMP": directory,
                   "VLLM_SERVED_MODEL": "qwen3-8b",
                   "VLLM_FLAGS": "--tool-call-parser hermes --reasoning-parser qwen3",
                   "CLAUDE_NATIVE_EDITS": "success", "CLAUDE_NATIVE_EDITS_EVIDENCE": str(invalid),
                   "CLAUDE_TRANSLATED_EDITS": "success"}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                subprocess, "check_output", return_value="abcd"
            ):
                with self.assertRaises(SystemExit) as raised:
                    qualification.capture_claude(output)
            self.assertIn("claude_native_edits", str(raised.exception))
            self.assertIn("claude_translated_edits", str(raised.exception))
            # The artifact preserves what did happen, for diagnosis.
            self.assertEqual(len(json.loads(output.read_text())["cases"]), 12)

    def test_successful_claude_scenario_without_parser_pins_fails_the_capture(self):
        # A pin edit that drops the parser flags must not leave the lane green
        # while every capability row renders as Unverified.
        with tempfile.TemporaryDirectory() as directory:
            evidence = Path(directory, "native.json")
            evidence.write_text(json.dumps({"client_version": "2.1.332", "client_model": "qwen3-8b",
                                            "permission_mode": "acceptEdits", "example": "anthropic/messages-native-vllm.yaml",
                                            "gateway_filters": ["basic_auth"],
                                            "outcomes": [["verified coding task", "passed"]]}))
            image = Path(directory, "image.json")
            image.write_text(json.dumps({"image_tag": "registry/image:tag", "model": "Qwen/Qwen3-8B",
                                         "model_revision": None}))
            output = Path(directory, "acceptance.json")
            env = {"GITHUB_RUN_ID": "17", "GITHUB_RUN_ATTEMPT": "2", "CLAUDE_IMAGE_RECORD": str(image),
                   "RUNNER_TEMP": directory,
                   "VLLM_SERVED_MODEL": "qwen3-8b", "VLLM_FLAGS": "--model /opt/m",
                   "CLAUDE_NATIVE_EDITS": "success", "CLAUDE_NATIVE_EDITS_EVIDENCE": str(evidence)}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                subprocess, "check_output", return_value="abcd"
            ):
                with self.assertRaises(SystemExit) as raised:
                    qualification.capture_claude(output)
            self.assertIn("claude_native_edits", str(raised.exception))
            self.assertIn("tool_parser", str(raised.exception))
            self.assertIn("reasoning_parser", str(raised.exception))

    def test_successful_codex_scenario_without_evidence_fails_the_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory, "acceptance.json")
            env = {"GITHUB_RUN_ID": "17", "GITHUB_RUN_ATTEMPT": "2", "CODEX_NATIVE": "success"}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                subprocess, "check_output", return_value="abcd"
            ):
                with self.assertRaises(SystemExit) as raised:
                    qualification.capture_codex(output)
            self.assertIn("codex_native", str(raised.exception))

    def test_flag_value_accepts_both_cli_spellings(self):
        self.assertEqual(qualification.flag_value("--tool-call-parser hermes", "--tool-call-parser"), "hermes")
        self.assertEqual(qualification.flag_value("--tool-call-parser=hermes", "--tool-call-parser"), "hermes")
        self.assertEqual(
            qualification.flag_value("--model=/opt/m --tool-call-parser=hermes --reasoning-parser qwen3",
                                     "--reasoning-parser"),
            "qwen3",
        )
        self.assertIsNone(qualification.flag_value("--model /opt/m", "--tool-call-parser"))
        self.assertIsNone(qualification.flag_value("--tool-call-parser", "--tool-call-parser"))
        self.assertIsNone(qualification.flag_value("--tool-call-parser=", "--tool-call-parser"))
        self.assertIsNone(qualification.flag_value("--tool-call-parser --reasoning-parser qwen3",
                                                   "--tool-call-parser"))
        self.assertIsNone(qualification.flag_value("--tool-call-parser hermes --tool-call-parser qwen3",
                                                   "--tool-call-parser"))

    def test_capture_required_fields_match_the_renderer(self):
        # The capture-time completeness check and the report renderer must agree
        # on what complete evidence means, or one of them drifts silently.
        self.assertEqual(qualification.CLAUDE_REQUIRED_SETUP_FIELDS, support.CLAUDE.setup_fields)
        self.assertEqual(qualification.CLAUDE_REQUIRED_LIST_FIELDS, support.CLAUDE.list_fields)
        self.assertEqual(qualification.CODEX_REQUIRED_SETUP_FIELDS, support.CODEX.setup_fields)
        self.assertEqual(qualification.CODEX_REQUIRED_LIST_FIELDS, support.CODEX.list_fields)

    def test_release_uses_recent_ancestor_nightly_and_discloses_newer_failure(self):
        timestamp = qualification.now()
        def run(identifier, conclusion="success", sha="a" * 40, created=timestamp):
            return {"id": identifier, "run_attempt": 2, "head_sha": sha,
                    "status": "completed", "conclusion": conclusion,
                    "created_at": created, "html_url": f"https://example.test/{identifier}"}

        for scenario in ("passed", "legacy", "expired", "unrelated", "missing_job",
                         "missing_acceptance_cleanup", "incomplete", "invalid", "missing_artifact"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                older = run(17, created="2020-01-01T00:00:00+00:00" if scenario == "expired" else timestamp)
                newer = run(18, "failure")
                source = report()
                if scenario == "incomplete":
                    source.update(status="incomplete", reason="required provenance unavailable: vLLM version")
                    source["backend"]["version"] = None
                if scenario == "invalid":
                    source["gateway"]["checkout_sha"] = "z" * 40

                def api(endpoint):
                    if "/runs?" in endpoint:
                        return {"workflow_runs": [newer, older]}
                    if "/compare/" in endpoint:
                        return {"status": "diverged" if scenario == "unrelated" else "ahead"}
                    runner_jobs = (qualification.GPU_SHARED_RUNNER_JOBS if scenario == "legacy"
                                   else qualification.GPU_SPLIT_RUNNER_JOBS)
                    jobs = [{"name": name, "conclusion": "success"}
                            for name in (*qualification.GPU_REQUIRED_JOBS, *runner_jobs)]
                    if scenario == "missing_job":
                        jobs = [job for job in jobs if job["name"] != "pi acceptance on real vLLM (GPU)"]
                    if scenario == "missing_acceptance_cleanup":
                        jobs = [job for job in jobs if job["name"] != "Stop ephemeral EC2 GPU acceptance runner"]
                    return {"jobs": jobs, "total_count": len(jobs)}

                def download(argv, **kwargs):
                    path = Path(argv[argv.index("--dir") + 1])
                    path.mkdir(parents=True)
                    (path / "qualification.json").write_text(json.dumps(source))
                    return SimpleNamespace(returncode=1 if scenario == "missing_artifact" else 0)

                with mock.patch.object(qualification, "gh_json", side_effect=api), \
                     mock.patch.object(qualification.subprocess, "run", side_effect=download):
                    qualification.release_evidence(SimpleNamespace(repo="example/repo", sha="b" * 40, output_dir=directory))
                selected = json.loads((Path(directory) / "qualification.json").read_text())
                if scenario in ("passed", "legacy"):
                    self.assertEqual(selected["status"], "passed")
                    self.assertEqual(selected["gateway"]["checkout_sha"], "a" * 40)
                    self.assertEqual(selected["release_context"]["release_sha"], "b" * 40)
                    self.assertEqual(selected["release_context"]["newer_runs"][0]["conclusion"], "failure")
                    rendered = qualification.render(selected)
                    self.assertIn("changes since that checkout have not been GPU validated", rendered)
                    self.assertIn("https://example.test/18", rendered)
                else:
                    self.assertEqual(selected["status"], "unavailable")

    def test_exact_evidence_requires_a_verified_run_at_the_release_sha(self):
        sha = "b" * 40

        def run(identifier, run_sha=sha, status="completed"):
            return {"id": identifier, "run_attempt": 2, "head_sha": run_sha,
                    "status": status, "conclusion": "success",
                    "created_at": "2026-11-10T00:00:00+00:00",
                    "html_url": f"https://example.test/{identifier}"}

        scenarios = {
            # A nightly for a different commit is not this release's evidence.
            "other_commit": (run(17, run_sha="c" * 40), report()),
            "unfinished": (run(17, status="in_progress"), report()),
            "verified": (run(17), report()),
            "failed_client": (run(17), report()),
            "failed_cleanup": (run(17), report()),
            # An artifact from another run id cannot be attributed to this run.
            "stale_artifact": (run(17), {**report(), "workflow": {"run_id": 99, "attempt": 2}}),
        }
        for scenario, (selected_run, source) in scenarios.items():
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                source["gateway"]["checkout_sha"] = sha

                def api(endpoint):
                    if endpoint.endswith("/attempts/2/jobs?per_page=100"):
                        failures = {
                            "failed_client": "Codex acceptance on real vLLM (GPU)",
                            "failed_cleanup": "Stop ephemeral EC2 GPU Responses suite runner",
                        }
                        names = (*qualification.GPU_REQUIRED_JOBS, *qualification.GPU_SPLIT_RUNNER_JOBS)
                        jobs = [{"name": name, "conclusion": "failure" if failures.get(scenario) == name else "success"}
                                for name in names]
                        return {"jobs": jobs, "total_count": len(jobs)}
                    return {"workflow_runs": [selected_run]}

                def download(argv, **kwargs):
                    path = Path(argv[argv.index("--dir") + 1])
                    path.mkdir(parents=True)
                    (path / "qualification.json").write_text(json.dumps(source))
                    return SimpleNamespace(returncode=0)

                with mock.patch.object(qualification, "gh_json", side_effect=api), \
                     mock.patch.object(qualification.subprocess, "run", side_effect=download):
                    qualification.exact_evidence(SimpleNamespace(
                        repo="example/repo", sha=sha, output_dir=directory))

                output = Path(directory) / "qualification.json"
                if scenario == "verified":
                    chosen = json.loads(output.read_text())
                    self.assertEqual(chosen["release_context"]["selection"], "exact release commit")
                    self.assertEqual(chosen["release_context"]["release_sha"], sha)
                    self.assertEqual(chosen["gateway"]["checkout_sha"], sha)
                else:
                    self.assertFalse(output.exists())

    def test_exact_evidence_reports_a_lookup_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(qualification, "gh_json", return_value=None):
                qualification.exact_evidence(SimpleNamespace(
                    repo="example/repo", sha="b" * 40, output_dir=directory))

            chosen = json.loads((Path(directory) / "qualification.json").read_text())
            self.assertEqual(chosen["status"], "unavailable")
            self.assertIn("lookup failed", chosen["reason"])

    def test_capture_with_python3_only_container(self):
        # The pinned runtime image installs python3 without a python alias.
        # Execute the actual probe code with a tiny stand-in vllm package.
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "vllm.py").write_text('__version__ = "0.32.0"\n')
            cases = directory / "cases.json"
            cases.write_text(json.dumps({
                "selected": [
                    {"id": profile, "profile": profile, "outcome": "passed", "reason": ""}
                    for profile in ("native", "translation")
                ],
                "exit_code": 0, "dependencies": {"openai": "2.9.0"},
            }))
            output = directory / "raw.json"
            check_output = subprocess.check_output
            probes = []

            def container_command(argv, **kwargs):
                if argv[:3] == ("podman", "exec", "vllm"):
                    probes.append(argv)
                    if argv[3] != "python3":
                        raise subprocess.CalledProcessError(127, argv)
                    return check_output(
                        [sys.executable, *argv[4:]], cwd=directory,
                        env={**os.environ, "PYTHONPATH": str(directory)}, **kwargs,
                    )
                return "a" * 40 if argv == ("git", "rev-parse", "HEAD") else "available"

            with mock.patch.dict(os.environ, {
                "CONTAINER_RUNTIME": "podman", "VLLM_GPU_MODEL": "test-model",
                "GITHUB_RUN_ID": "17", "GITHUB_RUN_ATTEMPT": "2",
            }), mock.patch.object(qualification.subprocess, "check_output", side_effect=container_command), \
                 mock.patch.object(qualification, "file_hash", return_value="b" * 64), \
                 mock.patch.object(qualification, "locked_version", return_value="0.8.0"), \
                 mock.patch.object(qualification, "image_inspect", return_value="image-id"):
                qualification.capture(SimpleNamespace(
                    responses=cases, credentialed=cases, setup="passed", output=output,
                ))
            captured = json.loads(output.read_text())
            self.assertEqual(captured["backend"]["version"], "0.32.0")
            # Every image_inspect query answers, as podman's RepoDigests does for
            # a local build; without a digest from resolve it is still local.
            self.assertEqual(captured["backend"]["image_source"], "local-build")
            self.assertIsNone(captured["backend"]["registry_digest"])
            # Missing model metadata remains unknown, not fabricated.
            self.assertIsNone(captured["model"]["resolved_revision"])
            self.assertEqual(len(probes), 2)
            self.assertTrue(all(argv[3] == "python3" for argv in probes))
            finished = qualification.finish(
                output, True, "success", "success", "skipped", "skipped",
                17, 2, "https://example.test/run", "a" * 40,
            )
            self.assertEqual(finished["status"], "passed", finished["reason"])
            captured["backend"]["version"] = None
            output.write_text(json.dumps(captured))
            unavailable = qualification.finish(
                output, True, "success", "success", "skipped", "skipped",
                17, 2, "https://example.test/run", "a" * 40,
            )
            self.assertEqual(unavailable["status"], "incomplete")
            self.assertEqual(unavailable["reason"], "required provenance unavailable: vLLM version")

    def test_capture_reports_registry_only_with_resolved_digest(self):
        # resolve-vllm-gpu-image hands over the pulled image's digest only when
        # it reused the published build.
        digest = "ghcr.io/praxis-proxy/vllm-gpu@sha256:" + "e" * 64
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            cases = directory / "cases.json"
            cases.write_text(json.dumps({"selected": [], "exit_code": 0}))
            output = directory / "raw.json"
            with mock.patch.dict(os.environ, {
                "CONTAINER_RUNTIME": "podman", "VLLM_GPU_MODEL": "test-model",
                "VLLM_GPU_IMAGE_DIGEST": digest,
            }), mock.patch.object(qualification.subprocess, "check_output", return_value="available"), \
                 mock.patch.object(qualification, "file_hash", return_value="b" * 64), \
                 mock.patch.object(qualification, "locked_version", return_value="0.8.0"), \
                 mock.patch.object(qualification, "image_inspect", return_value="image-id"):
                qualification.capture(SimpleNamespace(
                    responses=cases, credentialed=cases, setup="passed", output=output,
                ))
            backend = json.loads(output.read_text())["backend"]
        self.assertEqual(backend["image_source"], "registry")
        self.assertEqual(backend["registry_digest"], digest)

    def test_client_fixture_profiles_and_unknown_paths(self):
        def item(*fixtures, override=None):
            return SimpleNamespace(
                fixturenames=fixtures,
                obj=SimpleNamespace(qualification_profile=override),
            )

        self.assertEqual(plugin.profile_for_item(item("openai_client")), "native")
        self.assertEqual(plugin.profile_for_item(item("chat_streaming_client")), "translation")
        self.assertEqual(plugin.profile_for_item(item("reasoning_capture_client")), "supporting")
        self.assertEqual(plugin.profile_for_item(item("streaming_mcp_failure_client")), "supporting")
        self.assertEqual(plugin.profile_for_item(item("new_gateway_client")), "unclassified")
        self.assertEqual(plugin.profile_for_item(item("openai_client", "chat_streaming_client")), "unclassified")
        self.assertEqual(plugin.profile_for_item(item(override="supporting")), "supporting")

    def test_nightly_regression_fixture_profiles(self):
        profiles = {
            "admission_client": "native",
            "mcp_approval_floor_client": "native",
            "code_interpreter_capture_client": "supporting",
            "witness_backend_tool_client": "supporting",
            "backend_error_client": "supporting",
            "ttft_proxy": "supporting",
            "native_guardrails_client": "supporting",
            # #2423 and #2467 added stub-backend fixtures without profile
            # registration; their cases showed up unclassified and downgraded
            # the nightly qualification from passed to incomplete.
            "cache_breakpoint_capture_client": "supporting",
            "interrupted_web_search_client": "supporting",
        }
        for fixture, expected in profiles.items():
            with self.subTest(fixture=fixture):
                item = SimpleNamespace(fixturenames=[fixture], obj=SimpleNamespace())
                self.assertEqual(plugin.profile_for_item(item), expected)

    def test_mixed_profiles_do_not_turn_skipped_native_into_passed_qualification(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            cases = directory / "cases.json"
            cases.write_text(json.dumps({
                "selected": [
                    {"id": "native_case", "profile": "native", "outcome": "skipped", "reason": "no native proof"},
                    {"id": "translation_case", "profile": "translation", "outcome": "passed", "reason": ""},
                ],
                "deselected": [], "exit_code": 0,
                "dependencies": {"openai": "2.9.0"},
            }))
            credentialed = directory / "credentialed.json"
            credentialed.write_text(json.dumps(result([("credentialed", "skipped", "no key")])))
            output = directory / "raw.json"
            with mock.patch.object(qualification, "command", return_value="available"), \
                 mock.patch.object(qualification, "model_revision", return_value=None):
                qualification.capture(SimpleNamespace(
                    responses=cases, credentialed=credentialed, setup="passed", output=output,
                ))
            captured = json.loads(output.read_text())

        self.assertEqual(captured["suites"]["native_responses"]["status"], "skipped")
        self.assertEqual(captured["suites"]["native_responses"]["totals"]["passed"], 0)
        self.assertEqual(captured["suites"]["translation"]["status"], "passed")
        self.assertEqual(captured["suites"]["translation"]["totals"]["passed"], 1)
        self.assertNotEqual(captured["status"], "passed")

    def test_translation_failure_does_not_reclassify_native_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text(json.dumps({
                "selected": [
                    {"id": "native_case", "profile": "native", "outcome": "passed", "reason": ""},
                    {"id": "translation_case", "profile": "translation", "outcome": "failed", "reason": "adapter error"},
                ],
                "exit_code": 1, "dependencies": {"openai": "2.9.0"},
            }))
            native = qualification.suite("native_responses", path, "native")
            translation = qualification.suite("translation", path, "translation")
        self.assertEqual(native["status"], "passed")
        self.assertEqual(translation["status"], "failed")

    def test_combined_pass_requires_attributed_native_and_translation_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path = directory / "cases.json"
            selected = [
                {"id": profile, "profile": profile, "outcome": "passed", "reason": ""}
                for profile in ("native", "translation", "supporting")
            ]
            credentialed = directory / "credentialed.json"
            credentialed.write_text(json.dumps(result([("credentialed", "skipped", "no key")])))
            output = directory / "raw.json"
            args = SimpleNamespace(responses=path, credentialed=credentialed,
                                   setup="passed", output=output)
            with mock.patch.object(qualification, "command", return_value="available"), \
                 mock.patch.object(qualification, "model_revision", return_value=None):
                path.write_text(json.dumps({"selected": selected, "exit_code": 0,
                                            "dependencies": {"openai": "2.9.0"}}))
                qualification.capture(args)
                self.assertEqual(json.loads(output.read_text())["status"], "passed")
                selected.append({"id": "new fixture", "profile": "unclassified",
                                 "outcome": "passed", "reason": ""})
                path.write_text(json.dumps({"selected": selected, "exit_code": 0,
                                            "dependencies": {"openai": "2.9.0"}}))
                qualification.capture(args)
            self.assertEqual(json.loads(output.read_text())["status"], "incomplete")

    def test_strict_xpass_keeps_unexpected_pass_classification(self):
        plugin.pytest_runtest_logreport(SimpleNamespace(
            nodeid="strict_xpass", outcome="failed", when="call",
            longrepr="[XPASS(strict)] contract changed", skipped=False, passed=False,
        ))
        self.assertEqual(plugin._cases["strict_xpass"]["outcome"], "xpassed")

    def test_selected_deselected_and_xfail_are_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text(json.dumps(result([("passed", "passed", ""),
                                               ("expected", "xfailed", "known boundary"),
                                               ("skipped", "skipped", "no credentials")])) )
            suite = qualification.suite("native_responses", path)
        self.assertEqual(suite["status"], "passed")
        self.assertEqual(suite["totals"]["xfailed"], 1)
        self.assertEqual(len(suite["deselected"]), 1)
        self.assertEqual(suite["selected"][2]["reason"], "no credentials")

    def test_missing_zero_and_failed_cases_cannot_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            self.assertEqual(qualification.suite("native", path)["status"], "unexecuted")
            path.write_text(json.dumps(result([])))
            self.assertEqual(qualification.suite("native", path)["status"], "incomplete")
            path.write_text(json.dumps(result([("a", "failed", "assertion")])) )
            self.assertEqual(qualification.suite("native", path)["status"], "failed")
            path.write_text(json.dumps(result([("a", "xpassed", "contract changed")])) )
            self.assertEqual(qualification.suite("native", path)["status"], "needs_review")
            path.write_text(json.dumps(result([("a", "skipped", "no secret")])) )
            self.assertEqual(qualification.suite("native", path)["status"], "skipped")

    def test_hosted_summary_handles_runner_and_checkout_failures(self):
        missing = qualification.finish("/no/report.json", True, "failure", "skipped", "skipped", "skipped",
                                       17, 1, "https://example.test/run", "a" * 40,
                                       acceptance_start_result="success")
        self.assertEqual(missing["status"], "incomplete")
        self.assertEqual(missing["phases"]["provisioning"], "failure")
        self.assertEqual(missing["phases"]["acceptance_provisioning"], "success")
        self.assertIn("Client acceptance runner provisioning: success.",
                      qualification.render(missing, detailed=True))
        mismatch = report()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.json"
            path.write_text(json.dumps(mismatch))
            finished = qualification.finish(path, True, "success", "success", "success", "success",
                                            17, 2, "https://example.test/run", "z" * 40)
        self.assertEqual(finished["status"], "incomplete")
        old_attempt = report()
        old_attempt["workflow"]["attempt"] = 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.json"
            path.write_text(json.dumps(old_attempt))
            finished = qualification.finish(path, True, "success", "success", "skipped", "skipped",
                                            17, 2, "https://example.test/run", "a" * 40)
        self.assertEqual(finished["status"], "incomplete")
        self.assertIn("current-attempt", finished["reason"])
        missing_binary = report()
        missing_binary["gateway"]["binary_sha256"] = None
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.json"
            path.write_text(json.dumps(missing_binary))
            finished = qualification.finish(path, True, "success", "success", "skipped", "skipped",
                                            17, 2, "https://example.test/run", "a" * 40)
        self.assertEqual(finished["status"], "incomplete")
        self.assertIn("gateway binary hash", finished["reason"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.json"
            path.write_text(json.dumps(report()))
            post_test_failure = qualification.finish(path, True, "success", "failure", "skipped", "skipped",
                                                     17, 2, "https://example.test/run", "a" * 40)
            not_requested = qualification.finish(path, False, "success", "success", "skipped", "skipped",
                                                 17, 2, "https://example.test/run", "a" * 40)
        self.assertEqual(post_test_failure["status"], "incomplete")
        self.assertEqual(not_requested["status"], "not_requested")

    def test_optional_acceptance_scenarios_keep_provenance_and_status(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "acceptance.json"
            path.write_text(json.dumps({"run_id": 17, "attempt": 2,
                                        "checkout_sha": "a" * 40,
                                        "cases": [{"id": "codex_native", "status": "success"},
                                                  {"id": "codex_translated", "status": "failure"}]}))
            result = qualification.acceptance(path, "failure", 17, 2, "a" * 40, "Codex")
            self.assertEqual([case["status"] for case in result["cases"]], ["success", "failure"])
            wrong_attempt = qualification.acceptance(path, "success", 17, 3, "a" * 40, "Codex")
            self.assertEqual(wrong_attempt["status"], "unreported")

    def test_acceptance_reports_the_vllm_image_the_lane_served(self):
        backend = {"image_tag": "ghcr.io/praxis-proxy/vllm-gpu:Qwen3-8B", "local_image_id": "sha256:abc",
                   "registry_digest": None, "image_source": "runner", "model": "Qwen/Qwen3-8B"}
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw.json"
            raw.write_text(json.dumps(report()))
            codex_raw = Path(directory) / "codex-acceptance.json"
            codex_raw.write_text(json.dumps({"run_id": 17, "attempt": 2, "checkout_sha": "a" * 40,
                                             "cases": [{"id": "codex_native", "status": "success"}],
                                             "backend": backend}))
            finished = qualification.finish(raw, True, "success", "success", "skipped", "success",
                                            17, 2, "https://example.test/run", "a" * 40, codex_raw=codex_raw)
        self.assertEqual(finished["suites"]["codex_acceptance"]["backend"], backend)
        self.assertIn("Codex Acceptance: success (1/1 scenarios succeeded); vLLM image `sha256:abc` (runner).",
                      qualification.render(finished))
        # A lane that recorded no image renders as before.
        self.assertNotIn("backend", finished["suites"]["claude_acceptance"])

    def test_acceptance_only_dispatch_reports_client_outcome_and_image(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "codex.json"
            raw.write_text(json.dumps({"run_id": 17, "attempt": 2, "checkout_sha": "a" * 40,
                                       "cases": [{"id": "codex_native", "status": "failure"}],
                                       "backend": {"local_image_id": "sha256:abc", "image_source": "registry",
                                                   "registry_digest": "sha256:def"}}))
            finished = qualification.finish(None, False, "success", "skipped", "skipped", "failure",
                                            17, 2, "https://example.test/run", "a" * 40, codex_raw=raw)
        for detailed in (False, True):
            rendered = qualification.render(finished, detailed=detailed)
            self.assertIn("Full Responses GPU suite was not requested", rendered)
            self.assertIn("Codex Acceptance: failure (0/1 scenarios succeeded); "
                          "vLLM image `sha256:abc` (registry, digest `sha256:def`).", rendered)
            self.assertNotIn("Claude Acceptance:", rendered)
            self.assertNotIn("Native Responses:", rendered)

    def test_codex_provenance_is_separate_from_full_suite_and_requires_current_run(self):
        provenance = {
            "codex_version": "0.170.0",
            "backend": {
                "model": "openai/gpt-oss-120b", "served_model_name": "gpt-oss-120b",
                "vllm_image": "vllm-openai@sha256:" + "b" * 64,
                "tool_call_parser": "openai", "reasoning_parser": "openai_gptoss",
                "tensor_parallel_size": 1, "max_model_len": 32768,
            },
            "runner": {"instance_type": "p5.4xlarge"},
            "filter_chains": {"codex_native": ["ai_operation", "openai_client_tool_compat"]},
            "candidate": True,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "codex-acceptance.json"
            path.write_text(json.dumps({
                "run_id": 17, "attempt": 2, "checkout_sha": "a" * 40,
                "cases": [{"id": "codex_native", "status": "success"}],
                "provenance": provenance,
            }))
            finished = qualification.finish(None, False, "success", "skipped", "skipped", "success",
                                            17, 2, "https://example.test/run", "a" * 40, codex_raw=path)
            self.assertEqual(finished["status"], "not_requested")
            self.assertEqual(finished["suites"]["codex_acceptance"]["provenance"], provenance)
            for run_id, attempt, sha in ((18, 2, "a" * 40), (17, 3, "a" * 40), (17, 2, "c" * 40)):
                stale = qualification.acceptance(path, "success", run_id, attempt, sha, "Codex")
                self.assertEqual(stale["status"], "unreported")
                self.assertNotIn("provenance", stale)

    def test_pi_acceptance_is_reported_beside_the_other_clients(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw.json"
            raw.write_text(json.dumps(report()))
            pi_raw = Path(directory) / "pi-acceptance.json"
            pi_raw.write_text(json.dumps({"run_id": 17, "attempt": 2, "checkout_sha": "a" * 40,
                                          "cases": [{"id": "pi_text", "status": "success"},
                                                    {"id": "pi_tool_call", "status": "failure"}]}))
            finished = qualification.finish(raw, True, "success", "success", "skipped", "skipped",
                                            17, 2, "https://example.test/run", "a" * 40,
                                            pi_result="failure", pi_raw=pi_raw)
            omitted = qualification.finish(raw, True, "success", "success", "skipped", "skipped",
                                           17, 2, "https://example.test/run", "a" * 40)
        suite = finished["suites"]["pi_acceptance"]
        self.assertEqual(suite["status"], "failure")
        self.assertEqual([case["id"] for case in suite["cases"]], ["pi_text", "pi_tool_call"])
        rendered = qualification.render(finished, detailed=True)
        self.assertIn("Pi Acceptance: failure (1/2 scenarios succeeded).", rendered)
        self.assertIn("- `pi_tool_call`: failure", rendered)
        # A dispatch that predates the pi lane still produces a report.
        self.assertEqual(omitted["suites"]["pi_acceptance"]["status"], "skipped")

    def test_latest_gpu_attempt_does_not_fall_back_to_old_green(self):
        runs = [{"id": 10, "status": "completed"}, {"id": 12, "status": "completed"},
                {"id": 13, "status": "completed"}]
        jobs = {10: [{"name": "Run complete live vLLM Responses suite (GPU)", "conclusion": "success"}],
                12: [{"name": "Start ephemeral EC2 GPU runner", "conclusion": "failure"}],
                13: [{"name": "Run complete live vLLM Responses suite (GPU)", "conclusion": "skipped"}]}
        self.assertEqual(qualification.choose_run(runs, jobs)["id"], 12)

    def test_pi_only_acceptance_run_does_not_hide_older_responses_run(self):
        runs = [{"id": 20, "status": "completed"}, {"id": 21, "status": "completed"}]
        acceptance_skipped = [{"name": name, "conclusion": "skipped"} for name in (
            "Claude Code and Anthropic SDK acceptance on real vLLM (GPU)",
            "Codex acceptance on real vLLM (GPU)",
            "OpenCode acceptance on real vLLM (GPU)")]
        jobs = {20: [{"name": "Start ephemeral EC2 GPU runner", "conclusion": "success"},
                     {"name": "Run complete live vLLM Responses suite (GPU)", "conclusion": "success"}],
                21: [{"name": "Start ephemeral EC2 GPU runner", "conclusion": "success"},
                     {"name": "Run complete live vLLM Responses suite (GPU)", "conclusion": "skipped"},
                     *acceptance_skipped,
                     {"name": "pi acceptance on real vLLM (GPU)", "conclusion": "success"}]}
        self.assertEqual(qualification.choose_run(runs, jobs)["id"], 20)

    def test_exact_run_attempt_checkout_and_profile_required(self):
        source = report()
        run = {"id": 17, "run_attempt": 2, "head_sha": "a" * 40}
        self.assertIsNone(qualification.verify(source, run, "a" * 40))
        for mutation in (
            {"profile": "simulator"},
            {"gateway": {"checkout_sha": "z" * 40}},
            {"workflow": {"run_id": 17, "attempt": 1}},
            {"suites": {"native_responses": {"status": "passed", "selected": []}}},
        ):
            altered = {**source, **mutation}
            self.assertIsNotNone(qualification.verify(altered, run, "a" * 40))

        mislabeled = report()
        mislabeled["suites"]["native_responses"]["selected"][0]["profile"] = "translation"
        self.assertIn("native", qualification.verify(mislabeled, run, "a" * 40))
        native_skipped = report()
        native_skipped["suites"]["native_responses"]["status"] = "skipped"
        native_skipped["suites"]["native_responses"]["selected"][0]["outcome"] = "skipped"
        self.assertIn("native", qualification.verify(native_skipped, run, "a" * 40))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.json"
            path.write_text(json.dumps(native_skipped))
            finished = qualification.finish(path, True, "success", "success", "skipped", "skipped",
                                            17, 2, "https://example.test/run", "a" * 40)
        self.assertEqual(finished["status"], "incomplete")

    def test_missing_evidence_and_notes_idempotency(self):
        missing = qualification.unavailable("a" * 40, "artifact expired")
        section = qualification.render(missing)
        self.assertIn("unavailable for this release commit", section)
        self.assertNotIn("Native Responses:", section)
        first = qualification.compose_notes("## Changelog\n\n- change\n", section)
        second = qualification.compose_notes(first, section)
        self.assertEqual(first, second)
        self.assertEqual(second.count(qualification.START), 1)
        self.assertIn("- change", second)

    def test_reviewable_release_note_fixture(self):
        fixture = Path(__file__).with_name("release-notes.fixture.md").read_text()
        notes = qualification.compose_notes("## Changelog\n\n- Example change\n", qualification.render(report()))
        self.assertEqual(notes, fixture)
        self.assertIn("OpenAI Python `2.9.0`", notes)
        self.assertIn("Credentialed Tools: skipped", notes)

    def test_backend_image_provenance_is_reported_only_when_recorded(self):
        # The suite reuses the published GPU image when it matches the checkout
        # and builds otherwise, so the note has to say which happened -- and a
        # report captured without the provenance must not claim either.
        pulled = report()
        pulled["backend"].update(
            {"image_source": "registry",
             "registry_digest": "ghcr.io/praxis-proxy/vllm-gpu@sha256:" + "e" * 64})
        self.assertIn("(registry, digest `ghcr.io/praxis-proxy/vllm-gpu@sha256:"
                      + "e" * 64 + "`)", qualification.render(pulled))

        built = report()
        built["backend"].update({"image_source": "local-build", "registry_digest": None})
        rendered = qualification.render(built)
        self.assertIn("(local-build)", rendered)
        self.assertNotIn("digest", rendered)

        self.assertNotIn("local-build", qualification.render(report()))

    def test_qualification_plugin_merges_lanes_and_fails_on_corrupt_results(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "qualification.json"
            session = SimpleNamespace(
                config=SimpleNamespace(_openai_sdk_version="2.9.0", _openai_sdk_lane="2.x")
            )
            with mock.patch.dict("os.environ", {"PRAXIS_QUALIFICATION_RESULTS": str(destination)}):
                plugin.pytest_sessionfinish(session, 0)
                data_lane1 = json.loads(destination.read_text(encoding="utf-8"))
                self.assertEqual(data_lane1["dependencies"]["openai"], "2.9.0")
                self.assertEqual(data_lane1["dependencies"]["openai_2.x"], "2.9.0")

                session_lane2 = SimpleNamespace(
                    config=SimpleNamespace(_openai_sdk_version="3.0.0", _openai_sdk_lane="3.x")
                )
                plugin.pytest_sessionfinish(session_lane2, 0)
                data_lane2 = json.loads(destination.read_text(encoding="utf-8"))
                self.assertEqual(data_lane2["dependencies"]["openai"], "2.9.0, 3.0.0")
                self.assertEqual(data_lane2["dependencies"]["openai_2.x"], "2.9.0")
                self.assertEqual(data_lane2["dependencies"]["openai_3.x"], "3.0.0")

                destination.write_text("invalid json {")
                with self.assertRaises(RuntimeError):
                    plugin.pytest_sessionfinish(session, 0)

    def test_qualification_plugin_merges_prerelease_and_release_versions(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "qualification.json"
            rc_session = SimpleNamespace(
                config=SimpleNamespace(_openai_sdk_version="3.0.0rc1", _openai_sdk_lane="3.x")
            )
            rel_session = SimpleNamespace(
                config=SimpleNamespace(_openai_sdk_version="3.0.0", _openai_sdk_lane="3.x")
            )
            with mock.patch.dict("os.environ", {"PRAXIS_QUALIFICATION_RESULTS": str(destination)}):
                plugin.pytest_sessionfinish(rc_session, 0)
                plugin.pytest_sessionfinish(rel_session, 0)
                data = json.loads(destination.read_text(encoding="utf-8"))
                self.assertEqual(data["dependencies"]["openai"], "3.0.0rc1, 3.0.0")


if __name__ == "__main__":
    unittest.main()
