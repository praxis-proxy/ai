#!/usr/bin/env python3
"""Capture and publish exact-commit vLLM Responses gateway evidence.

No third-party dependencies: this runs on both the GPU AMI and hosted runners.
The report describes the locally built gateway binary and model-baked image,
never the separately published release container.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone

VERSION = 3
PROFILE = "responses-gateway-live-vllm-gpu"
ARTIFACT = "vllm-qualification"
# Keep the existing note delimiters so release reruns replace earlier sections.
START = "<!-- praxis:native-vllm-qualification:start -->"
END = "<!-- praxis:native-vllm-qualification:end -->"
OUTCOMES = ("passed", "failed", "skipped", "xfailed", "xpassed", "unexecuted")
LIMITATIONS = [
    {"text": "Selected text and tool behavior over native Responses and Responses-to-Chat HTTP/SSE paths; no complete OpenAI API conformance claim.", "url": None},
    {"text": "Streamed Conversation append remains outside the supported contract.", "url": "https://github.com/praxis-proxy/ai/issues/410"},
    {"text": "Background, WebSockets, and multimodal models are excluded.", "url": None},
    {"text": "Credentialed provider tests and optional client acceptance are separate evidence.", "url": None},
]


def now():
    return datetime.now(timezone.utc).isoformat()


def command(*argv):
    try:
        return subprocess.check_output(argv, text=True, stderr=subprocess.DEVNULL, timeout=30).strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def file_hash(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def read_json(path):
    if not path:
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def locked_version(name):
    # The GPU runner's system Python is 3.9, so tomllib is not available.
    try:
        lock = Path("Cargo.lock").read_text(encoding="utf-8")
    except OSError:
        return None
    pattern = r'\[\[package\]\]\s+name = "' + re.escape(name) + r'"\s+version = "([^"]+)"'
    match = re.search(pattern, lock)
    return match.group(1) if match else None


def model_revision(runtime, model):
    if not model:
        return None
    # huggingface_hub's local-dir download metadata records the resolved commit
    # per file. Only report it when all available files agree on one SHA.
    code = (
        "from pathlib import Path; import re,sys; "
        "root=Path('/opt/vllm/models')/sys.argv[1]/'.cache/huggingface/download'; "
        "values={p.read_text(errors='replace').splitlines()[0] for p in root.rglob('*.metadata') if p.is_file()}; "
        "commits={v for v in values if re.fullmatch('[0-9a-f]{40}',v)}; "
        "print(next(iter(commits)) if len(commits)==1 and len(values)==1 else '')"
    )
    return command(runtime, "exec", "vllm", "python3", "-c", code, model) or None


def suite(name, path, profile=None):
    result = read_json(path)
    if not result:
        return {"name": name, "status": "unexecuted", "reason": "pytest result file missing", "selected": [], "deselected": [], "dependencies": {}}
    all_cases = result.get("selected", [])
    cases = [case for case in all_cases if case.get("profile", "unclassified") == profile] if profile else all_cases
    deselected = result.get("deselected", [])
    if profile:
        deselected = [case for case in deselected if case.get("profile", "unclassified") == profile]
    totals = {outcome: sum(case.get("outcome") == outcome for case in cases) for outcome in OUTCOMES}
    executed = sum(totals[key] for key in OUTCOMES if key != "unexecuted")
    # A pytest exit of 1 from a failed case in another profile does not make
    # this profile incomplete. Other nonzero exits still mean the run broke.
    process_completed = result.get("exit_code") == 0 or (
        result.get("exit_code") == 1
        and any(case.get("outcome") in ("failed", "xpassed") for case in all_cases)
    )
    if not executed:
        status, reason = "incomplete", "zero selected cases executed"
    elif totals["failed"]:
        status, reason = "failed", "selected tests failed"
    elif totals["xpassed"]:
        status, reason = "needs_review", "unexpected passes need contract review"
    elif totals["unexecuted"] or not process_completed:
        status, reason = "incomplete", "test process did not complete cleanly"
    elif totals["skipped"] == executed:
        status, reason = "skipped", "all selected cases skipped; no provider proof"
    elif not totals["passed"]:
        status, reason = "incomplete", "no selected case passed"
    else:
        status, reason = "passed", "selected cases completed"
    return {"name": name, "status": status, "reason": reason, "selected": cases,
            "deselected": deselected, "totals": totals,
            "exit_code": result.get("exit_code"), "dependencies": result.get("dependencies", {}),
            "started_at": result.get("started_at"), "finished_at": result.get("finished_at")}


def image_inspect(runtime, image, template):
    if not image:
        return None
    value = command(runtime, "image", "inspect", image, f"--format={template}")
    # podman renders a missing value as "<no value>" where docker renders "".
    return value or None if value != "<no value>" else None


def image_label(runtime, image, key):
    return image_inspect(runtime, image, '{{index .Config.Labels "%s"}}' % key)


def capture(args):
    runtime = os.environ.get("CONTAINER_RUNTIME", "docker")
    image = os.environ.get("VLLM_BUILT_GPU_IMAGE")
    model = os.environ.get("VLLM_GPU_MODEL")
    run_id = os.environ.get("GITHUB_RUN_ID")
    repo = os.environ.get("GITHUB_REPOSITORY")
    config = "examples/configs/openai/responses/full-flow-agentic.yaml"
    native = suite("native_responses", args.responses, "native")
    translation = suite("translation", args.responses, "translation")
    supporting = suite("supporting", args.responses, "supporting")
    unclassified = suite("unclassified", args.responses, "unclassified")
    if not unclassified["selected"]:
        unclassified["status"] = "empty"
        unclassified["reason"] = "all selected cases attributed"
    credentialed = suite("credentialed_tools", args.credentialed)
    groups = (("native Responses", native), ("translation", translation),
              ("supporting", supporting), ("credentialed tools", credentialed))
    status, reason = "passed", "native and translation cases completed"
    if args.setup != "passed":
        status, reason = "incomplete", "GPU setup failed before qualification completed"
    else:
        problem = next(((label, group) for severity in ("failed", "needs_review")
                        for label, group in groups if group["status"] == severity), None)
        if problem:
            label, group = problem
            status, reason = group["status"], f"{label}: {group['reason']}"
        else:
            if unclassified["selected"]:
                status, reason = "incomplete", "selected cases lack a known gateway profile"
            else:
                for label, group in groups:
                    allowed = ("passed", "skipped") if label in ("supporting", "credentialed tools") else ("passed",)
                    if label == "supporting" and not group["selected"]:
                        continue
                    if group["status"] not in allowed:
                        status, reason = "incomplete", f"{label}: {group['reason']}"
                        break
    gpu = command("nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total", "--format=csv,noheader")
    image_id = image_inspect(runtime, image, "{{.Id}}")
    # Read the backend's provenance off the image itself rather than off the
    # working tree. The suite reuses the build vllm-gpu-container.yaml published
    # whenever it matches this checkout, so "what the image was built from" is
    # the honest claim; hashing the checked-out Containerfile would describe a
    # build that may never have happened on this runner. The registry digest
    # comes from resolve-vllm-gpu-image, which reports one only when it reused
    # the pulled image. The image's own RepoDigests cannot decide this: podman
    # records a manifest digest for a local build too, which would label a
    # build that was never pushed as a registry pull.
    registry_digest = os.environ.get("VLLM_GPU_IMAGE_DIGEST") or None
    containerfile_sha256 = (image_label(runtime, image, "praxis.vllm.containerfile-sha256")
                            or file_hash("vllm/Containerfile"))
    base_image = image_label(runtime, image, "praxis.vllm.base-image")
    resolved_revision = model_revision(runtime, model)
    report = {
        "schema_version": VERSION,
        "profile": PROFILE,
        "requested": True,
        "created_at": now(),
        "workflow": {"run_id": int(run_id) if run_id else None,
                     "attempt": int(os.environ.get("GITHUB_RUN_ATTEMPT", "1")),
                     "url": f"https://github.com/{repo}/actions/runs/{run_id}" if repo and run_id else None,
                     "event": os.environ.get("GITHUB_EVENT_NAME")},
        "gateway": {"checkout_sha": command("git", "rev-parse", "HEAD"),
                    "binary": "target/debug/praxis-ai",
                    "binary_sha256": file_hash("target/debug/praxis-ai"),
                    "build_profile": "cargo build -p praxis-ai-proxy --features full,openai-all,store-postgres (debug)",
                    "praxis_version": locked_version("praxis-proxy"),
                    "praxis_filter_version": locked_version("praxis-proxy-filter")},
        # The runtime image provides python3, not an unversioned python alias.
        "backend": {"mode": "real-vllm-gpu", "version": command(runtime, "exec", "vllm", "python3", "-c", "import vllm; print(vllm.__version__)"),
                    "image_tag": image, "local_image_id": image_id,
                    "registry_digest": registry_digest,
                    "image_source": "registry" if registry_digest else "local-build",
                    "built_from_commit": image_label(runtime, image, "org.opencontainers.image.revision"),
                    "containerfile_sha256": containerfile_sha256,
                    "base_image": base_image,
                    "base_image_id": image_inspect(runtime, base_image, "{{.Id}}")},
        "model": {"identifier": model, "resolved_revision": resolved_revision,
                  "revision_note": None if resolved_revision else "HF snapshot revision unavailable from local build metadata"},
        "configuration": {"reference_path": config, "sha256": file_hash(config),
                          "additional_config_sha256": {
                              path: file_hash(path) for path in (
                                  "examples/configs/openai/responses/agentic-loop.yaml",
                                  "examples/configs/openai/responses/irr-terminal-streaming.yaml",
                                  "examples/configs/openai/responses/responses-to-chat-completions.yaml",
                                  "examples/configs/openai/responses/responses-to-chat-completions-reasoning.yaml",
                                  "examples/configs/openai/responses/compact.yaml",
                                  "examples/configs/openai/responses/web-search-chat-completions.yaml",
                                  "examples/configs/openai/responses/client-tool-compat.yaml",
                                  "examples/configs/openai/responses/client-tool-compat-chat-completions.yaml",
                              )},
                          "effective_overrides": {"VLLM_MODEL": model, "VLLM_TEST_BACKEND": "live", "DATABASE_URL": "PostgreSQL (credential redacted)"},
                          "ogx_constraints_sha256": file_hash("tests/integration/ogx-constraints.txt"),
                          "storage_backend": "postgresql"},
        "runner": {"name": os.environ.get("RUNNER_NAME"), "os": os.environ.get("RUNNER_OS"),
                   "architecture": os.environ.get("RUNNER_ARCH"), "gpu": gpu,
                   "instance_type": os.environ.get("GPU_INSTANCE_TYPE")},
        "suites": {"native_responses": native, "translation": translation,
                   "supporting": supporting, "unclassified": unclassified,
                   "credentialed_tools": credentialed,
                   "simulator": {"status": "separate_job", "reason": "separate hosted simulator jobs"}},
        "phases": {"provisioning": "passed", "setup": args.setup,
                   "test_execution": status},
        "status": status,
        "reason": reason,
        "limitations": LIMITATIONS,
        "diagnostics": ["vllm-gpu-responses-raw artifact: pytest output (including focused HTTP/SSE failure assertions), case JSON, and available service logs"],
    }
    write_json(args.output, report)


# Evidence a successful scenario must carry for the release report to count it:
# the renderer's per-harness setup fields, list fields, and a non-empty outcomes
# list. Keep in sync with CODEX and CLAUDE in support_report.py; the
# qualification tests assert the two stay identical.
CODEX_REQUIRED_SETUP_FIELDS = ("client_version", "client_model", "served_model", "checkpoint",
                               "transport", "sandbox", "web_search", "example")
CODEX_REQUIRED_LIST_FIELDS = ("gateway_filters",)
CLAUDE_REQUIRED_SETUP_FIELDS = ("client_version", "client_model", "served_model", "checkpoint",
                                "tool_parser", "reasoning_parser", "permission_mode", "example")
CLAUDE_REQUIRED_LIST_FIELDS = ("gateway_filters",)


def success_evidence_gaps(cases, setup_fields, list_fields):
    """Describe each successful case whose capability evidence is incomplete.

    A successful scenario with missing evidence would pass the lane while its
    report rows render as Unverified, so the capture step fails loudly instead.
    """
    gaps = []
    for case in cases:
        if case.get("status") != "success":
            continue
        evidence = case.get("capabilities")
        if not isinstance(evidence, dict):
            gaps.append("%s: no capability evidence" % case.get("id"))
            continue
        missing = [key for key in setup_fields
                   if not (isinstance(evidence.get(key), str) and evidence[key])]
        for key in list_fields:
            value = evidence.get(key)
            if not (isinstance(value, list) and value
                    and all(isinstance(item, str) and item for item in value)):
                missing.append(key)
        outcomes = evidence.get("outcomes")
        well_formed = (
            isinstance(outcomes, list) and outcomes
            and all(isinstance(pair, list) and len(pair) == 2
                    and all(isinstance(item, str) and item for item in pair) for pair in outcomes)
        )
        if not well_formed:
            missing.append("outcomes")
        if missing:
            gaps.append("%s: missing %s" % (case.get("id"), ", ".join(missing)))
    return gaps


def fail_on_success_evidence_gaps(cases, setup_fields, list_fields):
    gaps = success_evidence_gaps(cases, setup_fields, list_fields)
    if gaps:
        sys.exit("Successful scenarios with incomplete capability evidence: " + "; ".join(gaps))


def capture_codex(output):
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    cases = []
    checkpoint = os.environ.get("CODEX_MODEL") or os.environ.get("VLLM_GPU_MODEL")
    revision = os.environ.get("CODEX_MODEL_REVISION") or model_revision(os.environ.get("CONTAINER_RUNTIME", "docker"), checkpoint)
    for name in ("CODEX_NATIVE", "CODEX_TRANSLATED", "CODEX_COMPACTION", "CODEX_NATIVE_SEARCH", "CODEX_TRANSLATED_SEARCH"):
        case = {"id": name.lower(), "status": os.environ.get(name) or "unexecuted"}
        evidence = read_json(os.environ.get(name + "_EVIDENCE"))
        if isinstance(evidence, dict):
            evidence.update(checkpoint=checkpoint, resolved_revision=revision,
                            served_model=os.environ.get("CODEX_VLLM_MODEL"), image=os.environ.get("VLLM_GPU_IMAGE"),
                            tool_parser=os.environ.get("CODEX_TOOL_CALL_PARSER"),
                            reasoning_parser=os.environ.get("CODEX_REASONING_PARSER"))
            case["capabilities"] = evidence
        cases.append(case)
    write_json(output, {"run_id": int(os.environ["GITHUB_RUN_ID"]),
                        "attempt": int(os.environ["GITHUB_RUN_ATTEMPT"]), "checkout_sha": sha, "cases": cases})
    fail_on_success_evidence_gaps(cases, CODEX_REQUIRED_SETUP_FIELDS, CODEX_REQUIRED_LIST_FIELDS)


CLAUDE_SCENARIOS = ("CLAUDE_NATIVE_EDITS", "CLAUDE_TRANSLATED_EDITS", "CLAUDE_NATIVE_AUTO",
                    "CLAUDE_TRANSLATED_AUTO", "CLAUDE_PLANNING", "CLAUDE_WEB_SEARCH", "CLAUDE_COMPACTION")

# The Anthropic SDK scenarios that join the Claude cases in the same artifact. They
# carry step statuses and pytest selection output, and are not harness-rendered.
ANTHROPIC_SCENARIOS = ("ANTHROPIC_MESSAGES", "ANTHROPIC_STUBBED_WEB_SEARCH", "ANTHROPIC_MCP_CONNECTOR",
                       "ANTHROPIC_CREDENTIALED_WEB_SEARCH", "SELECTED_ANTHROPIC_OPENAI_CHAT")
ANTHROPIC_CASE_FILES = {"anthropic_messages": "anthropic-messages-cases.json",
                        "anthropic_stubbed_web_search": "anthropic-stubbed-web-search-cases.json",
                        "anthropic_mcp_connector": "anthropic-mcp-connector-cases.json",
                        "anthropic_credentialed_web_search": "anthropic-credentialed-web-search-cases.json",
                        "selected_anthropic_openai_chat": "selected-anthropic-openai-chat-cases.json"}


def anthropic_sdk_cases():
    """The Anthropic SDK cases, with pytest selection output where the steps wrote it.

    Runs inside capture_claude so the artifact is written once: a malformed case
    file fails the step before anything reaches disk, rather than leaving a
    seven-case artifact the report would accept at face value.
    """
    runner_temp = os.environ.get("RUNNER_TEMP")
    if not runner_temp:
        sys.exit("RUNNER_TEMP is not set; the Anthropic SDK case files cannot be located")
    cases = [{"id": name.lower(), "status": os.environ.get(name) or "unexecuted"}
             for name in ANTHROPIC_SCENARIOS]
    by_id = {case["id"]: case for case in cases}
    for case_id, filename in ANTHROPIC_CASE_FILES.items():
        path = Path(runner_temp) / filename
        if not path.exists():
            continue
        try:
            by_id[case_id]["pytest"] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            sys.exit("%s: not valid pytest case JSON: %s" % (filename, error))
    return cases


def flag_value(flags, name):
    """The value of a launch option, in either CLI spelling (`--flag value` or
    `--flag=value`), mirroring the pin validation in xtask/src/pins/manifest.rs.

    Returns None when the option is absent, passed more than once, or missing a
    non-empty value. A successful scenario whose evidence is incomplete fails the
    capture step rather than rendering as Unverified.
    """
    values = flags.split()
    matches = []
    for index, token in enumerate(values):
        key, separator, inline = token.partition("=")
        if key == name:
            matches.append((index, inline if separator else None))
    if len(matches) != 1:
        return None
    index, inline = matches[0]
    if inline is not None:
        return inline or None
    if index + 1 >= len(values):
        return None
    value = values[index + 1]
    return value if value and not value.startswith("--") else None


def capture_claude(output):
    """Write Claude Code step statuses, enriching test evidence with the lane's backend."""
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    image = read_json(os.environ.get("CLAUDE_IMAGE_RECORD"))
    image = image if isinstance(image, dict) else {}
    flags = os.environ.get("VLLM_FLAGS") or ""
    claude_cases = []
    for name in CLAUDE_SCENARIOS:
        case = {"id": name.lower(), "status": os.environ.get(name) or "unexecuted"}
        evidence = read_json(os.environ.get(name + "_EVIDENCE"))
        if isinstance(evidence, dict):
            evidence.update(checkpoint=image.get("model"), resolved_revision=image.get("model_revision"),
                            served_model=os.environ.get("VLLM_SERVED_MODEL"), image=image.get("image_tag"),
                            tool_parser=flag_value(flags, "--tool-call-parser"),
                            reasoning_parser=flag_value(flags, "--reasoning-parser"))
            case["capabilities"] = evidence
        claude_cases.append(case)
    cases = claude_cases + anthropic_sdk_cases()
    data = {"run_id": int(os.environ["GITHUB_RUN_ID"]),
            "attempt": int(os.environ["GITHUB_RUN_ATTEMPT"]), "checkout_sha": sha, "cases": cases}
    if image:
        data["backend"] = image
    write_json(output, data)
    fail_on_success_evidence_gaps(claude_cases, CLAUDE_REQUIRED_SETUP_FIELDS, CLAUDE_REQUIRED_LIST_FIELDS)


def acceptance(path, job_result, run_id, attempt, sha, scope):
    raw = read_json(path)
    if (not isinstance(raw, dict) or raw.get("run_id") != run_id
            or raw.get("attempt") != attempt or raw.get("checkout_sha") != sha
            or not isinstance(raw.get("cases"), list)):
        return {"status": "unreported" if job_result == "success" else job_result,
                "job_status": job_result, "scope": scope,
                "reason": "per-scenario result artifact unavailable or provenance mismatch",
                "cases": []}
    result = {"status": job_result, "job_status": job_result, "scope": scope,
              "cases": raw["cases"], "reason": "scenario statuses from individual GitHub steps"}
    # The model-baked vLLM image the lane served, recorded by
    # prepare-vllm-gpu-image. Each lane runs its own container, so this is the
    # lane's backend provenance, not the full suite's.
    if isinstance(raw.get("backend"), dict):
        result["backend"] = raw["backend"]
    if isinstance(raw.get("provenance"), dict):
        result["provenance"] = raw["provenance"]
    return result


def passing_suite_problem(report):
    suites = report.get("suites", {})
    for name, profile in (("native_responses", "native"), ("translation", "translation")):
        group = suites.get(name, {})
        cases = group.get("selected", [])
        if (group.get("status") != "passed" or not cases
                or not any(case.get("outcome") == "passed" for case in cases)
                or any(case.get("profile") != profile
                       or case.get("outcome") not in ("passed", "skipped", "xfailed")
                       for case in cases)):
            return f"passing report lacks executed {profile} cases with valid attribution"
    supporting = suites.get("supporting", {})
    if supporting.get("selected") and (
        supporting.get("status") not in ("passed", "skipped")
        or any(case.get("profile") != "supporting"
               or case.get("outcome") not in ("passed", "skipped", "xfailed")
               for case in supporting["selected"])
    ):
        return "passing report has invalid supporting case results"
    if suites.get("unclassified", {}).get("selected"):
        return "passing report contains unclassified selected cases"
    if suites.get("credentialed_tools", {}).get("status") not in ("passed", "skipped"):
        return "passing report lacks completed credentialed tool results"
    return None


def finish(raw, requested, start_result, suite_result, claude_result, codex_result, run_id, attempt, url, sha,
           claude_raw=None, codex_raw=None, opencode_result="skipped", opencode_raw=None,
           pi_result="skipped", pi_raw=None, acceptance_start_result=None):
    report = read_json(raw) if raw else None
    raw_valid = (isinstance(report, dict) and report.get("schema_version") == VERSION
                 and report.get("profile") == PROFILE
                 and all(isinstance(report.get(key), dict) for key in
                         ("workflow", "gateway", "backend", "model", "configuration", "suites"))
                 and report.get("workflow", {}).get("run_id") == run_id
                 and report.get("workflow", {}).get("attempt") == attempt)
    if not raw_valid:
        report = {"schema_version": VERSION, "profile": PROFILE, "requested": requested,
                  "created_at": now(), "gateway": {"checkout_sha": None}, "backend": {},
                  "model": {}, "configuration": {}, "runner": {}, "suites": {},
                  "limitations": LIMITATIONS, "diagnostics": []}
        report["status"] = "incomplete" if requested else "not_requested"
        report["reason"] = ("GPU provisioning failed or no current-attempt Responses result artifact was produced"
                            if requested else "Responses GPU qualification was not requested")
    report["workflow"] = {"run_id": run_id, "attempt": attempt, "url": url}
    report["requested"] = requested
    report["phases"] = {"provisioning": start_result,
                        "setup": report.get("phases", {}).get("setup", "unknown"),
                        "test_execution": suite_result}
    if acceptance_start_result is not None:
        report["phases"]["acceptance_provisioning"] = acceptance_start_result
    report["suites"]["claude_acceptance"] = acceptance(
        claude_raw, claude_result, run_id, attempt, sha,
        "native Messages, translated Chat, selected-provider OpenAI-chat translation, "
        "Anthropic SDK and optional tools")
    report["suites"]["codex_acceptance"] = acceptance(
        codex_raw, codex_result, run_id, attempt, sha,
        "native Responses and translated Chat")
    report["suites"]["opencode_acceptance"] = acceptance(
        opencode_raw, opencode_result, run_id, attempt, sha,
        "native Chat Completions text turn and tool-call round trip, pinned 1.x and 2.x clients")
    report["suites"]["pi_acceptance"] = acceptance(
        pi_raw, pi_result, run_id, attempt, sha,
        "native Chat Completions text turn and tool-call round trip, pinned pi client")
    if not requested:
        report["status"], report["reason"] = "not_requested", "Responses GPU qualification was not requested"
    elif suite_result != "success" and report["status"] == "passed":
        report["status"] = "incomplete"
        report["reason"] = f"selected cases passed but GPU suite job concluded {suite_result}"
    if requested and report["status"] == "passed":
        problem = passing_suite_problem(report)
        if problem:
            report["status"], report["reason"] = "incomplete", problem
    if requested and report["status"] == "passed" and not report.get("gateway", {}).get("checkout_sha"):
        report["status"], report["reason"] = "incomplete", "actual checkout SHA unavailable"
    if requested and report.get("gateway", {}).get("checkout_sha") and report["gateway"]["checkout_sha"] != sha:
        report["status"], report["reason"] = "incomplete", "actual checkout SHA differs from workflow SHA"
    if requested and report["status"] == "passed":
        required = {
            "gateway binary hash": report.get("gateway", {}).get("binary_sha256"),
            "Praxis core version": report.get("gateway", {}).get("praxis_version"),
            "vLLM version": report.get("backend", {}).get("version"),
            "local vLLM image ID": report.get("backend", {}).get("local_image_id"),
            "model ID": report.get("model", {}).get("identifier"),
            "reference config hash": report.get("configuration", {}).get("sha256"),
            "OpenAI SDK version": report.get("suites", {}).get("native_responses", {}).get("dependencies", {}).get("openai"),
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            report["status"], report["reason"] = "incomplete", "required provenance unavailable: " + ", ".join(missing)
    report["workflow"]["run_sha"] = sha
    return report


def totals(report, name):
    return report.get("suites", {}).get(name, {}).get("totals", {})


def render(report, detailed=False):
    status = report.get("status", "unavailable")
    lines = [START, "### vLLM Responses gateway qualification", ""]
    if status == "unavailable":
        lines.append("vLLM Responses gateway qualification: unavailable for this release commit. No usable recent ancestor GPU nightly qualification report was found.")
        lines += ["", f"Reason: {report.get('reason', 'GPU evidence unavailable')}."]
    elif status == "not_requested":
        lines.append("vLLM Responses gateway qualification: Full Responses GPU suite was not requested.")
    else:
        lines.append(f"vLLM Responses gateway qualification: **{status.replace('_', ' ')}**. {report.get('reason', '')}")
    context = report.get("release_context", {})
    if context:
        lines += ["", f"Release commit: `{context['release_sha']}`."]
        if context.get("tested_at"):
            lines.append(f"Latest successful GPU nightly: {context['tested_at']}. This evidence describes the tested checkout below; changes since that checkout have not been GPU validated by this run.")
        for run in context.get("newer_runs", []):
            outcome = run.get("reason") or run.get("conclusion") or run["status"]
            lines.append(f"Newer GPU nightly: [{run['run_id']}]({run.get('url')}) at {run['created_at']}: {outcome}.")
    gateway, backend, model = (report.get(key, {}) for key in ("gateway", "backend", "model"))
    if status not in ("unavailable", "not_requested"):
        # Whether the backend image was pulled from the registry or built on the
        # runner, and its digest when published. Appended only when recorded, so
        # a report captured without the provenance renders exactly as before.
        image = f"local image `{backend.get('local_image_id') or 'unavailable'}`"
        if backend.get("image_source"):
            digest = backend.get("registry_digest")
            image += f" ({backend['image_source']}" + (f", digest `{digest}`" if digest else "") + ")"
        lines += ["", f"Tested checkout: `{gateway.get('checkout_sha') or 'unavailable'}`; locally built gateway binary `{gateway.get('binary_sha256') or 'unavailable'}` (debug/full); Praxis core `{gateway.get('praxis_version') or 'unavailable'}`.",
                  f"Backend: vLLM `{backend.get('version') or 'unavailable'}`, {image}; model `{model.get('identifier') or 'unavailable'}` (revision `{model.get('resolved_revision') or 'unavailable'}`)."]
        config = report.get("configuration", {})
        deps = report.get("suites", {}).get("native_responses", {}).get("dependencies", {})
        lines.append(f"SDK: OpenAI Python `{deps.get('openai') or 'unavailable'}`; config `{config.get('reference_path') or 'unavailable'}` (`{config.get('sha256') or 'unavailable'}`); storage `{config.get('storage_backend') or 'unavailable'}`.")
        for name, label in (("native_responses", "Native Responses"),
                            ("translation", "Responses-to-Chat translation"),
                            ("supporting", "Supporting")):
            group = report.get("suites", {}).get(name, {})
            counts = totals(report, name)
            lines.append(f"{label}: {group.get('status', 'unavailable')}; selected cases: "
                         + ", ".join(f"{key} {counts.get(key, 0)}" for key in OUTCOMES) + ".")
        if report.get("suites", {}).get("unclassified", {}).get("selected"):
            lines.append(f"Unclassified selected cases: {len(report['suites']['unclassified']['selected'])} (profile attribution required).")
    acceptance_start = report.get("phases", {}).get("acceptance_provisioning")
    if detailed and acceptance_start not in (None, "skipped"):
        lines.append(f"Client acceptance runner provisioning: {acceptance_start}.")
    client_suites = ("claude_acceptance", "codex_acceptance", "opencode_acceptance", "pi_acceptance")
    if status == "not_requested":
        # A manual dispatch can run individual clients without the full suite.
        optional_suites = [name for name in client_suites
                           if report.get("suites", {}).get(name, {}).get("status") not in (None, "skipped")]
    elif status == "unavailable":
        optional_suites = ()
    else:
        optional_suites = ("credentialed_tools", *client_suites)
    for name in optional_suites:
        suite_data = report.get("suites", {}).get(name, {})
        cases = suite_data.get("cases", [])
        suffix = f" ({sum(case.get('status') == 'success' for case in cases)}/{len(cases)} scenarios succeeded)" if cases else ""
        served = suite_data.get("backend", {})
        if served.get("local_image_id"):
            digest = served.get("registry_digest")
            suffix += (f"; vLLM image `{served['local_image_id']}` ({served.get('image_source') or 'unknown'}"
                       + (f", digest `{digest}`" if digest else "") + ")")
        lines.append(f"{name.replace('_', ' ').title()}: {suite_data.get('status', 'unavailable')}{suffix}.")
    if report.get("workflow", {}).get("url"):
        lines += ["", f"[Workflow run]({report['workflow']['url']}) and [report/diagnostic artifacts]({report['workflow']['url']}#artifacts)"]
    if detailed:
        lines += ["", "Expected failures document known contract boundaries; unexpected passes require review of the supported contract.",
                  "", "Known limitations:"]
        for limitation in report.get("limitations", []):
            label = limitation["text"]
            lines.append(f"- [{label}]({limitation['url']})" if limitation.get("url") else f"- {label}")
        for suite_name in ("native_responses", "translation", "supporting", "unclassified", "credentialed_tools"):
            suite_data = report.get("suites", {}).get(suite_name, {})
            notable = [case for case in suite_data.get("selected", []) if case.get("outcome") != "passed"]
            if notable:
                lines += ["", f"{suite_name.replace('_', ' ').title()} case reasons (complete list in `qualification.json`):"]
                for case in notable[:20]:
                    reason = (str(case.get("reason", "")).splitlines() or [""])[0][:240]
                    sdk_info = f" [SDK {case['sdk_version']}]" if case.get("sdk_version") else f" [SDK {case['sdk_lane']}]" if case.get("sdk_lane") else ""
                    lines.append(f"- `{case['id']}`{sdk_info}: {case.get('outcome')} | {reason}")
                if len(notable) > 20:
                    lines.append(f"- {len(notable) - 20} further cases in the artifact")
        for suite_name in client_suites:
            cases = report.get("suites", {}).get(suite_name, {}).get("cases", [])
            if cases:
                lines += ["", f"{suite_name.replace('_', ' ').title()} scenarios:"]
                for case in cases:
                    lines.append(f"- `{case['id']}`: {case['status']}")
                    pytest_cases = case.get("pytest", {}).get("selected", [])
                    for item in pytest_cases:
                        if item.get("outcome") != "passed":
                            reason = (str(item.get("reason", "")).splitlines() or [""])[0][:160]
                            lines.append(f"  - `{item['id']}`: {item.get('outcome')} | {reason}")
    else:
        lines += ["", "Limitations: selected text and tool behavior over native Responses and Responses-to-Chat HTTP/SSE paths only; [streamed Conversation append](https://github.com/praxis-proxy/ai/issues/410) and multimodal/background/WebSocket paths are excluded. See the attached `qualification.json` for case reasons and separate client/tool results."]
    lines += [END, ""]
    return "\n".join(lines)


def compose_notes(existing, section, start=START, end=END):
    if start in existing and end in existing:
        return existing[:existing.index(start)] + section.rstrip() + existing[existing.index(end) + len(end):]
    return existing.rstrip() + "\n\n" + section


def unavailable(sha, reason, url=None):
    return {"schema_version": VERSION, "profile": PROFILE, "requested": True,
            "created_at": now(), "status": "unavailable", "reason": reason,
            "gateway": {"checkout_sha": None}, "workflow": {"run_sha": sha, "url": url},
            "backend": {}, "model": {}, "configuration": {}, "suites": {},
            "limitations": LIMITATIONS}


def choose_run(runs, jobs_by_id):
    """Newest completed Responses GPU attempt; never fall back after invalid evidence."""
    for run in sorted(runs, key=lambda item: item["id"], reverse=True):
        if run.get("status") != "completed":
            continue
        jobs = jobs_by_id.get(run["id"], [])
        native = next((job for job in jobs if job.get("name") == "Run complete live vLLM Responses suite (GPU)"), None)
        start = next((job for job in jobs if job.get("name") in (
            "Start ephemeral EC2 GPU Responses suite runner", "Start ephemeral EC2 GPU runner")), None)
        if native and native.get("conclusion") != "skipped":
            return run
        if start and start.get("conclusion") in ("failure", "cancelled", "timed_out", "action_required"):
            return run
        if start and start.get("conclusion") == "success" and native and native.get("conclusion") == "skipped":
            acceptance = [job for job in jobs if job.get("name") in (
                "Claude Code and Anthropic SDK acceptance on real vLLM (GPU)",
                "Codex acceptance on real vLLM (GPU)",
                "OpenCode acceptance on real vLLM (GPU)",
                "pi acceptance on real vLLM (GPU)")]
            if acceptance and all(job.get("conclusion") == "skipped" for job in acceptance):
                return run
    return None


def verify(report, run, sha):
    if not isinstance(report, dict):
        return "report missing or invalid JSON"
    if report.get("schema_version") != VERSION or report.get("profile") != PROFILE:
        return "report version or Responses gateway profile mismatch"
    if not all(isinstance(report.get(key), dict) for key in ("workflow", "gateway", "backend", "model", "configuration", "suites")):
        return "report structure invalid"
    if report.get("workflow", {}).get("run_id") != run["id"] or report.get("workflow", {}).get("attempt") != run["run_attempt"]:
        return "report run or attempt mismatch"
    if report["workflow"].get("run_sha") not in (None, sha):
        return "report workflow SHA mismatch"
    if run.get("head_sha") != sha or report.get("gateway", {}).get("checkout_sha") != sha:
        return "workflow or actual checkout SHA mismatch"
    if not report.get("requested"):
        return "Responses GPU testing was not requested"
    if report.get("status") not in ("passed", "failed", "incomplete", "needs_review", "skipped", "unexecuted"):
        return "report status invalid"
    if report.get("status") == "passed":
        problem = passing_suite_problem(report)
        if problem:
            return problem
        native = report["suites"]["native_responses"]
        if not native.get("dependencies", {}).get("openai"):
            return "passing report lacks OpenAI SDK version"
        for section, field in (("gateway", "binary_sha256"), ("gateway", "praxis_version"),
                               ("backend", "version"), ("backend", "local_image_id"),
                               ("model", "identifier"), ("configuration", "sha256")):
            if not report[section].get(field):
                return f"passing report lacks {section}.{field}"
    return None


def gh_json(endpoint):
    result = command("gh", "api", endpoint)
    try:
        return json.loads(result) if result else None
    except ValueError:
        return None


GPU_REQUIRED_JOBS = (
    "Run complete live vLLM Responses suite (GPU)",
    "Claude Code and Anthropic SDK acceptance on real vLLM (GPU)",
    "Codex acceptance on real vLLM (GPU)",
    "OpenCode acceptance on real vLLM (GPU)",
    "pi acceptance on real vLLM (GPU)",
    "Summarize vLLM Responses gateway GPU qualification",
)


GPU_SHARED_RUNNER_JOBS = (
    "Start ephemeral EC2 GPU runner",
    "Stop ephemeral EC2 GPU runner",
)
GPU_SPLIT_RUNNER_JOBS = (
    "Start ephemeral EC2 GPU Responses suite runner",
    "Stop ephemeral EC2 GPU Responses suite runner",
    "Start ephemeral EC2 GPU acceptance runner",
    "Stop ephemeral EC2 GPU acceptance runner",
)


def required_gpu_jobs_passed(repo, run):
    jobs = gh_json(f"repos/{repo}/actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs?per_page=100")
    if (not isinstance(jobs, dict) or not isinstance(jobs.get("jobs"), list)
            or jobs.get("total_count") != len(jobs["jobs"])):
        return None
    outcomes = {job["name"]: job.get("conclusion") for job in jobs["jobs"]}
    runner_jobs = (GPU_SPLIT_RUNNER_JOBS if any(name in outcomes for name in GPU_SPLIT_RUNNER_JOBS)
                   else GPU_SHARED_RUNNER_JOBS)
    return all(outcomes.get(name) == "success" for name in (*GPU_REQUIRED_JOBS, *runner_jobs))


def release_evidence(args):
    # Keep the original tested SHA throughout the report. Ancestor evidence
    # describes a previous nightly, never an exact-release qualification.
    cutoff = datetime.now(timezone.utc) - timedelta(hours=48)
    report = unavailable(args.sha, "no successful ancestor GPU nightly within 48 hours")
    newer = []
    page = 1
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    while True:
        data = gh_json(
            f"repos/{args.repo}/actions/workflows/vllm-integration.yaml/runs"
            f"?branch=main&event=schedule&per_page=100&page={page}")
        if not isinstance(data, dict) or not isinstance(data.get("workflow_runs"), list):
            report = unavailable(args.sha, "nightly workflow lookup failed")
            break
        runs = sorted(data["workflow_runs"], key=lambda run: run["created_at"], reverse=True)
        stop = False
        for run in runs:
            started = datetime.fromisoformat(run["created_at"].replace("Z", "+00:00"))
            if started < cutoff:
                stop = True
                break
            comparison = gh_json(f"repos/{args.repo}/compare/{run['head_sha']}...{args.sha}")
            if not isinstance(comparison, dict):
                report = unavailable(args.sha, "nightly ancestry lookup failed")
                stop = True
                break
            if comparison.get("status") not in ("ahead", "identical"):
                continue
            observation = {"run_id": run["id"], "url": run.get("html_url"),
                           "created_at": run["created_at"], "sha": run["head_sha"],
                           "status": run["status"], "conclusion": run.get("conclusion")}
            if run["status"] != "completed" or run.get("conclusion") != "success":
                newer.append(observation)
                continue
            jobs_passed = required_gpu_jobs_passed(args.repo, run)
            if jobs_passed is None:
                report = unavailable(args.sha, "nightly jobs lookup failed or incomplete")
                stop = True
                break
            if not jobs_passed:
                observation["reason"] = "required GPU jobs did not all succeed"
                newer.append(observation)
                continue
            download_dir = destination / "download" / str(run["id"])
            try:
                downloaded = subprocess.run(
                    ["gh", "run", "download", str(run["id"]), "--repo", args.repo,
                     "--name", ARTIFACT, "--dir", str(download_dir)],
                    capture_output=True, text=True, check=False, timeout=120)
            except (OSError, subprocess.TimeoutExpired):
                downloaded = None
            raw = read_json(download_dir / "qualification.json") if downloaded and downloaded.returncode == 0 else None
            problem = verify(raw, run, run["head_sha"])
            if problem or raw.get("status") != "passed":
                observation["reason"] = problem or raw.get("reason") or "qualification did not pass"
                newer.append(observation)
                continue
            report = raw
            report["release_context"] = {
                "release_sha": args.sha, "tested_at": run["created_at"],
                "selection": "latest successful ancestor GPU nightly within 48 hours",
                "newer_runs": newer,
            }
            stop = True
            break
        if stop or len(runs) < 100:
            break
        page += 1
    if "release_context" not in report:
        report["release_context"] = {"release_sha": args.sha, "newer_runs": newer}
    write_json(destination / "qualification.json", report)
    (destination / "qualification-section.md").write_text(render(report), encoding="utf-8")


def exact_evidence(args):
    """Select a GPU qualification artifact produced at the release commit.

    Ancestor evidence answers whether the suite passed on related code; only a
    run at the release SHA answers whether this commit was validated. A
    maintainer obtains that run by dispatching vllm-integration.yaml at the
    release tag with run_live_vllm enabled, so this lookup accepts every
    trigger instead of the schedule-only selection ancestor evidence uses.

    Writes nothing when no verified run exists at the release commit, leaving
    the caller free to render the gap as "not validated".
    """
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "qualification.json"
    if output.exists():
        output.unlink()
    data = gh_json(
        f"repos/{args.repo}/actions/workflows/vllm-integration.yaml/runs?per_page=100")
    if not isinstance(data, dict) or not isinstance(data.get("workflow_runs"), list):
        write_json(output, unavailable(args.sha, "vLLM Integration run lookup failed"))
        return
    candidates = sorted(
        (run for run in data["workflow_runs"]
         if run.get("head_sha") == args.sha and run.get("status") == "completed"),
        key=lambda run: run["created_at"], reverse=True)
    for run in candidates:
        if not required_gpu_jobs_passed(args.repo, run):
            continue
        download_dir = destination / "download" / str(run["id"])
        try:
            downloaded = subprocess.run(
                ["gh", "run", "download", str(run["id"]), "--repo", args.repo,
                 "--name", ARTIFACT, "--dir", str(download_dir)],
                capture_output=True, text=True, check=False, timeout=120)
        except (OSError, subprocess.TimeoutExpired):
            downloaded = None
        raw = read_json(download_dir / "qualification.json") if downloaded and downloaded.returncode == 0 else None
        if verify(raw, run, args.sha):
            continue
        raw["release_context"] = {
            "release_sha": args.sha, "tested_at": run["created_at"],
            "selection": "exact release commit", "newer_runs": [],
        }
        write_json(output, raw)
        return


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("--responses", required=True)
    cap.add_argument("--credentialed", required=True)
    cap.add_argument("--setup", choices=("passed", "failed"), required=True)
    cap.add_argument("--output", required=True)
    sub.add_parser("capture-codex").add_argument("--output", required=True)
    sub.add_parser("capture-claude").add_argument("--output", required=True)
    fin = sub.add_parser("finish")
    fin.add_argument("--raw", required=True)
    fin.add_argument("--requested", choices=("true", "false"), required=True)
    fin.add_argument("--acceptance-start-result")
    for field in ("start-result", "suite-result", "claude-result", "codex-result", "run-id", "attempt", "url", "sha", "output", "markdown", "claude-raw", "codex-raw"):
        fin.add_argument("--" + field, required=True)
    # Optional so a dispatch that predates the OpenCode lane still parses.
    fin.add_argument("--opencode-result", default="skipped")
    fin.add_argument("--opencode-raw", default=None)
    # Optional so a dispatch that predates the pi lane still parses.
    fin.add_argument("--pi-result", default="skipped")
    fin.add_argument("--pi-raw", default=None)
    rel = sub.add_parser("release-evidence")
    for field in ("repo", "sha", "output-dir"):
        rel.add_argument("--" + field, required=True)
    exact = sub.add_parser("exact-evidence")
    for field in ("repo", "sha", "output-dir"):
        exact.add_argument("--" + field, required=True)
    notes = sub.add_parser("compose")
    for field in ("existing", "section", "output"):
        notes.add_argument("--" + field, required=True)
    args = parser.parse_args()
    if args.command == "capture":
        capture(args)
    elif args.command == "capture-codex":
        capture_codex(args.output)
    elif args.command == "capture-claude":
        capture_claude(args.output)
    elif args.command == "finish":
        report = finish(args.raw, args.requested == "true", args.start_result, args.suite_result,
                        args.claude_result, args.codex_result, int(args.run_id), int(args.attempt), args.url, args.sha,
                        args.claude_raw, args.codex_raw, args.opencode_result, args.opencode_raw,
                        args.pi_result, args.pi_raw, args.acceptance_start_result)
        write_json(args.output, report)
        Path(args.markdown).write_text(render(report, detailed=True), encoding="utf-8")
    elif args.command == "release-evidence":
        release_evidence(args)
    elif args.command == "exact-evidence":
        exact_evidence(args)
    elif args.command == "compose":
        Path(args.output).write_text(compose_notes(Path(args.existing).read_text(encoding="utf-8"),
                                                  Path(args.section).read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":
    main()
