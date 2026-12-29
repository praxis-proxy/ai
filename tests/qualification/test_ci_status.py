# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = (ROOT / ".github/workflows/ci-status.yaml").read_text()
SCRIPT = "\n".join(
    line.removeprefix("            ")
    for line in WORKFLOW.split("          script: |\n", 1)[1].splitlines()
)
HARNESS = r"""
const vm = require('node:vm');
const input = JSON.parse(process.argv[1]);
const lines = [];
const failures = [];
let timers = 0;
const context = {
  payload: {pull_request: {head: {sha: 'same-sha'}}},
  sha: 'same-sha',
  repo: {owner: 'example', repo: 'example'},
  eventName: input.eventName,
};
const core = {
  info: value => lines.push(value),
  warning: value => lines.push(value),
  setFailed: value => failures.push(value),
};
const github = {
  rest: {
    checks: {listForRef: 'checks'},
    actions: {listWorkflowRunsForRepo: 'workflow-runs'},
  },
  paginate: async (endpoint, parameters) => {
    if ((parameters.ref || parameters.head_sha) !== 'same-sha') {
      throw new Error('unexpected SHA');
    }
    return endpoint === 'checks' ? input.checkRuns : input.workflowRuns;
  },
};
const setTimeout = callback => {
  if (++timers > 1) throw new Error('stop after first poll');
  callback();
};
(async () => {
  try {
    await vm.runInNewContext(`(async () => {\n${input.script}\n})()`, {
      context, core, github, setTimeout,
    });
  } catch (error) {
    if (error.message !== 'stop after first poll') throw error;
  }
  process.stdout.write(JSON.stringify({lines, failures}));
})().catch(error => {
  process.stderr.write(error.stack);
  process.exitCode = 1;
});
"""


def run(
    name,
    workflow_id,
    suite_id,
    created_at,
    event="pull_request",
    *,
    run_id,
    conclusion="success",
):
    return {
        "id": run_id,
        "name": name,
        "workflow_id": workflow_id,
        "event": event,
        "check_suite_id": suite_id,
        "created_at": created_at,
        "status": "in_progress" if conclusion is None else "completed",
        "conclusion": conclusion,
    }


def check(name, suite_id, conclusion, started_at):
    return {
        "name": name,
        "check_suite": {"id": suite_id},
        "conclusion": conclusion,
        "status": "in_progress" if conclusion is None else "completed",
        "started_at": started_at,
        "app": {"slug": "github-actions"},
    }


class CiStatusTest(unittest.TestCase):
    old_time = "2026-12-30T10:00:00Z"
    new_time = "2026-12-30T10:01:00Z"
    old_tests = run("Tests", 100, 10, old_time, run_id=1000, conclusion="cancelled")
    new_tests = run("Tests", 100, 11, new_time, run_id=1001)

    def evaluate(self, check_runs, workflow_runs, event_name="pull_request"):
        result = subprocess.run(
            [
                "node",
                "-e",
                HARNESS,
                json.dumps(
                    {
                        "script": SCRIPT,
                        "checkRuns": check_runs,
                        "workflowRuns": workflow_runs,
                        "eventName": event_name,
                    }
                ),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(result.stdout)

    def test_replacement_matrix_clears_cancelled_pre_expansion_check(self):
        for old_name, new_name in [
            ("store-features-clippy", "store-features-clippy (store)"),
            ("future-matrix", "Custom child name"),
        ]:
            with self.subTest(old_name=old_name):
                result = self.evaluate(
                    [
                        check(old_name, 10, "cancelled", self.old_time),
                        check("test-apis", 10, "cancelled", self.old_time),
                        check(new_name, 11, "success", self.new_time),
                        check("test-apis", 11, "success", self.new_time),
                    ],
                    [self.new_tests, self.old_tests],
                )

                self.assertIn(
                    f"Ignoring cancelled check from superseded workflow run: {old_name}",
                    result["lines"],
                )
                self.assertIn("All 3 CI results passed.", result["lines"])
                self.assertEqual([], result["failures"])

    def test_replacement_workflow_blocks_until_success(self):
        for event in ["pull_request", "merge_group"]:
            for status, conclusion in [
                ("queued", None),
                ("in_progress", None),
                ("completed", None),
                ("completed", "failure"),
                ("completed", "cancelled"),
                ("completed", "success"),
            ]:
                with self.subTest(event=event, status=status, conclusion=conclusion):
                    result = self.evaluate(
                        [
                            check("store-features-clippy", 10, "cancelled", self.old_time),
                            check("test-apis", 10, "success", self.old_time),
                        ],
                        [
                            {**self.old_tests, "event": event},
                            {
                                **self.new_tests,
                                "event": event,
                                "status": status,
                                "conclusion": conclusion,
                            },
                        ],
                        event_name=event,
                    )

                    self.assertIn(
                        "Ignoring cancelled check from superseded workflow run: store-features-clippy",
                        result["lines"],
                    )
                    if conclusion == "success":
                        self.assertIn("All 2 CI results passed.", result["lines"])
                        self.assertEqual([], result["failures"])
                    else:
                        self.assertFalse(
                            any(line.startswith("All ") for line in result["lines"])
                        )
                        if event == "merge_group" and conclusion:
                            self.assertEqual(
                                [f"1 check(s) failed in the merge queue — Tests: {conclusion}"],
                                result["failures"],
                            )
                        else:
                            self.assertEqual([], result["failures"])
                            expected = (
                                f"Tests concluded with: {conclusion} — waiting for re-run"
                                if conclusion
                                else "Waiting 30s for pending checks..."
                            )
                            self.assertIn(expected, result["lines"])

    def test_label_run_does_not_replace_cancelled_full_fips_run(self):
        result = self.evaluate(
            [
                check("ubi-image", 20, "cancelled", self.old_time),
                check("ubi-image (FIPS host request)", 21, "success", self.new_time),
                check("fips-host", 21, "skipped", self.new_time),
            ],
            [
                run("FIPS", 200, 21, self.new_time, run_id=2001),
                run("FIPS", 200, 20, self.old_time, run_id=2000, conclusion="cancelled"),
            ],
        )

        self.assertNotIn(
            "Ignoring cancelled check from superseded workflow run: ubi-image",
            result["lines"],
        )
        self.assertIn(
            "ubi-image concluded with: cancelled — waiting for re-run",
            result["lines"],
        )

    def test_cancelled_check_in_newest_run_still_blocks(self):
        result = self.evaluate(
            [
                check("test-apis", 10, "cancelled", self.old_time),
                check("store-features-clippy", 10, "cancelled", self.old_time),
                check("test-apis", 11, "success", self.new_time),
                check("store-features-clippy (store)", 11, "cancelled", self.new_time),
            ],
            [{**self.new_tests, "conclusion": "cancelled"}, self.old_tests],
        )

        self.assertIn(
            "store-features-clippy (store) concluded with: cancelled — waiting for re-run",
            result["lines"],
        )

    def test_failure_in_superseded_run_remains_blocking(self):
        result = self.evaluate(
            [
                check("store-features-clippy", 10, "failure", self.old_time),
                check("store-features-clippy (store)", 11, "success", self.new_time),
            ],
            [self.new_tests, self.old_tests],
        )

        self.assertIn(
            "store-features-clippy concluded with: failure — waiting for re-run",
            result["lines"],
        )

    def test_merge_group_fails_before_pending_checks_finish(self):
        result = self.evaluate(
            [
                check("test-apis", 11, "failure", self.new_time),
                check("test-filters", 11, None, self.new_time),
            ],
            [
                {
                    **self.new_tests,
                    "event": "merge_group",
                    "status": "in_progress",
                    "conclusion": None,
                },
            ],
            event_name="merge_group",
        )

        self.assertEqual(
            ["1 check(s) failed in the merge queue — test-apis: failure"],
            result["failures"],
        )
