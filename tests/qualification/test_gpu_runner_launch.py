# SPDX-License-Identifier: Apache-2.0
"""EC2 GPU runner launch config validation and workflow wiring."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github/scripts/ec2_launch_config.py"
spec = importlib.util.spec_from_file_location("ec2_launch_config", SCRIPT)
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)

START_ACTION = (ROOT / ".github/actions/start-ec2-runner/action.yml").read_text()
STOP_ACTION = (ROOT / ".github/actions/stop-ec2-runner/action.yml").read_text()
WORKFLOWS = ROOT / ".github/workflows"


def entry(subnet="subnet-11111111", region="us-east-2", **overrides):
    return {"region": region, "subnetId": subnet, "imageId": "ami-0123456789abcdef0",
            "securityGroupId": "sg-22222222", **overrides}


def aws_error(code, message="details"):
    return 254, f"\nAn error occurred ({code}) when calling the RunInstances operation: {message}\n"


DRY_RUN_OK = aws_error("DryRunOperation", "Request would have succeeded, but DryRun flag is set.")
UNSUPPORTED = aws_error(
    "Unsupported",
    "Your requested instance type (p5.4xlarge) is not supported in your requested "
    "Availability Zone (us-east-2c).",
)


class ParseTest(unittest.TestCase):
    def test_accepts_ordered_multi_region_list_and_removes_duplicates(self):
        entries = [entry("subnet-11111111"), entry("subnet-33333333"),
                   entry("subnet-11111111"),
                   entry("subnet-0123456789abcdef0", region="us-east-1")]
        self.assertEqual(launch.parse(json.dumps(entries)), [entries[0], entries[1], entries[3]])

    def test_accepts_more_than_three_entries(self):
        entries = [entry(f"subnet-{index:08x}") for index in range(6)]
        self.assertEqual(len(launch.parse(json.dumps(entries))), 6)

    def test_rejects_malformed_configs(self):
        cases = {
            "unset": "",
            "whitespace": "  \n",
            "not json": "[{",
            "not a list": json.dumps(entry()),
            "empty list": "[]",
            "not an object": json.dumps(["subnet-11111111"]),
            "missing key": json.dumps([{k: v for k, v in entry().items() if k != "region"}]),
            "extra key": json.dumps([entry(instanceType="g5.xlarge")]),
            "bad region": json.dumps([entry(region="us-east")]),
            "bad subnet": json.dumps([entry(subnet="subnet-abc")]),
            "bad ami": json.dumps([entry(imageId="ami-test")]),
            "bad security group": json.dumps([entry(securityGroupId="sg-test")]),
            "non-string value": json.dumps([entry(region=2)]),
        }
        for name, raw in cases.items():
            with self.subTest(name), self.assertRaises(launch.ConfigError):
                launch.parse(raw)


class DryRunTest(unittest.TestCase):
    def run_with(self, results, instance_type="g5.xlarge"):
        entries = [entry(f"subnet-{index:08x}") for index in range(len(results))]
        calls, logs = [], []

        def runner(item, kind):
            calls.append((item["subnetId"], item["region"], kind))
            return results[len(calls) - 1]

        usable = launch.dry_run(entries, instance_type, runner=runner, log=logs.append)
        return entries, usable, calls, logs

    def test_keeps_entries_that_pass_in_order(self):
        entries, usable, calls, logs = self.run_with([DRY_RUN_OK, DRY_RUN_OK])
        self.assertEqual(usable, entries)
        self.assertEqual([call[2] for call in calls], ["g5.xlarge", "g5.xlarge"])
        self.assertEqual(logs, [])

    def test_runs_each_entry_in_its_own_region(self):
        entries = [entry(), entry("subnet-0123456789abcdef0", region="us-east-1")]
        regions = []
        launch.dry_run(entries, "g5.xlarge",
                       runner=lambda item, _: regions.append(item["region"]) or DRY_RUN_OK,
                       log=lambda _: None)
        self.assertEqual(regions, ["us-east-2", "us-east-1"])

    def test_skips_zone_without_instance_type_with_warning(self):
        entries, usable, _, logs = self.run_with([UNSUPPORTED, DRY_RUN_OK], "p5.4xlarge")
        self.assertEqual(usable, entries[1:])
        self.assertEqual(len(logs), 1)
        self.assertTrue(logs[0].startswith("::warning::"))
        self.assertIn(entries[0]["subnetId"], logs[0])

    def test_fails_when_no_entry_offers_instance_type(self):
        with self.assertRaisesRegex(launch.ConfigError, "No launch config entry offers p5.4xlarge"):
            self.run_with([UNSUPPORTED, UNSUPPORTED], "p5.4xlarge")

    def test_fails_fast_on_configuration_and_permission_errors(self):
        for code in ("UnauthorizedOperation", "InvalidAMIID.NotFound",
                     "InvalidSubnetID.NotFound", "InvalidGroup.NotFound"):
            with self.subTest(code):
                calls = []

                def runner(item, _):
                    calls.append(item)
                    return aws_error(code)

                with self.assertRaisesRegex(launch.ConfigError, re.escape(code)):
                    launch.dry_run([entry(), entry("subnet-33333333")], "g5.xlarge",
                                   runner=runner, log=lambda _: None)
                self.assertEqual(len(calls), 1)

    def test_unsupported_outside_zone_offering_fails(self):
        with self.assertRaises(launch.ConfigError):
            self.run_with([aws_error("Unsupported", "The requested configuration is not supported.")])

    def test_unexpected_success_or_unparsed_output_fails(self):
        for result in ((0, "{}"), (255, "Unable to locate credentials")):
            with self.subTest(result=result), self.assertRaises(launch.ConfigError):
                self.run_with([result])


class MainTest(unittest.TestCase):
    def run_main(self, argv, raw, runner_results=None):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            env = {"GITHUB_OUTPUT": str(output), "LAUNCH_CONFIG": raw}
            results = iter(runner_results or [])
            with mock.patch.dict(os.environ, env), \
                    mock.patch.object(launch, "aws_dry_run", lambda *_: next(results)), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = launch.main(argv)
            return code, output.read_text() if output.exists() else ""

    def test_validate_outputs_first_region(self):
        raw = json.dumps([entry(region="us-east-1", subnet="subnet-0123456789abcdef0"), entry()])
        self.assertEqual(self.run_main(["validate"], raw), (0, "region=us-east-1\n"))

    def test_dry_run_outputs_usable_config_for_pinned_action(self):
        entries = [entry(), entry("subnet-33333333")]
        code, output = self.run_main(["dry-run", "--instance-type", "p5.4xlarge"],
                                     json.dumps(entries), [UNSUPPORTED, DRY_RUN_OK])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.removeprefix("config=")), entries[1:])

    def test_invalid_config_writes_no_output(self):
        self.assertEqual(self.run_main(["validate"], "[]"), (1, ""))
        self.assertEqual(self.run_main(["dry-run", "--instance-type", "g5.xlarge"], ""), (1, ""))


def job_body(workflow, job):
    return re.split(r"\n  [a-z][a-z0-9-]*:\n", workflow.split(f"\n  {job}:\n", 1)[1], maxsplit=1)[0]


class WorkflowWiringTest(unittest.TestCase):
    def gpu_workflows(self):
        found = {path.name: path.read_text() for path in sorted(WORKFLOWS.glob("*.y*ml"))
                 if "./.github/actions/start-ec2-runner" in path.read_text()}
        self.assertEqual(set(found), {"anthropic-vllm-vision.yaml", "vllm-dev-endpoint.yaml",
                                      "vllm-gpu-container.yaml", "vllm-integration.yaml"})
        return found

    def test_start_action_passes_validated_config_and_exposes_region(self):
        self.assertIn("availability-zones-config: ${{ steps.dry-run.outputs.config }}", START_ACTION)
        self.assertIn("value: ${{ steps.start-ec2-runner.outputs.region }}", START_ACTION)
        self.assertIn("aws-region: ${{ steps.config.outputs.region }}", START_ACTION)
        for legacy in ("ami-id:", "subnet-id:", "security-group-id:", "fallback-subnet-ids:"):
            self.assertNotIn(legacy, START_ACTION)
        pin = "machulav/ec2-github-runner@343a1b2ae682e681c3cec9a235d882da17ff04ef # v2.6.1"
        self.assertIn(pin, START_ACTION)
        self.assertIn(pin, STOP_ACTION)
        # The fallback gate relies on the ID being published before the
        # registration wait. The action runs dist/index.js: in start(),
        # setOutput runs before waitForInstanceRunning and
        # waitForRunnerRegistered. Recheck dist/index.js and src/aws.js on
        # pin bumps.

    def test_start_action_applies_a_run_scoped_tag_to_launched_instances(self):
        self.assertIn("run-tag:", START_ACTION)
        self.assertIn("aws-resource-tags:", START_ACTION)
        self.assertIn('"Key":"praxis-gpu-run"', START_ACTION)

    def test_all_gpu_workflows_use_lane_scoped_cleanup(self):
        for name, workflow in self.gpu_workflows().items():
            with self.subTest(workflow=name):
                for legacy in ("AWS_GPU_AMI_ID", "AWS_SUBNET_ID", "US_EAST_2A_SUBNET_ID",
                               "AWS_SECURITY_GROUP_ID", "US_EAST_2_SG_ID",
                               "AWS_GPU_FALLBACK_SUBNET_IDS", "vars.AWS_REGION"):
                    self.assertNotIn(legacy, workflow)
                jobs = {job: job_body(workflow, job)
                        for job in re.findall(r"\n  ([a-z0-9-]+):\n", workflow)}
                starts = {job: body for job, body in jobs.items()
                          if "uses: ./.github/actions/start-ec2-runner" in body}
                stops = [body for body in jobs.values()
                         if "uses: ./.github/actions/stop-ec2-runner" in body]
                self.assertEqual(len(starts), 2 if name == "vllm-integration.yaml" else 1)
                self.assertEqual(len(stops), len(starts))
                for start_job, start in starts.items():
                    normalized_start = " ".join(start.split())
                    self.assertIn(
                        "launch-config: ${{ vars.AWS_GPU_LAUNCH_CONFIG }}",
                        normalized_start)
                    if name == "vllm-integration.yaml" and start_job == "gpu-start-runner":
                        region_output = (
                            "ec2-instance-region: ${{ steps.start.outputs.ec2-instance-region"
                            " || steps.start-fallback.outputs.ec2-instance-region }}"
                        )
                        lane = "acceptance"
                    else:
                        region_output = (
                            "ec2-instance-region: ${{ steps.start.outputs.ec2-instance-region }}"
                        )
                        lane = (
                        "suite" if start_job == "gpu-start-suite-runner"
                        else "gpu"
                    )
                    self.assertIn(region_output, start)
                    expected_tag = (
                        "run-tag: >- ${{ format( '{0}-{1}-{2}-"
                        f"{lane}', github.repository_id, "
                        "github.run_id, github.run_attempt ) }}"
                    )
                    self.assertIn(expected_tag, normalized_start)
                    self.assertIn("run-tag:", start)
                    region = (
                        "aws-region: >- ${{ "
                        f"needs.{start_job}.outputs.ec2-instance-region "
                        "|| fromJSON(vars.AWS_GPU_LAUNCH_CONFIG)[0].region }}"
                    )
                    matching_stops = [
                        " ".join(stop.split()) for stop in stops
                        if region in " ".join(stop.split())
                    ]
                    self.assertEqual(len(matching_stops), 1)
                    stop = matching_stops[0]
                    self.assertIn(
                        "launch-config: ${{ vars.AWS_GPU_LAUNCH_CONFIG }}",
                        stop,
                    )
                    # Stop reuses the exact start tag so rerunning only the
                    # stop job keeps the original attempt.
                    expected_stop_tag = (
                        f"run-tag: ${{{{ needs.{start_job}.outputs.run-tag }}}}"
                    )
                    self.assertIn(expected_stop_tag, " ".join(stop.split()))
                    condition = " ".join(
                        stop.split("    steps:", 1)[0].split()
                    )
                    self.assertIn("always()", condition)
                    self.assertIn(
                        f"needs.{start_job}.result != 'skipped'",
                        condition,
                    )


if __name__ == "__main__":
    unittest.main()
