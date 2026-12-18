# SPDX-License-Identifier: Apache-2.0
"""Mocked-AWS tests for tag-scoped GPU runner cleanup."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github/scripts/ec2_runner_cleanup.py"
sys.path.insert(0, str(ROOT / ".github/scripts"))
import ec2_runner_cleanup as cleanup_module  # noqa: E402


def launch_entry(region, subnet, security_group):
    return {
        "region": region,
        "subnetId": subnet,
        "imageId": "ami-0123456789abcdef0",
        "securityGroupId": security_group,
    }


class GpuRunnerCleanupTest(unittest.TestCase):
    def test_cleanup_rejects_incomplete_tag_before_aws(self):
        launch_config = json.dumps([
            launch_entry("us-east-1", "subnet-11111111", "sg-22222222"),
        ])
        calls = []

        def runner(args, **_kwargs):
            calls.append(args)
            return subprocess.CompletedProcess(
                args, 0, '{"Reservations": []}', ""
            )

        with mock.patch("time.sleep"):
            with self.assertRaises(cleanup_module.CleanupError):
                cleanup_module.cleanup(
                    launch_config,
                    "123456789-2-acceptance",
                    runner=runner,
                    log=lambda _: None,
                )
        self.assertEqual(calls, [])

    def test_cleanup_retries_for_new_instance_visibility(self):
        launch_config = json.dumps([
            launch_entry("us-east-1", "subnet-11111111", "sg-22222222"),
        ])
        describe_count = 0
        terminated = []

        def runner(args, **_kwargs):
            nonlocal describe_count
            if args[2] == "describe-instances":
                describe_count += 1
                instances = ([{"InstanceId": "i-0123456789abcdef0"}]
                             if describe_count == 2 else [])
                return subprocess.CompletedProcess(
                    args,
                    0,
                    json.dumps({"Reservations": [{"Instances": instances}]}),
                    "",
                )
            terminated.extend(args[args.index("--instance-ids") + 1:])
            return subprocess.CompletedProcess(args, 0, "{}", "")

        with mock.patch("time.sleep") as sleep:
            cleanup_module.cleanup(
                launch_config,
                "987654321-123456789-2-acceptance",
                runner=runner,
                log=lambda _: None,
            )

        self.assertEqual(describe_count, 2)
        self.assertEqual(terminated, ["i-0123456789abcdef0"])
        sleep.assert_called_once()

    def test_cleanup_handles_regions_and_matching_tags(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            calls_path = temp / "aws-calls.jsonl"
            aws = temp / "aws"
            aws.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "args = sys.argv[1:]\n"
                "calls_path = os.environ['AWS_CALLS']\n"
                "with open(calls_path, 'a', encoding='utf-8') as f:\n"
                "    f.write(json.dumps(args) + '\\n')\n"
                "region = args[args.index('--region') + 1]\n"
                "if args[1] == 'describe-instances':\n"
                "    if region == 'us-east-1':\n"
                "        instances = [{'InstanceId': 'i-0123456789abcdef0'}]\n"
                "    else:\n"
                "        instances = [{'InstanceId': 'i-abcdef01234567890'}]\n"
                "    print(json.dumps({'Reservations': [\n"
                "        {'Instances': instances}]}))\n"
                "elif args[1] == 'terminate-instances':\n"
                "    print('{}')\n"
                "else:\n"
                "    raise SystemExit(9)\n",
                encoding="utf-8",
            )
            aws.chmod(0o755)
            launch_config = json.dumps([
                launch_entry("us-east-1", "subnet-11111111", "sg-22222222"),
                launch_entry("us-west-2", "subnet-33333333", "sg-44444444"),
            ])

            result = subprocess.run(
                [
                    sys.executable, str(SCRIPT), "cleanup",
                    "--launch-config", launch_config,
                    "--run-tag", "987654321-123456789-2-acceptance",
                ],
                env={
                    **os.environ,
                    "PATH": f"{temp}{os.pathsep}{os.environ['PATH']}",
                    "AWS_CALLS": str(calls_path),
                },
                capture_output=True, text=True, check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            calls = [
                json.loads(line)
                for line in calls_path.read_text().splitlines()
            ]
            describe = [
                call for call in calls
                if call[1] == "describe-instances"
            ]
            terminate = [
                call for call in calls
                if call[1] == "terminate-instances"
            ]
            regions = [call[call.index("--region") + 1] for call in describe]
            self.assertEqual(regions, ["us-east-1", "us-west-2"])
            expected_tag = "Name=tag:praxis-gpu-run,Values="
            expected_tag += "987654321-123456789-2-acceptance"
            self.assertTrue(all(expected_tag in call for call in describe))
            self.assertEqual(len(terminate), 2)
            terminated = [
                call[call.index("--instance-ids") + 1:]
                for call in terminate
            ]
            expected_ids = [
                ["i-0123456789abcdef0"],
                ["i-abcdef01234567890"],
            ]
            self.assertEqual(terminated, expected_ids)


if __name__ == "__main__":
    unittest.main()
