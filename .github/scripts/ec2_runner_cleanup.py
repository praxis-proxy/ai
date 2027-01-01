#!/usr/bin/env python3
"""Terminate active EC2 instances carrying one GPU workflow-attempt tag.

The launch action can lose a successful RunInstances response before it
publishes the instance ID. This cleanup uses the run-attempt tag instead and
checks each region from the validated GPU launch config. AWS CLI is the only
runtime dependency; callers must configure AWS credentials before invocation.
"""

import argparse
import json
import re
import subprocess
import sys
import time

from ec2_launch_config import ConfigError as LaunchConfigError
from ec2_launch_config import parse as parse_launch_config

RUN_TAG = re.compile(r"[0-9]+-[0-9]+-[0-9]+-[a-z0-9-]+")
ACTIVE_STATES = "pending,running,stopping,stopped"
DESCRIBE_ATTEMPTS = 5
DESCRIBE_RETRY_DELAY_SECONDS = 2


class CleanupError(Exception):
    """Raised when tag-scoped discovery or termination fails."""


def _aws(arguments, runner):
    result = runner(
        ["aws", "ec2", *arguments],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip()
        raise CleanupError(f"AWS CLI failed ({result.returncode}): {message}")
    return result.stdout


def cleanup(launch_config, run_tag, runner=None, log=print):
    """Find and terminate active instances in each launch-config region."""
    if not isinstance(run_tag, str) or not RUN_TAG.fullmatch(run_tag):
        raise CleanupError(
            "run tag needs repository ID, run ID, attempt, and lane"
        )
    try:
        entries = parse_launch_config(launch_config)
    except LaunchConfigError as error:
        raise CleanupError(str(error)) from error

    runner = runner or subprocess.run
    regions = dict.fromkeys(entry["region"] for entry in entries)
    failures = []
    for region in regions:
        try:
            instance_ids = []
            for attempt in range(DESCRIBE_ATTEMPTS):
                output = _aws(
                    [
                        "describe-instances",
                        "--region", region,
                        "--filters",
                        f"Name=tag:praxis-gpu-run,Values={run_tag}",
                        f"Name=instance-state-name,Values={ACTIVE_STATES}",
                        "--output", "json",
                    ],
                    runner,
                )
                try:
                    response = json.loads(output)
                    reservations = response["Reservations"]
                    instance_ids = [
                        instance["InstanceId"]
                        for reservation in reservations
                        for instance in reservation["Instances"]
                    ]
                except (json.JSONDecodeError, KeyError, TypeError) as error:
                    message = f"invalid describe-instances response in {region}"
                    raise CleanupError(message) from error
                if instance_ids:
                    break
                if attempt + 1 < DESCRIBE_ATTEMPTS:
                    time.sleep(DESCRIBE_RETRY_DELAY_SECONDS)

            if not instance_ids:
                log(
                    "No active GPU runners tagged for this workflow "
                    f"attempt in {region}"
                )
                continue

            _aws(
                [
                    "terminate-instances",
                    "--region", region,
                    "--instance-ids",
                    *instance_ids,
                ],
                runner,
            )
            log(
                f"Requested termination of {len(instance_ids)} tagged GPU "
                f"runner(s) in {region}"
            )
        except CleanupError as error:
            failures.append(f"{region}: {error}")

    if failures:
        raise CleanupError("; ".join(failures))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    clean = commands.add_parser(
        "cleanup",
        help="terminate instances with the run-attempt tag",
    )
    clean.add_argument("--launch-config", required=True)
    clean.add_argument("--run-tag", required=True)
    args = parser.parse_args(argv)
    try:
        cleanup(args.launch_config, args.run_tag)
    except CleanupError as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
