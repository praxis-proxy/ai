#!/usr/bin/env python3
"""Validate the ordered EC2 GPU runner launch config and dry-run each entry.

The config is a JSON list of objects with the keys accepted by
machulav/ec2-github-runner `availability-zones-config`: `region`, `subnetId`,
`imageId`, and `securityGroupId`. List order is launch order.

No third-party dependencies: this runs on hosted runners with the AWS CLI.
"""

import argparse
import json
import os
import re
import subprocess
import sys

KEYS = ("region", "subnetId", "imageId", "securityGroupId")
PATTERNS = {
    "region": re.compile(r"[a-z]{2}(?:-gov)?-[a-z]+-\d"),
    "subnetId": re.compile(r"subnet-(?:[0-9a-f]{8}|[0-9a-f]{17})"),
    "imageId": re.compile(r"ami-(?:[0-9a-f]{8}|[0-9a-f]{17})"),
    "securityGroupId": re.compile(r"sg-(?:[0-9a-f]{8}|[0-9a-f]{17})"),
}
# EC2 rejects an instance type its availability zone does not offer with
# `Unsupported`. Any other dry-run error is a configuration or permission
# problem and fails the launch.
UNSUPPORTED_CODE = "Unsupported"
ERROR_CODE = re.compile(r"An error occurred \(([A-Za-z0-9.]+)\)")


class ConfigError(Exception):
    pass


def parse(raw):
    """Return the validated, de-duplicated entries of a launch config string."""
    if not raw or not raw.strip():
        raise ConfigError("AWS_GPU_LAUNCH_CONFIG is not configured")
    try:
        entries = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ConfigError(f"launch config is not valid JSON: {error.msg}") from None
    if not isinstance(entries, list) or not entries:
        raise ConfigError("launch config must be a non-empty JSON list")
    validated = []
    seen = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ConfigError(f"launch config entry {index} must be a JSON object")
        if set(entry) != set(KEYS):
            raise ConfigError(f"launch config entry {index} must have exactly the keys {', '.join(KEYS)}")
        for key in KEYS:
            value = entry[key]
            if not isinstance(value, str) or not PATTERNS[key].fullmatch(value):
                raise ConfigError(f"launch config entry {index} has an invalid {key}")
        normalized = {key: entry[key] for key in KEYS}
        identity = (normalized["region"], normalized["subnetId"])
        if identity in seen:
            continue
        seen.add(identity)
        validated.append(normalized)
    return validated


def aws_dry_run(entry, instance_type):
    """Run an EC2 run-instances dry-run and return (exit code, combined output)."""
    result = subprocess.run(
        [
            "aws", "ec2", "run-instances",
            "--region", entry["region"],
            "--image-id", entry["imageId"],
            "--instance-type", instance_type,
            "--subnet-id", entry["subnetId"],
            "--security-group-ids", entry["securityGroupId"],
            "--dry-run",
        ],
        capture_output=True, text=True, check=False,
    )
    return result.returncode, result.stdout + result.stderr


def dry_run(entries, instance_type, runner=None, log=print):
    """Return the entries that pass the dry-run, skipping unsupported zones.

    Raise ConfigError on any other failure, so a bad AMI, subnet, security
    group, or permission fails before an instance boots.
    """
    runner = runner or aws_dry_run
    usable = []
    skipped = []
    for index, entry in enumerate(entries):
        where = f"entry {index} ({entry['subnetId']} in {entry['region']})"
        status, output = runner(entry, instance_type)
        if status == 0:
            raise ConfigError(f"EC2 dry-run for {where} unexpectedly succeeded")
        match = ERROR_CODE.search(output)
        code = match.group(1) if match else None
        if code == "DryRunOperation":
            usable.append(entry)
        elif code == UNSUPPORTED_CODE and "Availability Zone" in output:
            log(f"::warning::Skipping {where}: its availability zone does not offer {instance_type}")
            skipped.append(where)
        else:
            raise ConfigError(f"EC2 dry-run failed for {where}:\n{output.strip()}")
    if not usable:
        raise ConfigError(f"No launch config entry offers {instance_type}; skipped {'; '.join(skipped)}")
    return usable


def write_output(name, value):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"{name}={value}", file=output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="validate the config and output the first entry's region")
    check = commands.add_parser("dry-run", help="dry-run each entry and output the usable config")
    check.add_argument("--instance-type", required=True)
    args = parser.parse_args(argv)
    try:
        entries = parse(os.environ.get("LAUNCH_CONFIG", ""))
        if args.command == "validate":
            write_output("region", entries[0]["region"])
            print(f"Validated {len(entries)} launch config entries")
            return 0
        usable = dry_run(entries, args.instance_type)
    except ConfigError as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1
    write_output("config", json.dumps(usable, separators=(",", ":")))
    print(f"{len(usable)} of {len(entries)} launch config entries can launch {args.instance_type}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
