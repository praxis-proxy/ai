#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors
"""Keep only tracked example fixtures in the container build context."""

import argparse
from pathlib import Path, PurePosixPath
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fix", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "examples/configs"], cwd=root
    ).decode().split("\0")
    lines = ["# BEGIN tracked example fixtures", "examples/configs/*"]
    directories = {PurePosixPath("examples/configs")}
    for name in filter(None, paths):
        # These names become literal ignore rules. Fail closed for pattern syntax.
        if any(character in name for character in "\n\r\\*?[]!#"):
            raise ValueError(f"unsupported fixture path: {name!r}")
        path = PurePosixPath(name)
        for parent in reversed(path.parents):
            if len(parent.parts) < 3 or parent in directories:
                continue
            lines.extend([f"!{parent}/", f"{parent}/*"])
            directories.add(parent)
        lines.append(f"!{path}")
    lines.append("# END tracked example fixtures")
    expected = "\n".join(lines)
    ignore = root / ".dockerignore"
    contents = ignore.read_text()
    start = contents.index(lines[0])
    end = contents.index(lines[-1], start) + len(lines[-1])
    updated = contents[:start] + expected + contents[end:]
    if contents == updated:
        return 0
    if args.fix:
        ignore.write_text(updated, newline="\n")
        return 0
    print(
        "Container fixture allowlist is stale; run "
        "python3 scripts/sync-container-test-fixtures.py --fix",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
