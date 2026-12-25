#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors
"""Exercise qualification boundaries without rebuilding the gateway."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent.parent


def run(arguments, cwd=ROOT, **environment):
    env = dict(os.environ, **environment)
    env.pop("MAKEFLAGS", None)
    return subprocess.run(arguments, cwd=cwd, env=env, capture_output=True, text=True)


def executable(path, contents):
    path.write_text(contents)
    path.chmod(0o755)
    return str(path)


class QualificationTests(unittest.TestCase):
    def test_reports_preserve_empty_and_nonempty_profiles(self):
        with tempfile.TemporaryDirectory() as directory:
            checker = executable(Path(directory) / "checker", "#!/usr/bin/env python3\n"
                                 "import json,sys\nprint(json.dumps(sys.argv[1:]))\n")
            for features, expected in [("", ""), (" , ", ""),
                                       ("aws-sigv4-filter, llmd-semantic-classifier",
                                        "aws-sigv4-filter,llmd-semantic-classifier")]:
                for target in ["fips-deps", "fips-report"]:
                    for from_environment in [False, True]:
                        with self.subTest(features=features, target=target, env=from_environment):
                            command = ["make", "--no-print-directory", target, f"FIPS_CHECK={checker}"]
                            environment = {}
                            if from_environment:
                                environment["FIPS_FEATURES"] = features
                            else:
                                command.append(f"FIPS_FEATURES={features}")
                            result = run(command, **environment)
                            self.assertEqual(result.returncode, 0, result.stderr)
                            args = json.loads(result.stdout.splitlines()[-1])
                            self.assertEqual(args[args.index("--features") + 1], expected)

    def test_ubi_provider_tests_preserve_the_selected_profile(self):
        # Execute the actual report-stage shell, replacing only Cargo and the
        # output directory so a bad qualified feature name is visible cheaply.
        contents = (ROOT / "Containerfile.fips").read_text().replace("\\\n", " ")
        start = contents.index('{ features=')
        body = contents[start:contents.index("\n\nRUN ", start)]
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            executable(work / "cargo", "#!/usr/bin/env python3\n"
                       "import json,sys\nprint(json.dumps(sys.argv[1:]))\n")
            body = body.replace("/fips/", directory + "/")
            for features, expected in [("", ""), ("aws-sigv4-filter,llmd-semantic-classifier",
                                       "praxis-ai-proxy/aws-sigv4-filter,praxis-ai-proxy/llmd-semantic-classifier")]:
                with self.subTest(features=features):
                    result = run(["sh", "-c", body], PATH=directory + os.pathsep + os.environ["PATH"],
                                 CARGO_FEATURES=features, CARGO_ARGS="--ignore-rust-version")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual((work / "tests-status").read_text().strip(), "0")
                    args = json.loads((work / "tests.txt").read_text())
                    self.assertIn("--no-default-features", args)
                    self.assertEqual(args[args.index("--features") + 1], expected)

    def test_fixture_check_rejects_edits_and_discovery_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            for name in ["scripts/check-container-test-fixtures.sh", "scripts/sync-container-test-fixtures.py",
                         ".dockerignore"]:
                target = work / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, target)
            fixture = work / "examples/configs/credential-injection.yaml"
            fixture.parent.mkdir(parents=True)
            fixture.write_text("credential: placeholder\n")
            schema = work / "docs/conformance/specs/openai-openapi.yaml"
            schema.parent.mkdir(parents=True)
            schema.write_text("openapi: 3.1.0\n")
            for command in [["git", "init", "-q"], ["git", "add", "."],
                            ["python3", "scripts/sync-container-test-fixtures.py", "--fix"],
                            ["git", "add", ".dockerignore"],
                            ["git", "-c", "commit.gpgsign=false", "-c", "user.name=Fixture test",
                             "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture"]]:
                result = run(command, cwd=work)
                self.assertEqual(result.returncode, 0, result.stderr)
            tools = work / "tools"
            tools.mkdir()
            engine = executable(tools / "engine", "#!/usr/bin/env python3\n"
                                "import pathlib,shutil,sys\n"
                                "root=pathlib.Path(sys.argv[-1])\n"
                                "out=pathlib.Path(sys.argv[sys.argv.index('--output')+1].split('dest=')[1])\n"
                                "for name in ['examples/configs/credential-injection.yaml',"
                                "'docs/conformance/specs/openai-openapi.yaml']:\n"
                                " p=out/name;p.parent.mkdir(parents=True,exist_ok=True)\n"
                                " shutil.copyfile(root/name,p)\n")
            command = ["bash", "scripts/check-container-test-fixtures.sh"]
            result = run(command, cwd=work, CONTAINER_ENGINE=engine)
            self.assertEqual(result.returncode, 0, result.stderr)
            # Never print the modified file, which might contain credentials.
            marker = "private-fixture-marker"
            for path in [fixture, schema]:
                original = path.read_text()
                for state in ["unstaged", "staged", "staged with HEAD restored in worktree"]:
                    with self.subTest(path=path.relative_to(work), state=state):
                        path.write_text(f"# {marker}\n{original}")
                        if state != "unstaged":
                            result = run(["git", "add", str(path)], cwd=work)
                            self.assertEqual(result.returncode, 0, result.stderr)
                        if state == "staged with HEAD restored in worktree":
                            path.write_text(original)
                        result = run(command, cwd=work, CONTAINER_ENGINE=engine)
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("Commit fixture edits", result.stderr)
                        self.assertNotIn(marker, result.stdout + result.stderr)
                        result = run(["git", "restore", "--source=HEAD", "--staged",
                                      "--worktree", "--", str(path)], cwd=work)
                        self.assertEqual(result.returncode, 0, result.stderr)
            real_git = shutil.which("git")
            for failing_tool in ["find", "git"]:
                with self.subTest(discovery=failing_tool):
                    wrapper = tools / failing_tool
                    contents = "#!/bin/sh\nexit 7\n"
                    if failing_tool == "git":
                        contents = ('#!/bin/sh\nif [ "$1" = -C ] && [ "$3" = ls-files ]; '
                                    'then exit 7; fi\nexec "' + real_git + '" "$@"\n')
                    executable(wrapper, contents)
                    result = run(command, cwd=work, CONTAINER_ENGINE=engine,
                                 PATH=str(tools) + os.pathsep + os.environ["PATH"])
                    self.assertNotEqual(result.returncode, 0)
                    self.assertNotIn("survive the container build context", result.stdout)
                    wrapper.unlink()

    def test_image_comparison_pins_ids_and_rejects_mismatch_or_command_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            engine = executable(work / "engine", "#!/usr/bin/env python3\n"
                                "import json,os,sys\n"
                                "with open(os.environ['CALLS'],'a') as f:f.write(json.dumps(sys.argv[1:])+'\\n')\n"
                                "if os.environ.get('FAIL')=='1':sys.exit(7)\n"
                                "if sys.argv[1]=='image':print('sha256:'+sys.argv[-1]+'-id')\n"
                                "elif os.environ.get('INVALID')=='1':print('invalid')\n"
                                "else:\n"
                                " digest='a'*64\n"
                                " if sys.argv[-1]=='/usr/local/bin/praxis-ai':digest=os.environ.get('RUNTIME_DIGEST',digest)\n"
                                " print(digest+'  '+sys.argv[-1])\n")
            calls = work / "calls.jsonl"
            command = ["bash", "scripts/check-fips-image-binary.sh", "report", "runtime"]
            for extra, success in [({}, True), ({"RUNTIME_DIGEST": "b" * 64}, False),
                                   ({"INVALID": "1"}, False), ({"FAIL": "1"}, False)]:
                with self.subTest(extra=extra):
                    calls.write_text("")
                    result = run(command, CONTAINER_ENGINE=engine, CALLS=str(calls), **extra)
                    self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
                    self.assertEqual("values match" in result.stdout, success)
                    if success:
                        invocations = [json.loads(line) for line in calls.read_text().splitlines()]
                        self.assertEqual(invocations[2][-2], "sha256:report-id")
                        self.assertEqual(invocations[3][-2], "sha256:runtime-id")


if __name__ == "__main__":
    unittest.main()
