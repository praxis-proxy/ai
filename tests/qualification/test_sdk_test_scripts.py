# SPDX-License-Identifier: Apache-2.0
"""SDK test scripts report failures to CI, and CI runs them."""

import ast
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
SDK_DIR = ROOT / "tests/integration/sdk"

# SDK test files that no workflow or Make target runs, with the reason.
NOT_RUN_IN_CI = {
    "tests/integration/sdk/anthropic/test_anthropic_messages_llmkatan.py":
        "needs an external llm-katan server",
    "tests/integration/sdk/openai/test_apply_patch_grammar_feasibility.py":
        "needs the xgrammar version bundled in the vLLM image",
}


def is_pytest_main(node):
    return (isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "main"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "pytest")


def is_exit(node):
    return isinstance(node, ast.Call) and ast.unparse(node.func) in ("sys.exit", "SystemExit")


def dropped_exit_codes(source):
    """Lines where a `pytest.main()` result is not passed straight to an exit."""
    tree = ast.parse(source)
    propagated = {id(argument) for node in ast.walk(tree) if is_exit(node) for argument in node.args}
    return [node.lineno for node in ast.walk(tree)
            if is_pytest_main(node) and id(node) not in propagated]


def scripts_run_by(text):
    """SDK test files started by `uv run`, including backslash-continued commands."""
    commands = [line for line in text.replace("\\\n", " ").splitlines()
                if "uv run" in line and not line.lstrip().startswith("#")]
    return {path for command in commands
            for path in re.findall(r"tests/integration/sdk/[\w/]*test_\w+\.py", command)}


class SdkTestScriptsTest(unittest.TestCase):
    def test_detects_dropped_exit_codes(self):
        self.assertEqual(dropped_exit_codes("pytest.main([])"), [1])
        self.assertEqual(dropped_exit_codes("code = pytest.main([])"), [1])
        self.assertEqual(dropped_exit_codes("sys.exit(pytest.main([]))"), [])
        self.assertEqual(dropped_exit_codes("raise SystemExit(pytest.main([]))"), [])

    def test_only_commands_count_as_running_a_script(self):
        path = "tests/integration/sdk/openai/test_example.py"
        self.assertEqual(scripts_run_by(f"run: uv run {path} -s"), {path})
        self.assertEqual(scripts_run_by(f"uv run --with x \\\n  {path}"), {path})
        self.assertEqual(scripts_run_by(f"cache-dependency-glob: {path}"), set())
        self.assertEqual(scripts_run_by(f"# uv run {path}"), set())

    def test_sdk_scripts_exit_with_the_pytest_result(self):
        for path in sorted(SDK_DIR.rglob("*.py")):
            with self.subTest(path=str(path.relative_to(ROOT))):
                self.assertEqual(
                    dropped_exit_codes(path.read_text(encoding="utf-8")), [],
                    "use `raise SystemExit(pytest.main(...))`; otherwise the script exits 0 when tests fail")

    def test_ci_runs_every_sdk_test_file(self):
        sources = [ROOT / "Makefile", *(ROOT / ".github/workflows").glob("*.yaml")]
        run = set().union(*(scripts_run_by(path.read_text(encoding="utf-8")) for path in sources))
        files = {str(path.relative_to(ROOT)) for path in SDK_DIR.rglob("test_*.py")}
        self.assertEqual(files - run, set(NOT_RUN_IN_CI),
                         "run each SDK test file from a workflow, or list it in NOT_RUN_IN_CI with a reason")


if __name__ == "__main__":
    unittest.main()
