# SPDX-License-Identifier: Apache-2.0
"""The OpenAI SDK conftest picks a lane even when the SDK is not installed."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[2]
SDK_DIR = ROOT / "tests/integration/sdk"
CONFTEST = SDK_DIR / "openai/conftest.py"

# Runs in an isolated interpreter (-I: no site-packages), so an `openai`
# installed on the host cannot mask the namespace-package case. A stub
# `pytest` module stands in for the real one, which this lane does not install.
PROBE = textwrap.dedent(
    """
    import importlib.util, json, sys, types

    stub_dir, sdk_dir, conftest, version, requested = sys.argv[1:6]
    sys.path[:0] = [stub_dir, sdk_dir]
    if version != "absent-namespace":
        fake = types.ModuleType("openai")
        if version != "no-version-attr":
            fake.__version__ = version
        sys.modules["openai"] = fake

    spec = importlib.util.spec_from_file_location("sdk_openai_conftest", conftest)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Config:
        def addinivalue_line(self, name, line):
            pass

        def getoption(self, name):
            return requested

    config = Config()
    try:
        module.pytest_configure(config)
    except Exception as err:
        print(json.dumps({"error": type(err).__name__}))
    else:
        print(json.dumps({"version": config._openai_sdk_version, "lane": config._openai_sdk_lane}))
    """
)


class OpenAISdkLaneDetectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._stubs = tempfile.TemporaryDirectory()
        Path(cls._stubs.name, "pytest.py").write_text(
            "class UsageError(Exception):\n"
            "    pass\n"
            "\n"
            "def fixture(*args, **kwargs):\n"
            "    if len(args) == 1 and callable(args[0]) and not kwargs:\n"
            "        return args[0]\n"
            "    return lambda function: function\n"
        )

    @classmethod
    def tearDownClass(cls):
        cls._stubs.cleanup()

    def configure(self, version, requested="auto"):
        result = subprocess.run(
            [sys.executable, "-I", "-c", PROBE, self._stubs.name, str(SDK_DIR), str(CONFTEST), version, requested],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_sdk_directory_resolving_as_namespace_package_lands_in_unknown_lane(self):
        # Regression for #1594: with no SDK installed, `import openai` resolves
        # to tests/integration/sdk/openai itself, which has no __version__.
        # Suites that declare no openai dependency (the OpenResponses
        # conformance runner) must still configure instead of aborting.
        self.assertEqual(self.configure("absent-namespace"), {"version": "not-installed", "lane": "unknown"})

    def test_module_without_version_lands_in_unknown_lane(self):
        self.assertEqual(self.configure("no-version-attr"), {"version": "not-installed", "lane": "unknown"})

    def test_installed_sdk_versions_select_their_lane(self):
        for version, lane in (("2.54.0", "2.x"), ("3.74.1", "3.x"), ("1.99.0", "unknown")):
            with self.subTest(version=version):
                self.assertEqual(self.configure(version), {"version": version, "lane": lane})

    def test_requested_lane_must_match_installed_sdk(self):
        self.assertEqual(self.configure("2.54.0", requested="3.x"), {"error": "UsageError"})
        self.assertEqual(self.configure("absent-namespace", requested="2.x"), {"error": "UsageError"})


if __name__ == "__main__":
    unittest.main()
