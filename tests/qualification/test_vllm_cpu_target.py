# SPDX-License-Identifier: Apache-2.0
"""Check the shared CPU image's temporary upstream Triton target workaround."""

import hashlib
import importlib.util
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "vllm/cpu_target.py"
spec = importlib.util.spec_from_file_location("cpu_target", SOURCE)
cpu_target = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpu_target)


class CpuTargetTest(unittest.TestCase):
    def setUp(self):
        self.llvm = SimpleNamespace(
            get_cpu_features=mock.Mock(return_value={"avx2", "fma"}),
            set_host_target=mock.Mock(),
        )
        self.stock_target = self.llvm.set_host_target
        self.backend = type("CPUBackend", (), {"hash": lambda self: "stock-target"})
        self.stock_hash = self.backend.hash
        libtriton = ModuleType("triton._C.libtriton")
        libtriton.cpu = SimpleNamespace(llvm=self.llvm)
        compiler = ModuleType("triton.backends.cpu.compiler")
        compiler.CPUBackend = self.backend
        self.modules = mock.patch.dict(sys.modules, {
            "triton._C.libtriton": libtriton,
            "triton.backends.cpu.compiler": compiler,
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.machine = mock.patch.object(cpu_target.platform, "machine", return_value="x86_64")
        self.machine.start()
        self.addCleanup(self.machine.stop)

    def test_missing_avx512_constrains_every_kernel_and_invalidates_cache(self):
        cpu_target.install()
        declaration = mock.Mock()
        declaration.is_declaration.return_value = True
        kernels = [mock.Mock(), mock.Mock()]
        for kernel in kernels:
            kernel.is_declaration.return_value = False
        module = mock.Mock()
        module.get_functions.return_value = iter([declaration, *kernels])

        self.llvm.set_host_target(module)

        self.stock_target.assert_called_once_with(module)
        declaration.add_fn_target_feature.assert_not_called()
        for kernel in kernels:
            kernel.add_fn_target_feature.assert_called_once_with("-avx512f")
        self.assertNotEqual(self.backend().hash(), self.stock_hash(self.backend()))

    def test_avx512_hosts_keep_native_target_and_cache(self):
        self.llvm.get_cpu_features.return_value.add("avx512f")
        cpu_target.install()
        self.assertIs(self.llvm.set_host_target, self.stock_target)
        self.assertIs(self.backend.hash, self.stock_hash)

    def test_fixed_triton_feature_inventory_needs_no_workaround(self):
        self.llvm.get_cpu_features.return_value = {"avx2": True, "avx512f": False}
        cpu_target.install()
        self.assertIs(self.llvm.set_host_target, self.stock_target)
        self.assertIs(self.backend.hash, self.stock_hash)

    def test_other_architectures_need_no_triton_import(self):
        with mock.patch.object(cpu_target.platform, "machine", return_value="aarch64"), \
                mock.patch.dict(sys.modules, {"triton._C.libtriton": None}):
            cpu_target.install()
        self.llvm.get_cpu_features.assert_not_called()


class CpuImageTest(unittest.TestCase):
    def test_copied_workaround_is_part_of_image_provenance(self):
        containerfile = (ROOT / "vllm/Containerfile.cpu").read_text()
        digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        self.assertIn("COPY vllm/cpu_target.py /tmp/cpu_target.py", containerfile)
        self.assertIn(f'RUN echo "{digest}  /tmp/cpu_target.py" | sha256sum -c -', containerfile)
        script = containerfile.split("RUN python3 - <<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        package = mock.MagicMock()
        init = package.__truediv__.return_value.open.return_value.__enter__.return_value
        with mock.patch("importlib.util.find_spec", return_value=SimpleNamespace(origin="/vllm/__init__.py")), \
                mock.patch("pathlib.Path") as path:
            path.return_value.parent.__truediv__.return_value = package
            path.return_value.read_bytes.return_value = SOURCE.read_bytes()
            exec(compile(script, "Containerfile.cpu", "exec"), {})
        package.__truediv__.return_value.write_bytes.assert_called_once_with(SOURCE.read_bytes())
        # Exercise the installed import rather than merely matching its spelling.
        module = ModuleType("vllm.triton_utils.cpu_target")
        module.install = mock.Mock()
        with mock.patch.dict(sys.modules, {module.__name__: module}):
            exec(init.write.call_args.args[0], {"__package__": "vllm.triton_utils"})
        module.install.assert_called_once_with()
        path.return_value.unlink.assert_called_once_with()
        self.assertNotIn("cpu_target", (ROOT / "vllm/Containerfile").read_text())

    def test_all_cpu_generation_lanes_use_native_execution(self):
        for workflow in ("vllm-integration.yaml", "openresponses-conformance.yaml", "vllm-cpu-container.yaml"):
            with self.subTest(workflow=workflow):
                text = (ROOT / ".github/workflows" / workflow).read_text()
                self.assertNotRegex(text, r"env-args:.*TRITON_INTERPRET=1")
                self.assertIn("containerfile: vllm/Containerfile.cpu", text)
                self.assertRegex(text, r"env-args: -e PYTHONFAULTHANDLER=1")
        # Removing the interpreter must preserve the failing real-inference suite.
        workflow = (ROOT / ".github/workflows/vllm-integration.yaml").read_text()
        live = re.split(r"\n  [a-z][a-z0-9-]*:\n", workflow.split("\n  vllm-live-cpu:\n")[1], maxsplit=1)[0]
        self.assertIn('-m "critical_vllm"', live)


if __name__ == "__main__":
    unittest.main()
