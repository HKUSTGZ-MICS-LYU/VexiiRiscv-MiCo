"""Executable native RTL regression; requires local Verilator and C++ toolchain.

Run: python3 -m unittest discover -s tools/tests -p test_vicuna2_native.py -v
The source boundary is reused from S0; an isolated candidate lock records the
current working tree (it never updates the reviewed integration source lock).
These directed tests are not a full Zve32x compliance suite.
"""
from pathlib import Path
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "src/test/resources/vicuna2"


@unittest.skipUnless(shutil.which("verilator"), "Verilator is required")
class NativeRtlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("vicuna2_sources", ROOT / "tools/vicuna2_sources.py")
        cls.sources = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.sources)
        retained = os.environ.get("VICUNA2_NATIVE_OUT")
        cls.tmp = None if retained else tempfile.TemporaryDirectory(prefix="vicuna2-native-")
        cls.out = Path(retained).resolve() if retained else Path(cls.tmp.name)
        cls.out.mkdir(parents=True, exist_ok=True)
        candidate = cls.out / "candidate.lock.json"
        candidate.write_text(json.dumps(cls.sources.snapshot(), indent=2) + "\n")
        cls.manifest = cls.sources.generate(cls.out, lock_path=candidate)

    @classmethod
    def tearDownClass(cls):
        if cls.tmp is not None:
            cls.tmp.cleanup()

    def simulate(self, top, async_reset, buffered_rf=False):
        build = self.out / f"{top}-{async_reset}-{int(buffered_rf)}"
        build.mkdir()
        source_paths = [item["path"] for item in self.manifest["sources"]]
        if buffered_rf:
            # Only the generated build configuration changes, never source RTL
            # or the production flat-wrapper parameter/port contract.
            config = self.out / "vproc_config.sv"
            text = config.read_text()
            lines = text.splitlines()
            matches = [i for i, line in enumerate(lines) if " BUF_FLAGS " in line and "parameter bit" in line]
            self.assertEqual(len(matches), 1)
            index = matches[0]
            lines[index] = lines[index].replace(";", " | (BUF_FLAGS_W'(1) << BUF_VREG_WR) | (BUF_FLAGS_W'(1) << BUF_VREG_WR_MUX_TIMEPRED);")
            variant = build / "vproc_config.sv"
            variant.write_text("\n".join(lines) + "\n")
            source_paths = [str(variant) if path == str(config) else path for path in source_paths]
        command = ["verilator", "--binary", "--timing", "--assert", "-j", "2", "-Wno-fatal",
                   "--x-initial", "unique", "--x-assign", "unique",
                   "-Werror-USERFATAL", "--top-module", top,
                   *["-D" + define for define in self.manifest["defines"]],
                   *["-I" + path for path in self.manifest["include_dirs"]],
                   *source_paths,
                   str(RES / f"{top}.sv"),
                   f"-GASYNC_RESET={async_reset}", "--Mdir", str(build), "-o", "sim"]
        if buffered_rf:
            command.append("-GBUFFERED_RF=1")
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=240)
        (build / "compile.log").write_text(result.stdout + result.stderr)
        self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-18000:])
        for seed in (0, 1, 2, 42):
            with self.subTest(seed=seed):
                runtime = [str(build / "sim"),
                           f"+verilator+rand+reset+{2 if seed else 0}",
                           f"+verilator+seed+{seed or 1}"]
                result = subprocess.run(runtime, cwd=ROOT, text=True,
                                        capture_output=True, timeout=30)
                (build / f"run-seed-{seed}.log").write_text(result.stdout + result.stderr)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("PASS native", result.stdout)
                print(f"=== {top} reset={async_reset} buffered_rf={buffered_rf} seed={seed} ===")
                print(result.stdout.strip())

    def test_saturation_units_sync(self):
        self.simulate("native_saturation_units_tb", 0)

    def test_saturation_units_async(self):
        self.simulate("native_saturation_units_tb", 1)

    def test_saturation_sync(self):
        self.simulate("native_saturation_tb", 0)

    def test_saturation_async(self):
        self.simulate("native_saturation_tb", 1)

    def test_saturation_buffered_sync(self):
        self.simulate("native_saturation_tb", 0, buffered_rf=True)

    def test_saturation_buffered_async(self):
        self.simulate("native_saturation_tb", 1, buffered_rf=True)

    def test_core_sync(self):
        self.simulate("native_core_tb", 0)

    def test_core_async(self):
        self.simulate("native_core_tb", 1)

    def test_core_buffered_sync(self):
        self.simulate("native_core_tb", 0, buffered_rf=True)

    def test_core_buffered_async(self):
        self.simulate("native_core_tb", 1, buffered_rf=True)

    def test_q8_sync(self):
        self.simulate("native_q8_tb", 0)

    def test_q8_async(self):
        self.simulate("native_q8_tb", 1)

    def test_memory_sync(self):
        self.simulate("native_memory_tb", 0)

    def test_memory_async(self):
        self.simulate("native_memory_tb", 1)

    def test_result_sync(self):
        self.simulate("native_result_tb", 0)

    def test_result_async(self):
        self.simulate("native_result_tb", 1)

    def test_lsu_sync(self):
        self.simulate("native_lsu_tb", 0)

    def test_lsu_async(self):
        self.simulate("native_lsu_tb", 1)


if __name__ == "__main__":
    unittest.main()
