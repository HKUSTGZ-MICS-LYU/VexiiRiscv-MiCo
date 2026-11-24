"""Sweep orchestration tests: no compiler, build, export, or RTL is invoked."""
import contextlib
import io
import json
from pathlib import Path
import signal
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sweep_llama_decode_int8 as sweep


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="decode-sweep-test-")
        self.addCleanup(self.directory.cleanup)
        self.base = Path(self.directory.name)
        self.out = self.base / "out"
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        self.stack.enter_context(contextlib.redirect_stdout(self.stdout))
        self.stack.enter_context(contextlib.redirect_stderr(self.stderr))
        self.snapshot = {"frozen": "same"}
        self.fingerprints = self.stack.enter_context(mock.patch.object(sweep, "source_snapshot", return_value=self.snapshot))
        self.sdk = self.stack.enter_context(mock.patch.object(sweep.shutil, "which", return_value="/mock/tool"))
        self.checked = []
        self.check = self.stack.enter_context(mock.patch.object(sweep, "validate_point", side_effect=self.fake_validate))
        self.commands = []
        self.execute = self.stack.enter_context(mock.patch.object(sweep, "run_command", side_effect=self.fake_execute))
        self.locked = False
        self.events = []
        self.stack.enter_context(mock.patch.object(sweep, "simulation_lock", side_effect=self.lock))

    @contextlib.contextmanager
    def lock(self):
        self.assertFalse(self.locked)
        self.locked = True
        self.events.append("enter")
        try:
            yield
        finally:
            self.events.append("exit")
            self.locked = False

    def fake_validate(self, origin, point):
        self.checked.append((str(origin), sweep.key(point)))
        return dict(model=point["model"], software_corner=point["software_corner"],
                    actual_decode_position=point["actual_decode_position"],
                    decode_raw_cycles_per_token=1000, decode_group32_amortized_cycles_per_token=900.5,
                    decode_raw_tokens_per_second=500000, decode_group32_amortized_tokens_per_second=500e6/900.5,
                    source_dir=str(Path(origin).resolve()), fp32_equivalence="NOT_PROVEN")

    def fake_execute(self, command, log):
        self.assertTrue(self.locked)
        self.commands.append(command)
        Path(command[-1]).mkdir(parents=True)

    def cli(self, *arguments):
        return sweep.main(["--out-dir", str(self.out), *arguments])

    def test_exact_twelve_points_and_positions(self):
        values = sweep.points(sweep.MODELS, sweep.CORNERS)
        self.assertEqual(len(values), 12)
        for model in sweep.MODELS:
            self.assertEqual([p["actual_decode_position"] for p in values if p["model"] == model], [32, 63, 96, 127, 160, 191])

    def test_default_plan_is_read_only_and_starts_nothing(self):
        self.assertEqual(self.cli(), 0)
        self.assertFalse(self.out.exists())
        self.execute.assert_not_called()
        self.assertEqual(self.events, [])
        self.assertIn("new RTL: 12", self.stdout.getvalue())
        self.assertIn("NOT PROVEN", self.stdout.getvalue())

    def test_each_command_is_one_packed_decode_point_with_original_sampling(self):
        for point in sweep.points(sweep.MODELS, sweep.CORNERS):
            cmd = sweep.command(point, self.out)
            for flag, value in (("--bncfu-int8-matmul", "1"), ("--variants", "kivi_bncfu"),
                                ("--only-hardware", "bncfu_256_quant64"), ("--prefill-lm-heads", "1"),
                                ("--profile-repeats", "1"), ("--decode-steps", "1"), ("--kv-group-size", "32"),
                                ("--prefill-len", str(point["length"])), ("--models", point["model"])):
                self.assertEqual(cmd[cmd.index(flag)+1], value)
            self.assertIn("--force-build", cmd); self.assertIn("--force-sim", cmd)
            self.assertIn("--verify-q8-fixtures", cmd)
            self.assertNotIn("fp32_kv", cmd)

    def test_reuse_two_points_plans_only_ten_new(self):
        reuse = self.base / "old"; reuse.mkdir()
        (reuse / "results.json").write_text(json.dumps([dict(model=m, software_corner="l64_best") for m in sweep.MODELS]))
        self.assertEqual(self.cli("--reuse", str(reuse)), 0)
        self.assertEqual(len(self.checked), 2)
        self.assertIn("new RTL: 10", self.stdout.getvalue())
        self.assertFalse(self.out.exists())
        self.execute.assert_not_called()

    def test_duplicate_reuse_rows_rejected(self):
        reuse = self.base / "old"; reuse.mkdir()
        (reuse / "results.json").write_text(json.dumps([dict(model=sweep.MODELS[0], software_corner="l64_best")]*2))
        self.assertEqual(self.cli("--reuse", str(reuse)), 1)
        self.assertFalse(self.out.exists())

    def test_tampered_reuse_is_not_silently_accepted_or_rerun(self):
        reuse = self.base / "old"; reuse.mkdir()
        (reuse / "results.json").write_text(json.dumps([dict(model=sweep.MODELS[0], software_corner="l64_best")]))
        self.check.side_effect = ValueError("hash mismatch")
        self.assertEqual(self.cli("--reuse", str(reuse)), 1)
        self.execute.assert_not_called()
        self.assertIn("hash mismatch", self.stderr.getvalue())

    def test_explicit_run_full_matrix_and_then_resume(self):
        self.assertEqual(self.cli("--run"), 0)
        self.assertEqual(len(self.commands), 12)
        self.assertTrue((self.out / "llama_decode_int8.tikz").is_file())
        report = json.loads((self.out / "decode_int8.json").read_text())
        self.assertTrue(report["full_paper_decode_matrix"])
        self.assertEqual(report["phase_exported"], "DECODE_ONLY")
        self.assertEqual(self.cli("--run", "--resume"), 0)
        self.assertEqual(len(self.commands), 12, "resume must not launch completed points")
        self.assertEqual(len(self.checked), 24, "every completion must be revalidated on resume")
        self.assertEqual(self.events, ["enter", "exit", "enter", "exit"])

    def test_reuse_execution_references_original_directories(self):
        reuse = self.base / "old"; reuse.mkdir()
        (reuse / "results.json").write_text(json.dumps([dict(model=m, software_corner="l64_best") for m in sweep.MODELS]))
        self.assertEqual(self.cli("--run", "--reuse", str(reuse)), 0)
        self.assertEqual(len(self.commands), 10)
        state = json.loads((self.out / "sweep_state.json").read_text())
        for model in sweep.MODELS:
            row = state["completed"][model + "/l64_best"]
            self.assertEqual(row["source_dir"], str(reuse))
            self.assertEqual(row["origin"], "reused")

    def test_source_change_refuses_resume(self):
        self.assertEqual(self.cli("--run"), 0)
        self.fingerprints.return_value = {"frozen": "changed"}
        self.assertEqual(self.cli("--run", "--resume"), 1)
        self.assertEqual(len(self.commands), 12)
        self.assertIn("Sources/models", self.stderr.getvalue())

    def test_collect_is_locked_before_reading_or_publishing(self):
        self.assertEqual(self.cli("--run"), 0)
        def frozen():
            self.assertTrue(self.locked)
            return self.snapshot
        self.fingerprints.side_effect = frozen
        self.assertEqual(self.cli("--collect-only"), 0)
        self.assertEqual(len(self.commands), 12)
        self.assertEqual(self.events, ["enter", "exit", "enter", "exit"])

    def test_run_ownership_precedes_snapshot_and_state_reads(self):
        def frozen():
            self.assertTrue(self.locked)
            return self.snapshot
        self.fingerprints.side_effect = frozen
        self.assertEqual(self.cli("--run"), 0)
        self.assertFalse(self.locked)

    def test_failed_attempt_preserved_and_retry_uses_new_directory(self):
        def failed(cmd, log):
            Path(cmd[-1]).mkdir(parents=True)
            raise ValueError("mock driver failure")
        self.execute.side_effect = failed
        self.assertEqual(self.cli("--run"), 1)
        first = self.out / "runs" / sweep.MODELS[0] / "l64_best" / "attempt001"
        self.assertTrue(first.is_dir())
        self.execute.side_effect = self.fake_execute
        self.assertEqual(self.cli("--run", "--resume"), 0)
        self.assertEqual(Path(self.commands[0][-1]).name, "attempt002")
        self.assertTrue(first.is_dir())

    def test_orphan_driver_log_counts_as_attempt(self):
        point = sweep.points(sweep.MODELS, sweep.CORNERS)[0]
        base = self.out / "runs" / point["model"] / point["software_corner"]
        base.mkdir(parents=True)
        (base / "attempt001.driver.log").write_text("interrupted before child created output")
        self.assertEqual(sweep.next_attempt(self.out, point).name, "attempt002")

    def test_partial_collect_does_not_publish_complete_csv_or_curve(self):
        self.execute.side_effect = ValueError("mock interrupted")
        self.assertEqual(self.cli("--run"), 1)
        self.assertEqual(self.cli("--collect-only"), 1)
        self.assertFalse((self.out / "decode_int8.csv").exists())
        self.assertFalse((self.out / "llama_decode_int8.tikz").exists())
        self.assertEqual(json.loads((self.out / "decode_int8.json").read_text())["status"], "PARTIAL")

    def test_explicit_subset_never_emits_full_curve(self):
        self.assertEqual(self.cli("--run", "--models", sweep.MODELS[0], "--corners", "l64_best"), 0)
        self.assertEqual(len(self.commands), 1)
        self.assertFalse((self.out / "llama_decode_int8.tikz").exists())
        self.assertFalse(json.loads((self.out / "decode_int8.json").read_text())["full_paper_decode_matrix"])

    def test_existing_foreign_directory_refused(self):
        self.out.mkdir()
        (self.out / "keep.txt").write_text("untouched")
        self.assertEqual(self.cli("--run"), 1)
        self.assertEqual((self.out / "keep.txt").read_text(), "untouched")
        self.execute.assert_not_called()

    def test_missing_sdk_refused_before_creating_sweep(self):
        self.sdk.return_value = None
        self.assertEqual(self.cli("--run"), 1)
        self.assertFalse(self.out.exists())
        self.execute.assert_not_called()

    def test_duplicate_and_unknown_selector_refused(self):
        self.assertEqual(self.cli("--corners", "l64_best,l64_best"), 1)
        self.assertEqual(self.cli("--models", "other"), 1)
        self.execute.assert_not_called()

    def test_plot_refuses_duplicates_instead_of_averaging(self):
        values = sweep.points(sweep.MODELS, sweep.CORNERS)
        rows = [self.fake_validate(self.base, p) for p in values]
        self.assertIn("27.8M Decode", sweep.make_tikz(rows))
        with self.assertRaises(ValueError):
            sweep.make_tikz(rows + [rows[0]])
        with self.assertRaises(ValueError):
            sweep.make_tikz(rows[:-1])

    def test_atomic_write_cannot_escape_root(self):
        with self.assertRaises(ValueError):
            sweep.atomic_text(self.out, self.base / "outside", "bad")
        self.assertFalse((self.base / "outside").exists())

    def test_compiler_mismatch_rejected(self):
        point = sweep.points(sweep.MODELS, sweep.CORNERS)[0]
        # Exercise the real wrapper function, not this suite's validation mock.
        with mock.patch.object(sweep.importlib, "import_module", return_value=SimpleNamespace(validate_point=lambda *a: {"compiler_identity": {"path": "old"}})), \
             mock.patch.object(sweep, "compiler_identity", return_value={"path": "new"}):
            # Resolve function from the patcher's saved original explicitly below.
            function = self.real_validation_function
            with self.assertRaises(ValueError):
                function(self.base, point)

    real_validation_function = staticmethod(sweep.validate_point)


class ProcessTests(unittest.TestCase):
    def test_interrupt_terminates_and_reaps_owned_process_before_return(self):
        with tempfile.TemporaryDirectory(prefix="decode-sweep-process-") as folder:
            process = mock.Mock(pid=12345)
            process.wait.side_effect = [KeyboardInterrupt(), 0]
            with mock.patch.object(sweep.subprocess, "Popen", return_value=process) as spawn, \
                 mock.patch.object(sweep.os, "killpg") as kill:
                with self.assertRaises(KeyboardInterrupt):
                    sweep.run_command(["mock-child"], Path(folder) / "driver.log")
            self.assertTrue(spawn.call_args.kwargs["start_new_session"])
            kill.assert_any_call(12345, signal.SIGINT)
            kill.assert_any_call(12345, signal.SIGKILL)
            self.assertEqual(process.wait.call_count, 2)

    def test_interrupt_escalates_when_driver_ignores_signals(self):
        with tempfile.TemporaryDirectory(prefix="decode-sweep-process-") as folder:
            process = mock.Mock(pid=12345)
            process.wait.side_effect = [KeyboardInterrupt(),
                sweep.subprocess.TimeoutExpired("child", 30),
                sweep.subprocess.TimeoutExpired("child", 10), -9]
            with mock.patch.object(sweep.subprocess, "Popen", return_value=process), \
                 mock.patch.object(sweep.os, "killpg") as kill:
                with self.assertRaises(KeyboardInterrupt):
                    sweep.run_command(["mock-child"], Path(folder) / "driver.log")
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
                kill.assert_any_call(12345, sig)
            self.assertEqual(process.wait.call_count, 4)


if __name__ == "__main__":
    unittest.main()
