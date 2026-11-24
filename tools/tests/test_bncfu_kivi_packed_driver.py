"""Exercise real packed export and cache gates without Torch, compiler or RTL."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import bncfu_e2e_kivi_benchmark as driver
import bncfu_pack_model as exporter

HEADER = '''#ifndef __MODEL_H
#define __MODEL_H
#include "nn.h"
#include "mico_nn.h"
INCLUDE_FILE(".rodata", "./model.bin", model_weight);
extern uint8_t model_weight_data[];
typedef struct {
    float *memory_pool_0;
    float *memory_pool_1;
    Tensor2D_F32 x;
    Tensor2D_F32 y;
    Tensor2D_Q8 head_weight;
    Tensor1D_F32 bias;
} Model;
void model_init(Model *model) {
    model->head_weight.shape[0] = 3;
    model->head_weight.shape[1] = 32;
    model->head_weight.data = (qbyte *)(model_weight_data + 0);
    model->head_weight.scale = 0.003;
    model->x.shape[0] = 1;
    model->x.shape[1] = 32;
    model->x.data = model->memory_pool_0;
    model->y.shape[0] = 1;
    model->y.shape[1] = 3;
    model->y.data = model->memory_pool_1;
    model->bias.shape[0] = 0;
}
void model_forward(Model *model) {
    MiCo_bitlinear_f32(&model->y, &model->x, &model->head_weight, &model->bias, 8, 8, 32);
}
#endif
'''
RAW = bytes((17 * index + 211) % 256 for index in range(96))


class PackedDriverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        (self.raw / "fixture.h").write_text(HEADER)
        (self.raw / "fixture.bin").write_bytes(RAW)
        self.stage = self.root / "sw"
        self.stage.mkdir()
        self.patch = mock.patch.object(driver, "SW", self.stage)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.output = self.root / "results"
        self.checkpoint = self.root / "seed42.pth"
        self.checkpoint.write_bytes(b"fixture checkpoint fingerprint only; never load Torch")
        self.model = driver.ModelCase("fixture", "fixture", self.checkpoint)
        self.hw = driver.HardwarePreset("bncfu_quant64", True, vlen=256, with_q2=False, with_q2t=True, with_q8=True)
        self.variant = driver.VARIANTS["kivi_bncfu"]
        self.args = argparse.Namespace(bncfu_int8_matmul=1, bncfu_packed_vlen=256,
            bncfu_packed_qtype="1.5b", dry_run=False, force_codegen=False,
            force_build=False, force_sim=False, compare_mode="all_selected",
            extra_cflag=None, test_num=1, benchmark_mode=True, num_workers=0,
            reuse_raw_models=self.raw)

    def generate(self):
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(driver, "run_command") as run:
            self.assertEqual(driver.generate_model(self.model, self.output, self.args), 0)
            run.assert_not_called()
        return driver.packed_paths(self.model, self.output, self.args)

    def test_real_reuse_exports_and_stages_packed_weights(self):
        header, binary, metadata, marker = self.generate()
        self.assertTrue(driver.packed_export_valid(self.model, self.output, self.args))
        self.assertTrue(binary.read_bytes().startswith(RAW))
        self.assertEqual((self.stage / "model.bin").read_bytes(), binary.read_bytes())
        self.assertEqual((self.stage / "model.h").read_text(), header.read_text())
        packed = json.loads(metadata.read_text())
        self.assertEqual(packed["format"], "bncfu-ternary3-v1")
        self.assertEqual(packed["raw_sha256"], hashlib.sha256(RAW).hexdigest())
        self.assertEqual(len(packed["weights"]), 1)
        self.assertTrue(json.loads(marker.read_text())["request"]["checkpoint_sha256"])

    def test_valid_generation_cache_skips_packer(self):
        self.generate()
        with mock.patch.object(exporter, "pack_model", side_effect=AssertionError("cache miss")):
            self.generate()

    def test_corrupt_binary_and_changed_checkpoint_invalidate_generation_cache(self):
        _, binary, _, _ = self.generate()
        original = binary.read_bytes()
        binary.write_bytes(b"corrupt")
        self.assertFalse(driver.packed_export_valid(self.model, self.output, self.args))
        with mock.patch.object(exporter, "pack_model", wraps=exporter.pack_model) as pack:
            self.generate()
            pack.assert_called_once()
        self.assertEqual(binary.read_bytes(), original)
        self.checkpoint.write_bytes(b"changed checkpoint fingerprint")
        self.assertFalse(driver.packed_export_valid(self.model, self.output, self.args))
        with mock.patch.object(exporter, "pack_model", wraps=exporter.pack_model) as pack:
            self.generate()
            pack.assert_called_once()

    def test_build_rejects_missing_or_wrong_staging_even_if_elf_cached(self):
        with mock.patch.object(driver, "run_command") as run:
            with self.assertRaisesRegex(SystemExit, "verified export"):
                driver.build_elf(self.model, self.hw, self.variant, self.output, self.args)
            run.assert_not_called()
        self.generate()
        (self.stage / "model.bin").write_bytes(b"another model")
        with mock.patch.object(driver, "run_command") as run:
            with self.assertRaisesRegex(SystemExit, "staging"):
                driver.build_elf(self.model, self.hw, self.variant, self.output, self.args)
            run.assert_not_called()

    def test_build_cache_binds_export_flags_and_elf_hash(self):
        self.generate()
        def fake_build(*args):
            (self.stage / "main.elf").write_bytes(b"verified fixture ELF")
            return 0
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(driver, "run_command", side_effect=fake_build) as run:
            elf, rc = driver.build_elf(self.model, self.hw, self.variant, self.output, self.args)
            self.assertEqual(rc, 0)
            command = run.call_args.args[0]
            self.assertIn("BNCFU_WITH_Q2=0", command)
            self.assertIn("BNCFU_INT8_MATMUL=1", command)
            self.assertIn("-B", command)
            run.reset_mock()
            driver.build_elf(self.model, self.hw, self.variant, self.output, self.args)
            run.assert_not_called()
            elf.write_bytes(b"tampered ELF")
            driver.build_elf(self.model, self.hw, self.variant, self.output, self.args)
            run.assert_called_once()

    def test_simulation_cache_binds_elf_and_command(self):
        elf = self.root / "smoke.elf"
        elf.write_bytes(b"first ELF")
        def fake_sim(command, log, *args):
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("[Done] Simulation done\n[success]\n")
            return 0
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(driver, "run_command", side_effect=fake_sim) as run:
            driver.simulate(self.model, self.hw, self.variant, elf, self.output, self.args)
            run.assert_called_once()
            run.reset_mock()
            driver.simulate(self.model, self.hw, self.variant, elf, self.output, self.args)
            run.assert_not_called()
            elf.write_bytes(b"new ELF")
            driver.simulate(self.model, self.hw, self.variant, elf, self.output, self.args)
            run.assert_called_once()

    def test_configuration_and_hardware_mismatch_fail_closed(self):
        generic = driver.HardwarePreset("baseline", False)
        with self.assertRaisesRegex(SystemExit, "BNCFU hardware"):
            driver.configure_int8_matmul(self.args, [generic], [driver.VARIANTS["kivi_generic"]])
        other_format = driver.HardwarePreset("q2", True, with_q2=True)
        with self.assertRaisesRegex(SystemExit, "one common VLEN/qtype"):
            driver.configure_int8_matmul(self.args, [self.hw, other_format], [self.variant])
        with self.assertRaisesRegex(SystemExit, "does not match"):
            driver.require_packed_build_inputs(self.model, other_format, self.variant, self.output, self.args)
        self.args.extra_cflag = ["-DUSE_ALT_LAYOUT"]
        with self.assertRaisesRegex(SystemExit, "USE_ALT_LAYOUT"):
            driver.ensure_int8_matmul_supported(self.args)

    def test_dry_run_never_opens_raw_files_or_promotes_staging(self):
        self.args.dry_run = True
        self.args.reuse_raw_models = self.root / "does-not-exist"
        with mock.patch.object(driver.shutil, "copy2") as copy, mock.patch.object(exporter, "pack_model") as pack, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(driver.generate_model(self.model, self.output, self.args), 0)
            copy.assert_not_called()
            pack.assert_not_called()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
