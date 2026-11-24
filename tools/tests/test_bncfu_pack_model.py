"""Host-only packing regressions: no Torch, target builds or RTL required."""

import builtins
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


TOOLS = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("bncfu_pack_model", TOOLS / "bncfu_pack_model.py")
packer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(packer)
REAL = (TOOLS.parent / "benchmark_results/untrained_cct2_kwt_int8off_large_q64_20261019_1543/"
        "generated_models/int8mm0")
CALL = "MiCo_bitlinear_f32(&model->y, &model->x, &model->weight, &model->bias, 8, 8, 32);"


def fixture(rank=2, repeats=1):
    n, k = 2, 128
    prefix = b"prefix!"
    low = bytes(range(64))
    raw = bytes(range(256))  # Every INT8 value, including -128 and +127.
    offset = len(prefix) + len(low)  # Intentionally NOT vector-aligned.
    bias_offset = offset + len(raw)
    binary = prefix + low + raw + bytes.fromhex("0102030405060708") + b"tail-data"
    shape_x = [2, k] if rank == 2 else [1, 2, k]
    shape_y = shape_x[:-1] + [n]
    shape_lines = "\n".join(f"    model->{name}.shape[{i}] = {d};"
                            for name, shape in (("x", shape_x), ("y", shape_y))
                            for i, d in enumerate(shape))
    name = "MiCo_bitlinear_f32" if rank == 2 else "MiCo_bitlinear3d_f32"
    call = CALL.replace("MiCo_bitlinear_f32", name)
    header = f'''#ifndef __MODEL_H
#define __MODEL_H
#include "mico_nn.h"
INCLUDE_FILE(".rodata", "./model.bin", model_weight);
extern uint8_t model_weight_data[];
typedef struct {{
    Tensor{rank}D_F32 x;
    Tensor{rank}D_F32 y;
    Tensor2D_Q8 weight;
    Tensor2D_Q8 low_weight;
    Tensor1D_F32 bias;
    Tensor1D_F32 other;
}} Model;
void model_init(Model* model) {{
{shape_lines}
    model->weight.shape[0] = {n};
    model->weight.shape[1] = {k};
    model->weight.data = (qbyte *)(model_weight_data + {offset});
    model->weight.scale = 1.2500000e-3f;
    model->low_weight.shape[0] = {n};
    model->low_weight.shape[1] = {k};
    model->low_weight.data = (qbyte *)(model_weight_data + {len(prefix)});
    model->low_weight.scale = 0.25;
    model->bias.shape[0] = {n};
    model->bias.data = (float *)(model_weight_data + {bias_offset});
    model->other.shape[0] = 1;
    model->other.data = (float *)(model_weight_data + 0);
}}
void model_forward(Model* model) {{
    {call.replace('8, 8, 32', '2, 8, 32').replace('&model->weight', '&model->low_weight')}
    {' '.join([call] * repeats)}
    printf("Benchmark Kernel 1: MiCo_bitlinear_f32 occurrences=7 time=%llu\\n", 42);
}}
#endif // __MODEL_H
'''
    return header, binary


def scalar_decode(blob, n, k, vlen, qtype):
    """Independent hardware-like sequential slot consumer (not the recoder)."""
    b = vlen // 8
    planes = 6 if qtype == "1.5b" else 4
    row_bytes = ((k // b * planes + 3) // 4) * b
    rows = []
    for row in range(n):
        values = []
        cursor = row * row_bytes
        for _ in range(k // b):
            tile = [0] * b
            for p in range(planes):
                chunk = blob[cursor:cursor + b // 4]
                cursor += b // 4
                for i in range(b):
                    code = (chunk[i // 4] >> (2 * (i % 4))) & 3
                    if qtype == "1.5b" and code == 2:
                        raise AssertionError("illegal ternary digit")
                    digit = (0, 1, -2, -1)[code]
                    tile[i] += digit * ((3 if qtype == "1.5b" else 4) ** p)
            values.extend(x + (0 if qtype == "1.5b" else 42) for x in tile)
        if any(blob[cursor:(row + 1) * row_bytes]):
            raise AssertionError("nonzero unused slots")
        rows.append(values)
    if n * row_bytes != len(blob):
        raise AssertionError("unexpected encoded size")
    return rows


class PackingTests(unittest.TestCase):
    def pack(self, header=None, binary=None, **kwargs):
        h, b = fixture()
        return packer.pack_model(h if header is None else header,
                                 b if binary is None else binary,
                                 vlen=kwargs.pop("vlen", 256), qtype=kwargs.pop("qtype", "1.5b"), **kwargs)

    def assert_contract(self, header, binary, vlen, qtype):
        new_header, new_binary, metadata = self.pack(header, binary, vlen=vlen, qtype=qtype)
        self.assertEqual(new_binary[:len(binary)], binary)
        self.assertTrue(metadata["original_prefix_preserved"])
        self.assertTrue(metadata["roundtrip_exact"])
        self.assertEqual(metadata["raw_sha256"], hashlib.sha256(binary).hexdigest())
        self.assertEqual(metadata["packed_sha256"], hashlib.sha256(new_binary).hexdigest())
        self.assertEqual(metadata["raw_header_sha256"], hashlib.sha256(header.encode()).hexdigest())
        self.assertEqual(metadata["packed_header_sha256"], hashlib.sha256(new_header.encode()).hexdigest())
        self.assertEqual(metadata["raw_bytes"], len(binary))
        self.assertEqual(metadata["packed_bytes"], len(new_binary))
        self.assertEqual(metadata["qtype"], qtype)
        self.assertEqual(metadata["vlen"], vlen)
        self.assertEqual(metadata["format"], "bncfu-ternary3-v1" if qtype == "1.5b" else "bncfu-radix4-v1")
        self.assertEqual(metadata["planes"], 6 if qtype == "1.5b" else 4)
        self.assertEqual(json.loads(json.dumps(metadata)), metadata)
        expected_header = header
        cursor = len(binary)
        for weight in metadata["weights"]:
            n, k = weight["shape"]
            old, new = weight["original_offset"], weight["new_offset"]
            self.assertEqual(new % (vlen // 8), 0)
            self.assertGreaterEqual(new, cursor)
            self.assertFalse(any(new_binary[cursor:new]))
            raw = binary[old:old + n * k]
            blob = new_binary[new:new + weight["packed_bytes"]]
            self.assertEqual(weight["raw_bytes"], len(raw))
            self.assertEqual(weight["raw_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(weight["packed_sha256"], hashlib.sha256(blob).hexdigest())
            expected = [[b if b < 128 else b - 256 for b in raw[i * k:(i + 1) * k]] for i in range(n)]
            self.assertEqual(scalar_decode(blob, n, k, vlen, qtype), expected)
            self.assertEqual(packer._recoder().unpack_weights(blob, n, k, 8, vlen, qtype), expected)
            self.assertTrue(weight["roundtrip_exact"])
            self.assertTrue(weight["scale_retained"])
            self.assertIn(weight["scale_literal"], new_header)
            self.assertEqual(weight["scale"], float(weight["scale_literal"].rstrip("fF")))
            expression = (r"(model->" + re.escape(weight["symbol"])
                          + r"\.data\s*=\s*\(qbyte \*\)\(model_weight_data \+ )" + str(old) + r"(\);)")
            expected_header, count = re.subn(expression, lambda m: m[1] + str(new) + m[2], expected_header)
            self.assertEqual(count, 1)
            cursor = new + len(blob)
        self.assertEqual(cursor, metadata["marker_offset"])
        self.assertEqual(len(new_binary) - cursor, metadata["marker_bytes"])
        guards = packer._guards(vlen, qtype, metadata["raw_sha256"], metadata["packed_sha256"])
        self.assertEqual(new_header.count(guards), 1)
        # Apart from guards, ONLY selected pointer offset digits may change.
        self.assertEqual(new_header.replace(guards, "", 1), expected_header)
        self.assertEqual(self.pack(header, binary, vlen=vlen, qtype=qtype), (new_header, new_binary, metadata))
        return new_header, new_binary, metadata

    def test_both_formats_all_int8_values_all_supported_vlens_and_ranks(self):
        for qtype in ("1.5b", "2b"):
            for vlen in (32, 64, 128, 256, 512):
                for rank in (2, 3):
                    with self.subTest(qtype=qtype, vlen=vlen, rank=rank):
                        h, b = fixture(rank=rank)
                        _, _, meta = self.assert_contract(h, b, vlen, qtype)
                        self.assertEqual(len(meta["weights"]), 1)
                        self.assertEqual(meta["weights"][0]["original_offset"], 71)

    def test_real_cct2_kwt_archived_headers_and_blobs(self):
        if not REAL.is_dir():
            self.skipTest("archived real generated model fixtures are not available")
        cases = (("cct2_cifar10", "classifier_fc_weight", [10, 128], 109092),
                 ("kwt", "mlp_head_1_weight", [35, 128], 199680))
        for model, symbol, shape, offset in cases:
            h = (REAL / (model + ".h")).read_text()
            b = (REAL / (model + ".bin")).read_bytes()
            for qtype in ("1.5b", "2b"):
                with self.subTest(model=model, qtype=qtype):
                    _, _, meta = self.assert_contract(h, b, 256, qtype)
                    self.assertEqual(len(meta["weights"]), 1)
                    self.assertEqual(meta["weights"][0]["symbol"], symbol)
                    self.assertEqual(meta["weights"][0]["shape"], shape)
                    self.assertEqual(meta["weights"][0]["original_offset"], offset)

    def test_real_q8_convolution_is_rejected_even_with_valid_tensor_types(self):
        if not REAL.is_dir():
            self.skipTest("archived real generated model fixtures are not available")
        h = (REAL / "cct2_cifar10.h").read_text()
        b = (REAL / "cct2_cifar10.bin").read_bytes()
        h, count = re.subn(r"(MiCo_bitconv2d_f32\([^;]+_bias, )2, 8,", r"\g<1>8, 8,", h)
        self.assertEqual(count, 2)
        with self.assertRaisesRegex(ValueError, "unsupported raw Q8-consuming operation: MiCo_bitconv2d_f32"):
            self.pack(h, b)

    def test_repeated_calls_deduplicate_one_symbol(self):
        h, b = fixture(repeats=3)
        _, _, meta = self.assert_contract(h, b, 256, "1.5b")
        self.assertEqual(len(meta["weights"]), 1)
        self.assertEqual(meta["weights"][0]["calls"], 3)

    def test_multiple_weights_and_shared_2d_3d_refs(self):
        h, b = fixture()
        old_size = len(b)
        h = h.replace("    Tensor2D_Q8 weight;", "    Tensor2D_Q8 weight;\n    Tensor2D_Q8 second;\n    Tensor3D_F32 xx;\n    Tensor3D_F32 yy;")
        extra = f'''    model->second.shape[0] = 2;
    model->second.shape[1] = 128;
    model->second.scale = 0.75;
    model->second.data = (qbyte *)(model_weight_data + {old_size});
    model->xx.shape[0] = 1;
    model->xx.shape[1] = 2;
    model->xx.shape[2] = 128;
    model->yy.shape[0] = 1;
    model->yy.shape[1] = 2;
    model->yy.shape[2] = 2;
'''
        h = h.replace("}\nvoid model_forward", extra + "}\nvoid model_forward")
        h = h.replace(CALL, CALL + "\n    " + CALL.replace("&model->weight", "&model->second")
                      + "\n    MiCo_bitlinear3d_f32(&model->yy, &model->xx, &model->weight, &model->bias, 8, 8, 32);")
        b += bytes(reversed(range(256)))
        for qtype in ("1.5b", "2b"):
            _, _, meta = self.assert_contract(h, b, 256, qtype)
            self.assertEqual([w["symbol"] for w in meta["weights"]], ["weight", "second"])
            self.assertEqual(meta["weights"][0]["calls"], 2)

    def test_ternary_final_slot_padding_for_single_tile(self):
        h, _ = fixture()
        h = h.replace("128", "32").replace("model_weight_data + 327", "model_weight_data + 135")
        b = b"prefix!" + bytes(64) + bytes(range(64)) + bytes(8) + b"tail-data"
        _, _, meta = self.assert_contract(h, b, 256, "1.5b")
        self.assertEqual(meta["weights"][0]["packed_bytes"], 128)  # two rows, 6 slots rounded to 8

    def test_comments_and_log_strings_never_become_calls(self):
        h, b = fixture()
        fake = '/* MiCo_bitconv2d_f32(&model->weight, 8); */\n// MiCo_Q8_MatMul(x, y, z);\n'
        h = h.replace(CALL, fake + CALL)
        self.assert_contract(h, b, 256, "2b")
        with self.assertRaisesRegex(ValueError, "no explicit"):
            self.pack(h.replace(CALL, ""), b)

    def test_repacking_refused_even_when_header_and_binary_are_mixed(self):
        h, b = fixture()
        packed_h, packed_b, _ = self.pack(h, b)
        for hh, bb in ((packed_h, packed_b), (packed_h, b), (h, packed_b),
                       (packed_h.replace("requires", "changed"), packed_b[:-1])):
            with self.subTest(header_is_raw=hh == h), self.assertRaisesRegex(ValueError, "already packed"):
                self.pack(hh, bb)

    def test_hashes_cover_changed_prefix_tail_and_packed_blob(self):
        h, b = fixture()
        _, packed, meta = self.pack(h, b)
        for position in (0, len(b) - 1, meta["weights"][0]["new_offset"], len(packed) - 1):
            mutated = bytearray(packed)
            mutated[position] ^= 1
            self.assertNotEqual(meta["packed_sha256"], hashlib.sha256(mutated).hexdigest())
        _, _, changed = self.pack(h, b[:-1] + bytes([b[-1] ^ 1]))
        self.assertNotEqual(meta["raw_sha256"], changed["raw_sha256"])
        self.assertNotEqual(meta["packed_sha256"], changed["packed_sha256"])

    def test_recoder_is_reused_and_exact_roundtrip_is_enforced(self):
        recoder = packer._recoder()
        with mock.patch.object(recoder, "pack_weights", wraps=recoder.pack_weights) as pack:
            self.pack()
            pack.assert_called_once()
            self.assertEqual(pack.call_args.kwargs, dict(bits=8, vlen=256, qtype="1.5b"))
        with mock.patch.object(recoder, "unpack_weights", return_value=[[999]]):
            with self.assertRaisesRegex(ValueError, "roundtrip failed"):
                self.pack()

    def test_no_torch_import_needed(self):
        original = builtins.__import__
        def no_torch(name, *args, **kwargs):
            if name.split(".")[0] in ("torch", "numpy"):
                raise AssertionError("packing must use the standard library only")
            return original(name, *args, **kwargs)
        with mock.patch("builtins.__import__", side_effect=no_torch):
            spec = importlib.util.spec_from_file_location("fresh_packer", TOOLS / "bncfu_pack_model.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.pack_model(*fixture(), vlen=256, qtype="1.5b")

    def test_rejects_invalid_configuration_and_input_types(self):
        for vlen in (0, 8, 16, 31, 48, 1024, True, 256.0):
            with self.subTest(vlen=vlen), self.assertRaises(ValueError):
                self.pack(vlen=vlen)
        for qtype in ("1b", "3b", "", None, 2, []):
            with self.subTest(qtype=qtype), self.assertRaises(ValueError):
                self.pack(qtype=qtype)
        with self.assertRaises(ValueError):
            packer.pack_model(b"header", b"", vlen=256, qtype="2b")
        with self.assertRaises(ValueError):
            packer.pack_model("header", bytearray(), vlen=256, qtype="2b")

    def test_fail_closed_malformed_and_unsupported_headers(self):
        h, b = fixture()
        mutations = {
            "wrong base pointer units": h.replace("extern uint8_t model_weight_data[]", "extern float model_weight_data[]"),
            "missing byte base": h.replace("extern uint8_t model_weight_data[];", ""),
            "data base escape": h.replace(CALL, CALL + " custom_op(model_weight_data);"),
            "whole model escape": h.replace(CALL, CALL + " custom_op(model);"),
            "whole model alias": h.replace(CALL, CALL + " Model *alias = model;"),
            "unknown shape": h.replace("weight.shape[1] = 128", "weight.shape[1] = K"),
            "zero N": h.replace("weight.shape[0] = 2", "weight.shape[0] = 0"),
            "unaligned K": h.replace("weight.shape[1] = 128", "weight.shape[1] = 127"),
            "rank": h.replace("Tensor2D_Q8 weight;", "Tensor3D_Q8 weight;"),
            "duplicate declaration": h.replace("Tensor2D_Q8 weight;", "Tensor2D_Q8 weight; Tensor2D_Q8 weight;"),
            "duplicate shape": h.replace("weight.shape[0] = 2;", "weight.shape[0] = 2; model->weight.shape[0] = 2;"),
            "missing shape": h.replace("model->weight.shape[1] = 128;", ""),
            "missing scale": h.replace("model->weight.scale = 1.2500000e-3f;", ""),
            "NaN scale": h.replace("1.2500000e-3f", "NAN"),
            "infinite scale": h.replace("1.2500000e-3f", "1e999"),
            "runtime scale": h.replace("1.2500000e-3f", "get_scale()"),
            "negative offset": h.replace("model_weight_data + 71", "model_weight_data + -1"),
            "fraction offset": h.replace("model_weight_data + 71", "model_weight_data + 71.5"),
            "bit offset": h.replace("model_weight_data + 71", "model_weight_data + 71/8"),
            "nonconstant offset": h.replace("model_weight_data + 71", "model_weight_data + OFFSET"),
            "wrong pointer units": h.replace("weight.data = (qbyte *)", "weight.data = (float *)"),
            "overlap": h.replace("model_weight_data + 327", "model_weight_data + 72"),
            "unknown output shape": h.replace("y.shape[1] = 2", "y.shape[1] = 3"),
            "different K": h.replace("x.shape[1] = 128", "x.shape[1] = 127"),
            "padded activation": h.replace("x.shape[1] = 128", "x.shape[1] = 120"),
            "bad bias": h.replace("bias.shape[0] = 2", "bias.shape[0] = 3"),
            "bad call align": h.replace("8, 8, 32", "8, 8, 256"),
            "zero align": h.replace("8, 8, 32", "8, 8, 0"),
            "unknown wq": h.replace("8, 8, 32", "WQ, 8, 32"),
            "Q8 x Q4": h.replace("8, 8, 32", "8, 4, 32"),
            "dynamic ref": h.replace("&model->weight,", "weight_ptr,"),
            "unmatched call": h.replace(CALL, CALL[:-2] + ";"),
            "missing semicolon": h.replace(CALL, CALL[:-1]),
            "missing argument": h.replace("8, 8, 32", "8, 8"),
            "extra argument": h.replace("8, 8, 32", "8, 8, 32, 1"),
            "unknown operator": h.replace("MiCo_bitlinear_f32", "MiCo_bitlinear_weird_f32"),
            "raw direct matmul": h.replace(CALL, "MiCo_Q8_MatMul(out, x, w);"),
            "unsupported conv": h.replace(CALL, "MiCo_bitconv2d_f32(&model->y, &model->x, &model->weight, &model->bias, 8, 8, 1, 0, 1, 1, 32);"),
            "unknown Q8 consumer": h.replace(CALL, CALL + " custom_op(&model->weight);"),
            "MiCo unknown Q8 consumer": h.replace(CALL, CALL + " MiCo_custom_f32(&model->weight);"),
            "Q8 data escape": h.replace(CALL, CALL + " void *alias = model->weight.data;"),
            "Q8 tensor escape": h.replace(CALL, CALL + " void *alias = &model->weight;"),
            "Q8 runtime mutation": h.replace(CALL, CALL + " model->weight.shape[1] = 8;"),
            "incompatible shared refs": h.replace(CALL, CALL + CALL.replace("8, 8, 32", "2, 8, 32")),
            "explicit wq mismatch": h.replace("model->weight.scale", "model->weight.wq = 2; model->weight.scale"),
            "conditional init": h.replace("model->weight.shape[0] = 2;", "if (flag) { model->weight.shape[0] = 2; }"),
            "alt layout": h.replace("#define __MODEL_H", "#define __MODEL_H\n#define USE_ALT_LAYOUT"),
            "conditional layout": h.replace(CALL, "#ifdef FOO\n" + CALL + "\n#endif"),
            "macro call": h.replace("#define __MODEL_H", "#define __MODEL_H\n#define RUN() " + CALL),
            "unclosed comment": h + "/*",
            "unclosed string": h + '"oops',
            "missing init": h.replace("void model_init", "void other_init"),
            "missing forward": h.replace("void model_forward", "void other_forward"),
            "missing guard": h.replace("#endif // __MODEL_H", ""),
        }
        for name, mutant in mutations.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.pack(mutant, b)
        for cut in (0, 71, 72, 326, 327, 331, 334):
            with self.subTest(cut=cut), self.assertRaises(ValueError):
                self.pack(h, b[:cut])

    def test_zero_bias_supported_and_explicit_matching_wq_retained(self):
        h, b = fixture()
        h = h.replace("model->bias.shape[0] = 2;", "model->bias.shape[0] = 0;")
        h = h.replace("model->weight.scale", "model->weight.wq = 8; model->weight.scale")
        self.assert_contract(h, b, 256, "1.5b")

    def test_guards_with_host_preprocessor_only(self):
        cc = shutil.which("cc") or shutil.which("gcc")
        if cc is None:
            self.skipTest("host C preprocessor unavailable")
        for qtype in ("1.5b", "2b"):
            h, _, _ = self.pack(qtype=qtype)
            good = dict(BNCFU_INT8_MATMUL=1, MICO_BNCFU_Q8_OVERRIDE=1,
                        VLEN=256, BNCFU_WITH_Q2=int(qtype == "2b"), MICO_ALIGN=32)
            cases = [(good, True)]
            for key in good:
                values = good.copy()
                del values[key]
                cases.append((values, False))
            for key, bad in (("BNCFU_INT8_MATMUL", 0), ("MICO_BNCFU_Q8_OVERRIDE", 0), ("VLEN", 128),
                             ("BNCFU_WITH_Q2", int(qtype != "2b")),
                             ("MICO_ALIGN", 4), ("MICO_ALIGN", 48), ("USE_ALT_LAYOUT", 1)):
                values = good.copy()
                values[key] = bad
                cases.append((values, False))
            with tempfile.TemporaryDirectory() as directory:
                Path(directory, "mico_nn.h").write_text("/* preprocessing only */\n")
                for defines, success in cases:
                    with self.subTest(qtype=qtype, defines=defines):
                        result = subprocess.run([cc, "-E", "-x", "c", "-I", directory,
                                                 *[f"-D{k}={v}" for k, v in defines.items()], "-"],
                                                input=h, text=True, capture_output=True)
                        self.assertEqual(result.returncode == 0, success, result.stderr)


if __name__ == "__main__":
    unittest.main()
