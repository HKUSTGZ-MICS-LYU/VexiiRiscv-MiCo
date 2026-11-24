"""Python-only synthetic LLM fixture regressions: no builds or simulators."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import bncfu_llama_fixtures as fixtures


def model_binary(*, dim=32, hidden=64, layers=2, heads=2, kv_heads=2,
                 vocab=5, seq=8, pairs=None):
    config = (dim, hidden, layers, heads, kv_heads, vocab, seq)
    header = bytearray(256)
    struct.pack_into("<II7i", header, 0, 0x616B3432, 1, *config)
    header[36] = 1
    pairs = pairs if pairs is not None else [[2, 8] for _ in range(7 * layers)]
    norm = bytes((2 * layers + 1) * dim * 4)
    qs = bytes(byte for pair in pairs for byte in pair)
    # The estimator consumes metadata only. Keep an opaque suffix to prove the
    # generator does not reinterpret real model weights as synthetic fixtures.
    return bytes(header) + norm + qs + b"opaque raw model weights\x00\xff"


def sha(data):
    return hashlib.sha256(data).hexdigest()


class LlamaFixtureTests(unittest.TestCase):
    def generate(self, raw=None, vlen=256, qtype="1.5b"):
        return fixtures.generate_fixtures(
            model_binary() if raw is None else raw,
            vlen=vlen, qtype=qtype, binary_path="/tmp/llama fixture weights.bin")

    def test_metadata_layout_and_hashes(self):
        raw = model_binary()
        meta = fixtures.parse_model_metadata(raw)
        self.assertEqual(meta["config"], dict(dim=32, hidden_dim=64, n_layers=2,
                                            n_heads=2, n_kv_heads=2, vocab_size=5,
                                            seq_len=8))
        self.assertEqual(meta["qscheme"], [[2, 8] * 2 for _ in range(7)])
        self.assertEqual(meta["qscheme_offset"], 256 + (2 * 2 + 1) * 32 * 4)
        self.assertEqual(meta["qscheme_bytes"], 28)
        self.assertEqual(meta["qscheme_sha256"], sha(bytes([2, 8] * 14)))
        self.assertEqual(meta["model_sha256"], sha(raw))
        self.assertEqual(meta["model_bytes"], len(raw))

    def test_global_row_pattern_roundtrip_both_formats_and_vlens(self):
        recoder = fixtures._recoder()
        for vlen in (32, 256):
            for qtype in ("1.5b", "2b"):
                with self.subTest(vlen=vlen, qtype=qtype):
                    header, blob, meta = self.generate(vlen=vlen, qtype=qtype)
                    self.assertEqual(len(meta["fixtures"]), 1)
                    f = meta["fixtures"][0]
                    n, d = f["n"], f["d"]
                    raw = [((i * 17) % 127) - 63 for i in range(n * d)]
                    rows = [raw[i * n:(i + 1) * n] for i in range(d)]
                    expected = recoder.pack_weights(rows, 8, vlen, qtype)
                    self.assertEqual(blob, expected)
                    self.assertEqual(recoder.unpack_weights(blob, d, n, 8, vlen, qtype), rows)
                    self.assertNotEqual(rows[0], rows[1])
                    self.assertEqual(f["raw_sha256"], sha(bytes(v & 255 for v in raw)))
                    self.assertEqual(f["packed_sha256"], sha(blob))
                    self.assertTrue(f["roundtrip_exact"])
                    self.assertEqual(meta["blob_sha256"], sha(blob))
                    self.assertEqual(meta["header_sha256"], sha(header.encode()))
                    self.assertEqual(meta["alignment"], vlen // 8)
                    self.assertEqual(meta["planes"], 6 if qtype == "1.5b" else 4)
                    self.assertEqual(f["shape"], [d, n])
                    self.assertEqual(f["packed_bytes"], d * f["row_bytes"])
                    self.assertEqual(f["raw_bytes"], n * d)
                    json.dumps(meta)

    def test_nonfinal_w8_all_ops_and_exact_dedup(self):
        pairs = [[8, 8] for _ in range(14)]
        raw = model_binary(pairs=pairs)
        keys = fixtures.fixture_keys(fixtures.parse_model_metadata(raw))
        self.assertEqual(keys, [(32, 32, 8, 8), (32, 64, 8, 8),
                                (64, 32, 8, 8), (32, 5, 8, 8)])
        header, blob, meta = self.generate(raw)
        self.assertIn("#define LLAMA_Q8_FIXTURE_COUNT 4", header)
        for f in meta["fixtures"]:
            self.assertEqual(f["offset"] % 32, 0)
            encoded = blob[f["offset"]:f["offset"] + f["packed_bytes"]]
            self.assertEqual(sha(encoded), f["packed_sha256"])
        pairs = [[2, 8] for _ in range(14)]
        pairs[5 * 2] = [8, 8]  # W2 layer zero; not the final body call.
        pairs[4 * 2] = [8, 4]  # W8 with low-bit X stays on its raw path.
        self.assertEqual(fixtures.fixture_keys(fixtures.parse_model_metadata(
            model_binary(pairs=pairs))), [(64, 32, 8, 8), (32, 5, 8, 8)])

    def test_head_is_always_present_and_deduplicated(self):
        self.assertEqual(fixtures.fixture_keys(fixtures.parse_model_metadata(
            model_binary())), [(32, 5, 8, 8)])
        pairs = [[8, 8]] * 14
        keys = fixtures.fixture_keys(fixtures.parse_model_metadata(
            model_binary(vocab=32, pairs=pairs)))
        self.assertEqual(keys.count((32, 32, 8, 8)), 1)

    def test_generated_header_api_and_guards(self):
        header, _, _ = self.generate()
        for text in (
            '#include "nn.h"', '#include "mico_nn.h"',
            "#ifndef QUANTIZED", "BNCFU_INT8_MATMUL != 1",
            "MICO_BNCFU_Q8_OVERRIDE != 1", "VLEN != 256",
            "BNCFU_WITH_Q2 != 0", "MICO_ALIGN < 32", "MICO_ALIGN % 32 != 0",
            "#ifdef USE_ALT_LAYOUT", "} LlamaQ8Fixture;",
            "static const LlamaQ8Fixture llama_q8_fixtures[]",
            "static const uint8_t llama_q8_fixture_qscheme[]",
            'INCLUDE_FILE(".rodata", "/tmp/llama fixture weights.bin", llama_q8_fixture_blob);',
            "extern const uint8_t llama_q8_fixture_blob_data[];",
            "#define LLAMA_Q8_FIXTURE_FORMAT_ID 1",
            "#define LLAMA_Q8_FIXTURE_MODEL_DIM 32",
            "#define LLAMA_Q8_FIXTURE_MODEL_HIDDEN_DIM 64",
            "#define LLAMA_Q8_FIXTURE_MODEL_N_LAYERS 2",
            "#define LLAMA_Q8_FIXTURE_MODEL_N_HEADS 2",
            "#define LLAMA_Q8_FIXTURE_MODEL_N_KV_HEADS 2",
            "#define LLAMA_Q8_FIXTURE_MODEL_VOCAB_SIZE 5",
            "#define LLAMA_Q8_FIXTURE_MODEL_SEQ_LEN 8",
            "#define LLAMA_Q8_FIXTURE_VLEN 256",
            "#define LLAMA_Q8_FIXTURE_BLOB_SHA256",
            "#define LLAMA_Q8_FIXTURE_MODEL_SHA256",
        ):
            self.assertIn(text, header)
        radix, _, meta = self.generate(qtype="2b")
        self.assertIn("BNCFU_WITH_Q2 != 1", radix)
        self.assertIn("#define LLAMA_Q8_FIXTURE_FORMAT_ID 2", radix)
        self.assertEqual(meta["format"], "bncfu-radix4-v1")

    def test_rejects_header_qscheme_truncation_magic_and_version(self):
        raw = model_binary()
        meta = fixtures.parse_model_metadata(raw)
        for bad in (b"", raw[:255], raw[:meta["qscheme_offset"]],
                    raw[:meta["qscheme_offset"] + meta["qscheme_bytes"] - 1],
                    b"bad!" + raw[4:], raw[:4] + struct.pack("<I", 2) + raw[8:]):
            with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                fixtures.parse_model_metadata(bad)
        with self.assertRaisesRegex(ValueError, "must be bytes"):
            fixtures.parse_model_metadata(bytearray(raw))

    def test_rejects_invalid_qscheme_without_sanitizing(self):
        raw = model_binary()
        off = fixtures.parse_model_metadata(raw)["qscheme_offset"]
        for value in (0, 3, 7, 255):
            for index in (off, off + 1):
                bad = raw[:index] + bytes([value]) + raw[index + 1:]
                with self.subTest(value=value, index=index), self.assertRaisesRegex(ValueError, "qscheme"):
                    self.generate(bad)

    def test_rejects_bad_config_and_target_arithmetic_overflow(self):
        raw = model_binary()
        for field, value in ((0, 0), (1, -1), (2, 0), (3, 3), (4, 3),
                             (5, -5), (6, 0), (0, 1 << 30), (2, 1 << 30)):
            bad = bytearray(raw)
            struct.pack_into("<i", bad, 8 + field * 4, value)
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                fixtures.parse_model_metadata(bytes(bad))

    def test_rejects_unaligned_k_invalid_format_and_path_literals(self):
        with self.assertRaisesRegex(ValueError, "multiple of VLEN/8"):
            self.generate(model_binary(dim=8, hidden=16, heads=2))
        for vlen in (0, 31, 96, 1024, True):
            with self.subTest(vlen=vlen), self.assertRaises(ValueError):
                self.generate(vlen=vlen)
        with self.assertRaises(ValueError):
            self.generate(qtype="1b")
        for path in ("relative.bin", "", '/tmp/bad".bin', "/tmp/bad\\.bin",
                     "/tmp/bad\n.bin", "/tmp/bad\0.bin", "/tmp/bad\t.bin"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "binary_path"):
                fixtures.generate_fixtures(model_binary(), vlen=256, qtype="1.5b", binary_path=path)

    def test_roundtrip_failure_is_fail_closed(self):
        recoder = fixtures._recoder()
        with mock.patch.object(recoder, "unpack_weights", return_value=[]):
            with self.assertRaisesRegex(ValueError, "roundtrip"):
                self.generate()

    def test_installed_models_metadata_and_keys_without_large_packing(self):
        root = TOOLS.parent / "sw/llama2"
        for label, dim, hidden, layers in (("3M", 256, 256, 6), ("28M", 512, 1408, 8)):
            for wq in (2, 8):
                path = root / f"llama_{label}_W{wq}A8.bin"
                if not path.exists():
                    continue
                with self.subTest(model=path.name):
                    meta = fixtures.parse_model_metadata(path.read_bytes())
                    self.assertEqual(meta["config"], dict(dim=dim, hidden_dim=hidden,
                        n_layers=layers, n_heads=8, n_kv_heads=8, vocab_size=4096, seq_len=256))
                    self.assertEqual(meta["qscheme"], [[wq, 8] * layers for _ in range(7)])
                    expected = [(dim, 4096, 8, 8)]
                    if wq == 8:
                        expected = list(dict.fromkeys(((dim, dim, 8, 8),
                            (dim, hidden, 8, 8), (hidden, dim, 8, 8), *expected)))
                    self.assertEqual(fixtures.fixture_keys(meta), expected)

    def test_cli_writes_only_explicit_outputs_and_preserves_raw_model(self):
        with tempfile.TemporaryDirectory(prefix="llama-fixtures-") as directory:
            root = Path(directory)
            model, header, binary, metadata = [root / name for name in
                ("raw.bin", "out/fixture.h", "out/fixture.bin", "out/fixture.json")]
            raw = model_binary()
            model.write_bytes(raw)
            self.assertEqual(fixtures.main(["--model", str(model), "--output", str(header),
                "--binary", str(binary), "--metadata", str(metadata),
                "--vlen", "256", "--qtype", "1.5b"]), 0)
            self.assertEqual(model.read_bytes(), raw)
            info = json.loads(metadata.read_text())
            self.assertEqual(info["blob_sha256"], sha(binary.read_bytes()))
            self.assertEqual(info["header_sha256"], sha(header.read_bytes()))
            self.assertIn(str(binary.resolve()), header.read_text())
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                fixtures.main(["--model", str(model), "--output", str(model),
                    "--binary", str(binary), "--vlen", "256", "--qtype", "1.5b"])
            self.assertEqual(model.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main(verbosity=2)
