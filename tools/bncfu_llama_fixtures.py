"""Offline Python-prepacked SYNTHETIC W8A8 fixtures for llama2_perf_est.c.

This is NOT a model converter or a full-inference weight loader. LLAMA2_BIN
remains the original raw model: only its configuration and qscheme select the
synthetic shapes measured by the existing estimator protocol. No Torch needed.
"""

import argparse
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import struct

_CONFIG_FIELDS = ("dim", "hidden_dim", "n_layers", "n_heads", "n_kv_heads",
                  "vocab_size", "seq_len")
_MAX_SIZE = 0xFFFFFFFF


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def _recoder():
    path = (Path(__file__).resolve().parents[1] /
            "sw/MiCo-Lib/targets/vexii_soc/bncfu/weight_recode.py")
    spec = importlib.util.spec_from_file_location("_llama_fixture_recode", path)
    if spec is None or spec.loader is None:
        raise ValueError("production weight_recode.py is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_model_metadata(model_binary: bytes) -> dict:
    """Validate the raw version-1 quantized model's metadata, not its weights.

    qscheme is seven operation arrays, each containing 2*n_layers bytes
    [weight_bits, activation_bits, ...] (wq,wk,wv,wo,w1,w2,w3). Unlike the C estimator's
    legacy sanitizer, invalid quantization bytes are rejected. Trailing model
    weight bytes are opaque; only header/qscheme truncation is checked here.
    """
    if not isinstance(model_binary, bytes):
        raise ValueError("model_binary must be bytes")
    if len(model_binary) < 256:
        raise ValueError("truncated 256-byte model header")
    if len(model_binary) > _MAX_SIZE:
        raise ValueError("model binary exceeds target size_t")
    magic, version = struct.unpack_from("<II", model_binary)
    if magic != 0x616B3432 or version != 1:
        raise ValueError("expected raw quantized model magic/version 1")
    values = struct.unpack_from("<7i", model_binary, 8)
    config = dict(zip(_CONFIG_FIELDS, values))
    if any(value <= 0 for value in values):
        raise ValueError("model config fields must be positive")
    dim, hidden, layers, heads, kv_heads, vocab, seq = values
    if dim % heads or heads % kv_heads or (dim // heads) % 2:
        raise ValueError("invalid model head dimensions")
    # Use Python's wide arithmetic, then enforce the RV32 size_t contract before
    # slicing/allocating anything derived from untrusted header values.
    quantities = (dim * hidden, vocab * dim, layers * seq * dim,
                  ((layers * dim * 2 + dim) * 4), layers * 14)
    if any(value > _MAX_SIZE for value in quantities):
        raise ValueError("model dimensions overflow target size_t")
    offset = 256 + quantities[3]
    size = quantities[4]
    if offset > _MAX_SIZE or size > _MAX_SIZE - offset:
        raise ValueError("model metadata offsets overflow target size_t")
    if offset + size > len(model_binary):
        raise ValueError("truncated model qscheme")
    raw = model_binary[offset:offset + size]
    if any(value not in (1, 2, 4, 8) for value in raw):
        raise ValueError("invalid model qscheme byte")
    return {
        "config": config,
        "qscheme": [list(raw[i:i + 2 * layers]) for i in range(0, size, 2 * layers)],
        "qscheme_offset": offset,
        "qscheme_bytes": size,
        "qscheme_sha256": _sha256(raw),
        "config_qscheme_sha256": _sha256(model_binary[8:36] + raw),
        "model_sha256": _sha256(model_binary),
        "model_bytes": len(model_binary),
    }


def fixture_keys(model_metadata: dict) -> list:
    """Return deduplicated (input K, output N, 8, 8) estimator keys.

    The LM head is unconditional, matching estimate_phase_per_token even when
    its resulting cost has zero phase weight. Non-W8A8 calls stay on their
    existing raw-weight paths; they do not consume these fixtures.
    """
    c = model_metadata["config"]
    dim, hidden, layers = c["dim"], c["hidden_dim"], c["n_layers"]
    kv_dim = dim * c["n_kv_heads"] // c["n_heads"]
    # Keep profiler execution order: W1, W3, W2 (qscheme storage is W1,W2,W3).
    calls = ((0, dim, dim), (1, dim, kv_dim), (2, dim, kv_dim),
             (3, dim, dim), (4, dim, hidden), (6, dim, hidden),
             (5, hidden, dim))
    keys = []
    seen = set()
    for layer in range(layers):
        for op, n, d in calls:
            pair = model_metadata["qscheme"][op][2 * layer:2 * layer + 2]
            key = (n, d, 8, 8)
            if pair == [8, 8] and key not in seen:
                keys.append(key)
                seen.add(key)
    head = (dim, c["vocab_size"], 8, 8)
    if head not in seen:
        keys.append(head)
    return keys


def _literal_path(binary_path):
    if (not isinstance(binary_path, str) or not binary_path
            or not PurePosixPath(binary_path).is_absolute()
            or any(char in binary_path for char in ('"', "\\", "\n", "\r", "\0"))
            or any(ord(char) < 32 or ord(char) == 127 for char in binary_path)):
        raise ValueError("binary_path must be an absolute safe INCLUDE_FILE path")
    return binary_path


def generate_fixtures(model_binary: bytes, *, vlen: int, qtype: str,
                      binary_path: str) -> tuple[str, bytes, dict]:
    """Return (C header, packed synthetic blob, JSON-serializable metadata).

    W[j*K+k] = (((j*K+k)*17)%127)-63, identical to fill_qbytes on the
    contiguous raw matrix. Each row is independently packed and decoded with
    the production Python recoder, bounding temporary matrix memory by K.
    """
    path = _literal_path(binary_path)
    recoder = _recoder()
    # Public production API validates bits, VLEN, and qtype before any output.
    recoder.pack_weights([], bits=8, vlen=vlen, qtype=qtype)
    model = parse_model_metadata(model_binary)
    alignment = vlen // 8
    ternary = qtype == "1.5b"
    format_name = recoder.TERNARY_FORMAT_ID if ternary else recoder.FORMAT_ID
    blob = bytearray()
    fixtures = []
    for n, d, _, _ in fixture_keys(model):
        if n % alignment:
            raise ValueError("fixture K must be a multiple of VLEN/8")
        row_bytes = (((n // alignment) * 6 + 3) // 4 * alignment
                     if ternary else n)
        total = d * row_bytes
        if total > _MAX_SIZE or len(blob) + alignment - 1 + total > _MAX_SIZE:
            raise ValueError("packed fixture size overflows target size_t")
        blob.extend(bytes((-len(blob)) % alignment))
        offset = len(blob)
        raw_hash = hashlib.sha256()
        packed_hash = hashlib.sha256()
        for row_index in range(d):
            start = row_index * n
            row = [(((start + col) * 17) % 127) - 63 for col in range(n)]
            raw_hash.update(bytes(value & 255 for value in row))
            packed_row = recoder.pack_weights([row], bits=8, vlen=vlen, qtype=qtype)
            if len(packed_row) != row_bytes:
                raise ValueError("production packer row size mismatch")
            if recoder.unpack_weights(packed_row, 1, n, 8, vlen, qtype) != [row]:
                raise ValueError("synthetic fixture exact row roundtrip failed")
            packed_hash.update(packed_row)
            blob.extend(packed_row)
        fixtures.append({
            "n": n, "d": d, "shape": [d, n], "wq": 8, "aq": 8,
            "symbol": "llama_q8_fixture_blob_data", "offset": offset,
            "raw_bytes": n * d, "row_bytes": row_bytes,
            "packed_bytes": total, "raw_sha256": raw_hash.hexdigest(),
            "packed_sha256": packed_hash.hexdigest(), "roundtrip_exact": True,
        })
    packed_blob = bytes(blob)
    metadata = {
        "purpose": "llama2_perf_est synthetic W8A8 only; not full-model inference",
        "format": format_name, "vlen": vlen, "qtype": qtype,
        "planes": 6 if ternary else 4, "alignment": alignment,
        "model_config": model["config"], "model_sha256": model["model_sha256"],
        "qscheme_sha256": model["qscheme_sha256"],
        "config_qscheme_sha256": model["config_qscheme_sha256"],
        "blob_sha256": _sha256(packed_blob), "blob_bytes": len(packed_blob),
        "fixtures": fixtures,
        "pattern": "rawW[i] = ((i * 17) % 127) - 63; global contiguous row-major i",
        "generator_sha256": _sha256(Path(__file__).read_bytes()),
        "recoder_sha256": _sha256(Path(recoder.__file__).read_bytes()),
    }
    lines = [
        "/* GENERATED: estimator SYNTHETIC weights, NOT a packed LLM model. */",
        "#ifndef LLAMA_Q8_FIXTURES_GENERATED_H",
        "#define LLAMA_Q8_FIXTURES_GENERATED_H", '#include "nn.h"',
        '#include "mico_nn.h"',
        "#ifndef QUANTIZED", '#error "LLaMa W8 fixtures require QUANTIZED"', "#endif",
        "#if !defined(BNCFU_INT8_MATMUL) || BNCFU_INT8_MATMUL != 1",
        '#error "LLaMa packed fixtures require BNCFU_INT8_MATMUL=1"', "#endif",
        "#if !defined(MICO_BNCFU_Q8_OVERRIDE) || MICO_BNCFU_Q8_OVERRIDE != 1",
        '#error "LLaMa packed fixtures require the BNCFU Q8 override"', "#endif",
        f"#if !defined(VLEN) || VLEN != {vlen}",
        '#error "LLaMa packed fixture VLEN mismatch"', "#endif",
        f"#if !defined(BNCFU_WITH_Q2) || BNCFU_WITH_Q2 != {int(not ternary)}",
        '#error "LLaMa packed fixture BNCFU_WITH_Q2 format mismatch"', "#endif",
        f"#if !defined(MICO_ALIGN) || MICO_ALIGN < {alignment} || MICO_ALIGN % {alignment} != 0",
        '#error "LLaMa packed fixture blob must be vector aligned"', "#endif",
        "#ifdef USE_ALT_LAYOUT", '#error "LLaMa packed fixtures require [N,K] layout"', "#endif",
        f"#define LLAMA_Q8_FIXTURE_COUNT {len(fixtures)}",
        f"#define LLAMA_Q8_FIXTURE_VLEN {vlen}",
        f"#define LLAMA_Q8_FIXTURE_FORMAT_ID {1 if ternary else 2}",
        f'#define LLAMA_Q8_FIXTURE_FORMAT "{format_name}"',
        f'#define LLAMA_Q8_FIXTURE_BLOB_SHA256 "{metadata["blob_sha256"]}"',
        f'#define LLAMA_Q8_FIXTURE_MODEL_SHA256 "{metadata["model_sha256"]}"',
        f'#define LLAMA_Q8_FIXTURE_QSCHEME_SHA256 "{metadata["qscheme_sha256"]}"',
    ]
    for name in _CONFIG_FIELDS:
        lines.append(f"#define LLAMA_Q8_FIXTURE_MODEL_{name.upper()} {model['config'][name]}")
    lines += [
        f'INCLUDE_FILE(".rodata", "{path}", llama_q8_fixture_blob);',
        "extern const uint8_t llama_q8_fixture_blob_data[];",
        "typedef struct {",
        "    int n; int d; size_t packed_bytes; const qbyte *data;",
        "} LlamaQ8Fixture;",
        "static const LlamaQ8Fixture llama_q8_fixtures[] = {",
    ]
    for f in fixtures:
        lines.append("    { .n = %d, .d = %d, .packed_bytes = %du, "
                     ".data = (const qbyte *)(llama_q8_fixture_blob_data + %du) },"
                     % (f["n"], f["d"], f["packed_bytes"], f["offset"]))
    lines += ["};", "static const uint8_t llama_q8_fixture_qscheme[] = {"]
    raw_qscheme = [byte for pair in model["qscheme"] for byte in pair]
    for offset in range(0, len(raw_qscheme), 28):
        lines.append("    " + ", ".join(map(str, raw_qscheme[offset:offset + 28])) + ",")
    lines += ["};", "#endif", ""]
    header = "\n".join(lines)
    metadata["header_sha256"] = _sha256(header.encode("utf-8"))
    return header, packed_blob, metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="generated C header")
    parser.add_argument("--binary", type=Path, required=True, help="packed synthetic blob")
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--vlen", type=int, required=True)
    parser.add_argument("--qtype", choices=("1.5b", "2b"), required=True)
    args = parser.parse_args(argv)
    try:
        paths = [args.model.resolve(), args.output.resolve(), args.binary.resolve()]
        if args.metadata is not None:
            paths.append(args.metadata.resolve())
        if len(set(paths)) != len(paths):
            raise ValueError("input and output paths must be distinct")
        header, blob, metadata = generate_fixtures(
            args.model.read_bytes(), vlen=args.vlen, qtype=args.qtype,
            binary_path=str(args.binary.resolve()))
        for path in (args.output, args.binary, args.metadata):
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(header, encoding="utf-8")
        args.binary.write_bytes(blob)
        if args.metadata is not None:
            args.metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
