"""Read-only, fail-closed validation of verified INT8 decode estimator points.

Synthetic kernel scaling is not full inference or FP32 equivalence. No tools,
compiler discovery, simulation, or experiment-directory imports are performed.
The original C prefill phase remains a required part of each complete log.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import struct
import sys

TOOLS = Path(__file__).resolve().parent
VEXII = TOOLS.parent
MODEL_NAMES = ("llama3m_w2a8", "llama28m_w2a8")
FIELDS = ("total", "qmatmul", "quant", "fmatmul", "attention", "softmax",
          "rmsnorm", "rope", "kv_quant", "swiglu", "residual", "lm_head")
CONFIG_FIELDS = ("dim", "hidden_dim", "n_layers", "n_heads", "n_kv_heads", "vocab_size", "seq_len")
PROFILES = ("PREFILL_PROFILE", "PREFILL_PER_TOKEN_PROFILE", "DECODE_PROFILE",
            "DECODE_PER_TOKEN_PROFILE", "TOTAL_ESTIMATE")
CLOCK_HZ = 500_000_000
ANSI = re.compile(r"\x1b\[[0-9;]*m")
SPEED = re.compile(r"\[Info\]\s*Simulation speed\s*:[^\r\n]*(?:\r?\n)?")
ERRORS = re.compile(r"\[error\]|\bFAILURE\b|\bSimFailure\b|Simulation failed|Exception in thread|"
                    r"Nonzero exit code returned|ELF did not reach pass/fail|UART FRAME ERROR|"
                    r"MISMATCH|\bassert(?:ion)?\b|status=FAIL", re.I)


class ValidationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ValidationError(message)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_CANONICAL = None


def normalize(text):
    """Use the existing paper-log parser, including token-preserving speed removal."""
    global _CANONICAL
    if _CANONICAL is None:
        _CANONICAL = load_module(TOOLS / "parse_llama_perf_est.py", "_comparison_canonical_parser")
    return _CANONICAL.normalize(text)


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest_bytes(Path(path).read_bytes())


def read_json(path):
    def unique_pairs(pairs):
        obj = {}
        for key, value in pairs:
            require(key not in obj, f"Duplicate JSON key {key}: {path}")
            obj[key] = value
        return obj
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_pairs)


def body_counts(config):
    d, h, layers = (config[k] for k in ("dim", "hidden_dim", "n_layers"))
    result = Counter()
    result[(d, d, 2, 8)] += 4 * layers
    result[(d, h, 2, 8)] += 2 * layers
    result[(h, d, 2, 8)] += layers
    return result


def parse_pairs(line, tag, fields, strings=()):
    if tag:
        require(line.startswith(tag + " "), f"Malformed record {tag}: {line}")
        line = line[len(tag) + 1:]
    tokens = line.split()
    require(len(tokens) == len(fields), f"Wrong field count in {tag or 'benchmark'}: {line}")
    values = {}
    for token in tokens:
        require(token.count("=") == 1, f"Malformed field in {tag}: {token}")
        key, value = token.split("=", 1)
        require(key in fields and key not in values, f"Unknown/duplicate field in {tag}: {token}")
        if key not in strings:
            require(re.fullmatch(r"[0-9]+", value) is not None, f"Noninteger field in {tag}: {token}")
            value = int(value)
        values[key] = value
    require(set(values) == set(fields), f"Missing field in {tag}")
    return values


def validate_log(text, config, mode, model_path, model_sha, blob_sha=None, *, length=64, case="best"):
    _check_point(MODEL_NAMES[0], length, case)
    benchmark = dict(PREFILL_LEN=length, DECODE_STEPS=1, DECODE_CONTEXT_LEN=length,
                     PREFILL_LM_HEADS=1, PROFILE_REPEATS=1)
    position = driver().attention_pos_for_case(length, 32, case)
    """Validate one completed UART/sbt log independently of driver parse_log()."""
    require(mode in (0, 1), "Mode must be 0 or 1")
    require(set(config) == set(CONFIG_FIELDS), "Unexpected model config fields")
    require(config["n_heads"] == config["n_kv_heads"], "This experiment requires equal Q/KV heads")
    require(config["vocab_size"] == 4096, "This experiment requires a 4096-way head")
    require(text.endswith("\n"), "Log has an unterminated trailing partial line")
    transport = SPEED.sub("", ANSI.sub("", text))
    require(ERRORS.search(transport) is None, "Simulator/UART/assertion error in log")
    raw_lines, lines = transport.splitlines(), normalize(text).splitlines()
    require(len(raw_lines) == len(lines), "Canonical normalization changed line correspondence")
    successes = [i for i, line in enumerate(raw_lines) if "[success]" in line]
    require(len(successes) == 1, "Expected one final sbt success")
    success = successes[0]
    require(re.fullmatch(r"\[success\]\s+Total time:\s+.+", raw_lines[success].strip()) is not None,
            "Malformed final success record")
    require(all(not line.strip() for line in raw_lines[success + 1:]), "Trailing data after final success")
    done = [i for i, line in enumerate(lines) if "[Done] Simulation done" in line]
    require(len(done) == 1 and done[0] < success, "Expected one Done before final success")
    require(re.fullmatch(r"(?:\[Info\]\s*)?\[Done\] Simulation done(?: in [0-9.]+ ms)?", lines[done[0]].strip()) is not None,
            "Malformed simulation completion")
    for value in lines[done[0] + 1:success]:
        line = value.strip()
        require(not line or line.startswith(("[Info]", "[Progress]", "[Runtime]", "[Warning]")),
                f"Unexpected/partial data between Done and final success: {line}")
    records = defaultdict(list)
    numeric = {"MODEL_CONFIG": CONFIG_FIELDS,
               "MATMUL_SAMPLE": ("n", "d", "wq", "aq", "total", "qmatmul", "quant", "fmatmul"),
               "PREFILL_RAW": ("tokens", "attention_pos", "lm_heads", "layer_count", "kv_quant_events"),
               "DECODE_RAW": ("tokens", "attention_pos", "lm_heads", "layer_count", "kv_quant_events"),
               **{name: FIELDS for name in PROFILES}}
    strings = {"LLAMA_Q8_FIXTURE_VERIFY": (("n", "d", "elements", "status", "format"), ("status", "format")),
               "LLAMA_Q8_FIXTURE_FORMAT": (("format", "vlen", "count", "blob_sha256", "model_sha256"),
                                            ("format", "blob_sha256", "model_sha256"))}
    tags = tuple(numeric) + tuple(strings) + ("MiCo LLaMa", "LLAMA2_BIN", "PREFILL_LEN", "PROFILE_SINK", "LLAMA_KIVI_BNCFU_PROFILE")
    title_positions = [i for i, line in enumerate(lines) if line.strip() == "MiCo LLaMa Performance Estimate"]
    require(len(title_positions) == 1, "Expected one full program title")
    title = title_positions[0]
    for i, value in enumerate(lines):
        line = value.strip()
        if not line:
            continue
        tag = next((tag for tag in tags if line.startswith(tag)), None)
        if tag is None:
            require(not line.startswith(("MATMUL_", "MODEL_CONFIG", "LLAMA_Q8_FIXTURE_", "PREFILL_",
                                         "DECODE_", "TOTAL_", "PROFILE_", "LLAMA2_BIN", "MiCo LLaMa")),
                    f"Malformed extra program record: {line}")
            if title < i < done[0]:
                require(line.startswith(("[Info]", "[Progress]", "[Runtime]", "[Warning]")),
                        f"Unknown or partial UART record: {line}")
            continue
        require(title <= i < done[0], f"Program record outside program interval: {line}")
        if tag in numeric:
            values = parse_pairs(line, tag, numeric[tag])
        elif tag in strings:
            fields, string_fields = strings[tag]
            values = parse_pairs(line, tag, fields, string_fields)
        elif tag == "MiCo LLaMa":
            require(line == "MiCo LLaMa Performance Estimate", "Malformed program title")
            values = line
        elif tag == "LLAMA2_BIN":
            require(line == f"LLAMA2_BIN={model_path}", "Raw model metadata path mismatch")
            values = str(model_path)
        elif tag == "PREFILL_LEN":
            values = parse_pairs(line, "", tuple(benchmark))
        elif tag == "PROFILE_SINK":
            require(re.fullmatch(r"PROFILE_SINK=-?[0-9]+(?:\.[0-9]+)?", line) is not None, "Malformed/nonfinite profile sink")
            values = float(line.split("=", 1)[1])
            require(math.isfinite(values), "Nonfinite sink")
        else:
            fields = ("total", "q_quant", "hist_score", "float_score", "softmax", "hist_output", "float_output", "group_size")
            values = parse_pairs(line, tag, fields)
            require(values["group_size"] == 32, "KIVI profile group-size mismatch")
        records[tag].append((i, values))

    def one(name):
        require(len(records[name]) == 1, f"Expected singleton {name}, got {len(records[name])}")
        return records[name][0]

    title_i, _ = one("MiCo LLaMa")
    path_i, _ = one("LLAMA2_BIN")
    bench_i, bench = one("PREFILL_LEN")
    cfg_i, cfg = one("MODEL_CONFIG")
    require(bench == benchmark, "Benchmark point mismatch")
    require(cfg == config, "Model config differs from frozen metadata")
    require(title_i < path_i < bench_i < cfg_i, "Program metadata ordering mismatch")
    expected_format = "bncfu-ternary3-v1" if mode else "raw-int8"
    verifies = records["LLAMA_Q8_FIXTURE_VERIFY"]
    require(len(verifies) == 1, "Expected exactly one head fixture verification")
    verify_i, verify = verifies[0]
    require(verify == dict(n=cfg["dim"], d=4096, elements=4096, status="PASS", format=expected_format),
            "Fixture verification shape/elements/status/format mismatch")
    require(cfg_i < verify_i, "Fixture verification precedes metadata")
    if mode:
        format_i, fmt = one("LLAMA_Q8_FIXTURE_FORMAT")
        require(blob_sha is not None and re.fullmatch(r"[0-9a-f]{64}", blob_sha), "Missing packed blob identity")
        require(fmt == dict(format=expected_format, vlen=256, count=1, blob_sha256=blob_sha, model_sha256=model_sha),
                "Packed fixture format metadata mismatch")
        require(cfg_i < format_i < verify_i, "Packed metadata ordering mismatch")
    else:
        require(not records["LLAMA_Q8_FIXTURE_FORMAT"], "Raw mode unexpectedly reports a packed blob")
    counts = body_counts(cfg)
    head_key = (cfg["dim"], 4096, 8, 8)
    expected_keys = set(counts) | {head_key}
    samples = {}
    for i, sample in records["MATMUL_SAMPLE"]:
        key = tuple(sample[k] for k in ("n", "d", "wq", "aq"))
        require(key in expected_keys and key not in samples, f"Unknown/duplicate MatMul key {key}")
        require(sample["total"] > 0 and sample["qmatmul"] > 0, f"Nonpositive MatMul cycles {key}")
        require(sample["total"] >= sum(sample[k] for k in ("qmatmul", "quant", "fmatmul")),
                f"MatMul timer components exceed sample total {key}")
        require(sample["fmatmul"] == 0, "Quantized sample unexpectedly uses FP32 MatMul")
        require(verify_i < i, "Late fixture verification after measured MatMul")
        samples[key] = sample
    require(set(samples) == expected_keys, "Incomplete unique MatMul coverage")
    for i, _ in records["LLAMA_KIVI_BNCFU_PROFILE"]:
        require(verify_i < i, "Late fixture verification after attention timing")
    raw = {}
    for phase, tokens in (("PREFILL", length), ("DECODE", 1)):
        index, values = one(phase + "_RAW")
        require(values == dict(tokens=tokens, attention_pos=position, lm_heads=1,
                               layer_count=cfg["n_layers"],
                               kv_quant_events=(length // 32 - 1 if phase == "PREFILL" else 1)), f"Wrong {phase} RAW metadata")
        raw[phase] = (index, values)
    require(max(i for i, _ in records["MATMUL_SAMPLE"]) < raw["PREFILL"][0] < raw["DECODE"][0],
            "MatMul/RAW ordering mismatch")
    profiles = {name: one(name)[1] for name in PROFILES}
    indices = [one(name)[0] for name in PROFILES]
    require(raw["DECODE"][0] < indices[0] and indices == sorted(indices), "Profile ordering mismatch")
    sink_i, sink = one("PROFILE_SINK")
    require(indices[-1] < sink_i < done[0] < success, "Incomplete profile/sink/completion ordering")
    head = samples[head_key]
    qbody = sum(samples[key]["qmatmul"] * count for key, count in counts.items())
    total_body = sum(samples[key]["total"] * count for key, count in counts.items())
    for phase, tokens in (("PREFILL", length), ("DECODE", 1)):
        per_token, total = profiles[phase + "_PER_TOKEN_PROFILE"], profiles[phase + "_PROFILE"]
        require(per_token["total"] > 0, f"Nonpositive {phase} total")
        require(per_token["qmatmul"] == qbody + head["qmatmul"] // tokens,
                f"Wrong {phase} QMatMul multiplicity or head averaging")
        require(per_token["lm_head"] == head["total"] // tokens, f"Wrong {phase} full-linear head averaging")
        require(per_token["total"] >= total_body + head["total"] // tokens, f"{phase} total below measured linear work")
        for field in FIELDS:
            require(total[field] == per_token[field] * tokens, f"{phase} per-token/phase sum mismatch: {field}")
            require(per_token[field] <= per_token["total"], f"{phase} component exceeds total: {field}")
    for field in FIELDS:
        require(profiles["TOTAL_ESTIMATE"][field] == profiles["PREFILL_PROFILE"][field] + profiles["DECODE_PROFILE"][field],
                f"TOTAL_ESTIMATE sum mismatch: {field}")
    return dict(profile_sink=sink, actual_decode_position=position, config=cfg, profiles=profiles, samples=[samples[key] for key in sorted(samples)],
                fixture_format=expected_format, verified_integer_output_elements=4096,
                native_validation_is_separate=True, metrics=metrics(profiles, head))


def metrics(profiles, head):
    p, d = (profiles[name] for name in ("PREFILL_PER_TOKEN_PROFILE", "DECODE_PER_TOKEN_PROFILE"))
    amort = d["total"] - d["kv_quant"] * 31 / 32
    require(amort > 0, "Nonpositive historical group-32 amortized decode cycles")
    return dict(prefill_cycles_per_token=p["total"], decode_raw_cycles_per_token=d["total"],
                prefill_tokens_per_second=CLOCK_HZ / p["total"],
                decode_raw_tokens_per_second=CLOCK_HZ / d["total"],
                decode_group32_amortized_cycles_per_token=amort,
                decode_group32_amortized_tokens_per_second=CLOCK_HZ / amort,
                head_pure_qmatmul_cycles=head["qmatmul"], head_full_linear_cycles=head["total"],
                prefill_head_full_linear_cycles_per_token=p["lm_head"],
                decode_head_full_linear_cycles_per_token=d["lm_head"],
                prefill_non_head_cycles_per_token=p["total"] - p["lm_head"],
                decode_non_head_cycles_per_token=d["total"] - d["lm_head"])


def raw_model_metadata(data, expected):
    require(len(data) == expected["bytes"] and digest_bytes(data) == expected["sha256"], "Original raw model identity mismatch")
    require(len(data) >= 256 and struct.unpack_from("<II", data) == (0x616B3432, 1), "Invalid raw model header")
    cfg = dict(zip(CONFIG_FIELDS, struct.unpack_from("<7i", data, 8)))
    require(cfg == expected["config"] and all(value > 0 for value in cfg.values()), "Independent raw config mismatch")
    d, layers = cfg["dim"], cfg["n_layers"]
    offset = 256 + 4 * (2 * layers * d + d)
    qscheme = data[offset:offset + 14 * layers]
    require(qscheme == bytes([2, 8]) * (7 * layers), "Body qscheme must be exactly W2A8 for all seven operations/layers")
    params = layers * (2*d*d + 2*d*(d*cfg["n_kv_heads"]//cfg["n_heads"]) + 3*d*cfg["hidden_dim"])
    params += (2*layers + 1)*d + cfg["vocab_size"]*d
    require(params == expected["unique_tied_parameters"], "Unique tied parameter count mismatch")
    return dict(config=cfg, qscheme_sha256=digest_bytes(qscheme), qscheme_offset=offset,
                unique_tied_parameters=params)



_CONFIG = ('dim', 'hidden_dim', 'n_layers', 'n_heads', 'n_kv_heads', 'vocab_size', 'seq_len')
_EXTERNAL_HASHES = ('model_sha256', 'qscheme_sha256', 'config_qscheme_sha256',
                    'generator_sha256', 'recoder_sha256', 'header_sha256')
_PATTERN = 'rawW[i] = ((i * 17) % 127) - 63; global contiguous row-major i'
_PURPOSE = 'llama2_perf_est synthetic W8A8 only; not full-model inference'
_MAX_SIZE = 0xFFFFFFFF
_LANES = 32
_PLANES = (1, 3, 9, 27, 81, 243)
_DIGITS = (0, 1, None, -1)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(mapping, key, minimum=0, maximum=_MAX_SIZE):
    value = mapping.get(key)
    _require(type(value) is int and minimum <= value <= maximum,
             f'Invalid integer metadata: {key}')
    return value


def _hash(mapping, key):
    value = mapping.get(key)
    _require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None,
             f'Invalid SHA256 metadata: {key}')
    return value


def verify_ternary3_blob(blob: bytes, packing: dict) -> dict:
    """Check every packed coefficient against the independent global pattern.

    Raises ValueError on any discrepancy, never returns partial success. This
    function checks hashes for bytes it actually has: the whole blob, each packed
    fixture, and each independently reconstructed signed-INT8 raw fixture.
    External model/header/source/qscheme hashes are syntax-checked identities,
    not verified content: callers must bind those to their archived raw inputs.
    Complete W8-key coverage also needs the external qscheme; this API checks
    exact blob coverage, unique config-legal keys, and mandatory LM-head presence.
    """
    _require(type(blob) is bytes, 'blob must be bytes')
    _require(type(packing) is dict, 'packing must be a dictionary')
    if 'version' in packing:
        _require(_integer(packing, 'version', 1) == 1, 'Unsupported fixture metadata version')
    _require(packing.get('purpose') == _PURPOSE, 'Not a synthetic estimator fixture manifest')
    _require(packing.get('pattern') == _PATTERN, 'Unsupported synthetic global weight pattern')
    _require(packing.get('format') == 'bncfu-ternary3-v1', 'Unsupported packed format')
    _require(packing.get('qtype') == '1.5b', 'Only Q1.58 qtype 1.5b is supported')
    _require(_integer(packing, 'vlen', 1) == 256, 'VLEN mismatch: expected 256')
    _require(_integer(packing, 'planes', 1) == 6, 'Plane count mismatch: expected six')
    _require(_integer(packing, 'alignment', 1) == _LANES, 'Alignment mismatch: expected 32 bytes')
    _require(len(blob) <= _MAX_SIZE and _integer(packing, 'blob_bytes') == len(blob),
             'Blob byte capacity mismatch')
    actual_blob_hash = hashlib.sha256(blob).hexdigest()
    _require(actual_blob_hash == _hash(packing, 'blob_sha256'), 'Blob SHA256 mismatch')
    identities = {key: _hash(packing, key) for key in _EXTERNAL_HASHES}

    config = packing.get('model_config')
    _require(type(config) is dict and set(config) == set(_CONFIG), 'Invalid model configuration fields')
    config = {key: _integer(config, key, 1, 0x7FFFFFFF) for key in _CONFIG}
    dim, hidden, layers, heads, kv_heads, vocab, seq = (config[key] for key in _CONFIG)
    _require(dim % heads == 0 and heads % kv_heads == 0 and (dim // heads) % 2 == 0,
             'Invalid model head dimensions')
    quantities = (dim * hidden, vocab * dim, layers * seq * dim,
                  (layers * dim * 2 + dim) * 4, layers * 14)
    _require(all(value <= _MAX_SIZE for value in quantities), 'Model dimensions overflow RV32 size_t')
    qscheme_offset = 256 + quantities[3]
    qscheme_bytes = quantities[4]
    _require(qscheme_offset + qscheme_bytes <= _MAX_SIZE, 'Metadata offsets overflow RV32 size_t')
    # The frozen exporter omits these external-input bookkeeping fields. If a
    # caller adds them, validate them; never pretend their absent bytes were read.
    for key, expected in (('qscheme_offset', qscheme_offset), ('qscheme_bytes', qscheme_bytes)):
        if key in packing:
            _require(_integer(packing, key) == expected, 'Qscheme offset/byte capacity mismatch')
    if 'model_bytes' in packing:
        _require(_integer(packing, 'model_bytes') >= qscheme_offset + qscheme_bytes,
                 'Model metadata capacity is truncated')
    kv_dim = (dim // heads) * kv_heads
    allowed = {(dim, dim), (dim, kv_dim), (dim, hidden), (hidden, dim), (dim, vocab)}

    fixtures = packing.get('fixtures')
    _require(type(fixtures) is list and bool(fixtures), 'Missing fixture records')
    if 'fixture_count' in packing:
        _require(_integer(packing, 'fixture_count', 1) == len(fixtures), 'Fixture count mismatch')
    seen = set()
    cursor = 0
    descriptors = []
    # Validate all ranges before decoding. Exact canonical coverage forbids
    # unaccounted prefixes, inter-fixture gaps, overlaps, and appended bytes.
    for index, fixture in enumerate(fixtures):
        _require(type(fixture) is dict, f'Invalid fixture record {index}')
        n = _integer(fixture, 'n', 1, 0x7FFFFFFF)  # Logical reduction K.
        d = _integer(fixture, 'd', 1, 0x7FFFFFFF)  # Logical output rows N.
        _require(n % _LANES == 0, f'Fixture {index}: K is not VLEN256 lane-aligned')
        _require(type(fixture.get('shape')) is list and
                 len(fixture['shape']) == 2 and
                 all(type(value) is int for value in fixture['shape']) and
                 fixture['shape'] == [d, n], f'Fixture {index}: logical [N,K] shape mismatch')
        _require((n, d) in allowed, f'Fixture {index}: shape is not a model matmul key')
        _require((n, d) not in seen, f'Fixture {index}: duplicate matmul key')
        seen.add((n, d))
        _require(_integer(fixture, 'wq', 1) == 8 and _integer(fixture, 'aq', 1) == 8,
                 f'Fixture {index}: expected W8A8')
        if 'pattern' in fixture:
            _require(fixture.get('pattern') == _PATTERN, f'Fixture {index}: pattern mismatch')
        _require(fixture.get('symbol') == 'llama_q8_fixture_blob_data',
                 f'Fixture {index}: unexpected blob symbol')
        _require(fixture.get('roundtrip_exact') is True, f'Fixture {index}: exporter marked invalid')
        offset = _integer(fixture, 'offset')
        packed_size = _integer(fixture, 'packed_bytes', 1)
        raw_size = _integer(fixture, 'raw_bytes', 1)
        slots = (n // _LANES) * 6
        row_bytes = ((slots + 3) // 4) * _LANES
        _require(n * d <= _MAX_SIZE and d * row_bytes <= _MAX_SIZE,
                 f'Fixture {index}: dimensions overflow RV32 size_t')
        _require(raw_size == n * d and packed_size == d * row_bytes,
                 f'Fixture {index}: raw or packed stride/capacity mismatch')
        if 'row_bytes' in fixture:
            _require(_integer(fixture, 'row_bytes', 1) == row_bytes,
                     f'Fixture {index}: row stride mismatch')
        _require(offset % _LANES == 0, f'Fixture {index}: unaligned offset')
        _require(offset == cursor, f'Fixture {index}: gap, overlap, or noncanonical order')
        _require(offset <= len(blob) and packed_size <= len(blob) - offset,
                 f'Fixture {index}: packed data out of bounds')
        raw_digest = _hash(fixture, 'raw_sha256')
        packed_digest = _hash(fixture, 'packed_sha256')
        cursor = offset + packed_size
        descriptors.append((index, n, d, offset, slots, row_bytes, packed_size, raw_digest, packed_digest))
    _require(cursor == len(blob), 'Blob contains unaccounted trailing bytes')
    _require((dim, vocab) in seen, 'Mandatory synthetic LM-head fixture is missing')

    view = memoryview(blob)
    results = []
    total_coefficients = 0
    total_padding = 0
    for index, n, d, offset, slots, row_bytes, packed_size, raw_digest, packed_digest in descriptors:
        actual_packed_hash = hashlib.sha256(view[offset:offset + packed_size]).hexdigest()
        _require(actual_packed_hash == packed_digest, f'Fixture {index}: packed SHA256 mismatch')
        raw_hasher = hashlib.sha256()
        # The mapping is derived independently from the documented vector slot
        # layout: four 2-bit planes share one 32-byte vector. Each plane contains
        # 32 coefficients, four 2-bit codes per byte, least-significant lane first.
        addresses = []
        for k in range(n):
            block, lane = divmod(k, _LANES)
            locations = []
            for plane in range(6):
                slot = block * 6 + plane
                locations.append((slot // 4) * _LANES + (slot % 4) * (_LANES // 4) + lane // 4)
            addresses.append((locations, 2 * (lane % 4)))
        used_row_bytes = slots * (_LANES // 4)
        for row in range(d):
            row_base = offset + row * row_bytes
            padding = view[row_base + used_row_bytes:row_base + row_bytes]
            _require(not any(padding), f'Fixture {index}, row {row}: nonzero unused plane slots')
            total_padding += len(padding)
            decoded_row = bytearray(n)
            global_base = row * n
            for k, (locations, shift) in enumerate(addresses):
                decoded = 0
                for plane, (location, power) in enumerate(zip(locations, _PLANES)):
                    code = (view[row_base + location] >> shift) & 3
                    digit = _DIGITS[code]
                    if digit is None:
                        raise ValueError(f'Fixture {index}, row {row}, K={k}, plane {plane}: invalid ternary code 10')
                    decoded += digit * power
                expected = (((global_base + k) * 17) % 127) - 63
                if decoded != expected:
                    raise ValueError(f'Fixture {index}, row {row}, K={k}: coefficient {decoded} != synthetic {expected}')
                decoded_row[k] = decoded & 255
            raw_hasher.update(decoded_row)
        actual_raw_hash = raw_hasher.hexdigest()
        _require(actual_raw_hash == raw_digest, f'Fixture {index}: independent raw SHA256 mismatch')
        coefficients = n * d
        total_coefficients += coefficients
        results.append({'n': n, 'd': d, 'shape': [d, n], 'offset': offset,
                        'row_bytes': row_bytes, 'packed_bytes': packed_size,
                        'coefficients_checked': coefficients,
                        'raw_sha256': actual_raw_hash, 'packed_sha256': actual_packed_hash,
                        'zero_padding_bytes_checked': d * (row_bytes - used_row_bytes)})
    return {'validation_passed': True, 'format': 'bncfu-ternary3-v1',
            'qtype': '1.5b', 'vlen': 256, 'planes': 6,
            'scope': 'synthetic-estimator-fixtures-not-actual-model-weights-or-full-inference',
            'fixture_count': len(results), 'coefficients_checked': total_coefficients,
            'ternary_digit_codes_checked': total_coefficients * 6,
            'packed_bytes_checked': len(blob), 'zero_padding_bytes_checked': total_padding,
            'blob_sha256': actual_blob_hash, 'model_config': config, 'fixtures': results,
            'exact_blob_coverage_verified': True, 'mandatory_head_present': True,
            'external_identity_hashes': identities,
            'external_identity_contents_verified': False,
            'complete_qscheme_key_coverage_verified': False}

def elf_span(data, symbols, start_name, end_name):
    require(data[:7] == b"\x7fELF\x01\x01\x01", "Expected ELF32 little-endian")
    require(struct.unpack_from("<H", data, 18)[0] == 243, "Expected RISC-V ELF")
    require(start_name in symbols and end_name in symbols, f"Missing embedded-byte symbols {start_name}/{end_name}")
    start, end = symbols[start_name][0], symbols[end_name][0]
    require(end > start, f"Empty/reversed embedded span {start_name}")
    phoff = struct.unpack_from("<I", data, 28)[0]
    phentsize, phnum = struct.unpack_from("<HH", data, 42)
    require(phentsize >= 32 and phoff + phentsize*phnum <= len(data), "Invalid ELF program headers")
    for index in range(phnum):
        ptype, offset, vaddr, _, size, _, _, _ = struct.unpack_from("<8I", data, phoff + index*phentsize)
        if ptype == 1 and vaddr <= start < end <= vaddr + size:
            begin = offset + start - vaddr
            require(begin + end - start <= len(data), "ELF embedded span outside file")
            return data[begin:begin + end - start]
    raise ValidationError(f"Embedded span not wholly in a file-backed PT_LOAD: {start_name}")




_DRIVER = None


def driver():
    """Load only the portable production driver, never an experiment module."""
    global _DRIVER
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    if _DRIVER is None:
        _DRIVER = load_module(TOOLS / "bncfu_e2e_llama_benchmark.py", "_decode_int8_driver")
    return _DRIVER


def _check_point(model, length, case):
    require(model in MODEL_NAMES, "Unsupported real W2A8 model")
    require(type(length) is int and length in (64, 128, 192), "Unsupported decode length")
    require(case in ("best", "worst"), "Unsupported attention case")


def point_args(model: str, length: int, case: str) -> argparse.Namespace:
    """Fully configured driver arguments; the runner supplies out_dir."""
    _check_point(model, length, case)
    args = argparse.Namespace(models=model, no_quantized_weights=False,
        hardware_preset="ablation_large", only_hardware=["bncfu_256_quant64"],
        variants="kivi_bncfu", compare_mode="ablation", benchmark_preset="single",
        prefill_len=length, decode_context_len=length, decode_steps=1,
        prefill_lm_heads=1, profile_repeats=1, kv_group_size=32, case=case,
        corner_name=f"l{length}_{case}", extra_cflag=None, bncfu_int8_matmul=1,
        verify_q8_fixtures=True, force_build=True, force_sim=True,
        dry_run=False, keep_going=False)
    d = driver()
    d.configure_int8_matmul(args, d.select_hardware(args), d.select_variants(args.variants))
    return args


REAL_MODELS = {
    "llama3m_w2a8": dict(sha256="c5e0b8e7bb27685e40637df4953cdb33bde098daeecbf88aff06878392ff65ab",
        bytes=1750572, unique_tied_parameters=3804416,
        config=dict(zip(CONFIG_FIELDS, (256, 256, 6, 8, 8, 4096, 256)))),
    "llama28m_w2a8": dict(sha256="cfd6a62f07ff81ee5a8d90a0b5fb9b43154ba32b94014fa8182a150a221f077a",
        bytes=8555108, unique_tied_parameters=27795968,
        config=dict(zip(CONFIG_FIELDS, (512, 1408, 8, 8, 8, 4096, 256)))),
}


def elf_symbols(data):
    """Read ELF32 SYMTAB bindings directly, retaining required strong symbols."""
    require(len(data) >= 52 and data[:7] == b"\x7fELF\x01\x01\x01", "Expected ELF32 little-endian")
    require(struct.unpack_from("<HH", data, 16) == (2, 243), "Expected RISC-V executable")
    offset = struct.unpack_from("<I", data, 32)[0]
    size, count = struct.unpack_from("<HH", data, 46)
    require(size >= 40 and count > 0 and offset + size * count <= len(data), "Invalid ELF section table")
    sections = [struct.unpack_from("<10I", data, offset + i * size) for i in range(count)]
    symbols = {}
    tables = 0
    for section in sections:
        if section[1] != 2:
            continue
        tables += 1
        start, length, link, entsize = section[4], section[5], section[6], section[9]
        require(entsize == 16 and length % entsize == 0 and start + length <= len(data), "Invalid ELF symbol table")
        require(link < count and sections[link][1] == 3, "Invalid ELF string table link")
        strings = sections[link]
        require(strings[4] + strings[5] <= len(data), "Truncated ELF strings")
        names = data[strings[4]:strings[4] + strings[5]]
        for i in range(start, start + length, entsize):
            name, value, _, info, _, shndx = struct.unpack_from("<IIIBBH", data, i)
            if not shndx:
                continue
            require(shndx < count or shndx == 0xfff1, "Invalid symbol section index")
            require(name < len(names), "Invalid ELF symbol name")
            end = names.find(b"\0", name)
            require(end >= name, "Unterminated ELF symbol name")
            text = names[name:end].decode("ascii")
            if not text:
                continue
            binding, kind = info >> 4, info & 15
            executable = shndx < count and bool(sections[shndx][2] & 4)
            code = "T" if binding == 1 and kind == 2 and executable else "W" if binding == 2 else "local"
            if text in symbols:
                require(text not in ("MiCo_Q8_MatMul", "llama_model_data", "llama_model_end")
                        and not text.startswith("llama_q8_fixture_blob"), "Duplicate required ELF symbol")
                continue
            symbols[text] = (value, code)
    require(tables == 1, "Expected exactly one ELF symbol table")
    return symbols


def _same(actual, expected, message):
    # bool/int equality must not silently certify malformed JSON evidence.
    require(type(actual) is type(expected) and actual == expected, message)


def _manifest(origin, manifest, args, model, d):
    hw, variant = d.select_hardware(args)[0], d.VARIANTS[args.variants]
    canonical = lambda value: json.loads(json.dumps(value))
    require(manifest["hardware"] == [canonical(asdict(hw))], "Manifest hardware mismatch")
    require(manifest["variants"] == [canonical(asdict(variant))], "Manifest variant mismatch")
    corner = dict(name=args.corner_name, prefill_len=args.prefill_len,
                  decode_context_len=args.decode_context_len, case=args.case)
    require(manifest["software_corners"] == [corner], "Manifest corner mismatch")
    models = manifest["models"]
    require(type(models) is list and models, "Missing manifest models")
    names = [item["name"] for item in models]
    require(len(names) == len(set(names)) and model in names and set(names) <= set(MODEL_NAMES), "Duplicate/unknown manifest model")
    expected_models = [dict(name=name, bin_path=str(d.resolve_model_path(name)), quantized_weights=True) for name in names]
    require(models == expected_models, "Manifest model identity mismatch")
    wanted = vars(args).copy()
    wanted.pop("corner_name")
    wanted.update(models=",".join(names), out_dir=str(origin))
    require(manifest["args"] == wanted, "Manifest run arguments mismatch")
    require(manifest["benchmark_scope"] == "estimator-only" and manifest["model_file_format"] == "raw-metadata"
            and manifest["q8_weight_format"] == "bncfu-ternary3-v1", "Manifest scope/format mismatch")
    require(manifest["commands"] == dict(script=str(TOOLS / "bncfu_e2e_llama_benchmark.py"), cwd=str(d.REPO_ROOT)), "Manifest driver identity mismatch")
    exports = [dict(model=name, paths=[str(p) for p in d.fixture_paths(d.LlamaCase(name, d.resolve_model_path(name)), origin, args)]) for name in names]
    require(manifest["fixture_exports"] == exports, "Manifest fixture exports mismatch")
    return hw, variant, names


def _artifacts(origin, case, hw, variant, args, row, d):
    artifact = d.artifact_variant_name(variant, args)
    elf = origin / "elfs" / f"{case.name}__{hw.name}__{artifact}.elf"
    log = origin / "logs" / case.name / hw.name / artifact / "sim.log"
    require(row["log"] == str(log.relative_to(origin)), "Declared log path mismatch")
    require(log.resolve().is_relative_to(origin) and elf.resolve().is_relative_to(origin), "Artifact escaped original output directory")
    build = read_json(elf.with_suffix(".elf.fixture.json"))
    signature = build["signature"]
    elf_hash = sha(elf)
    require(build["elf_sha256"] == elf_hash, "Archived ELF SHA mismatch")
    require(signature["source_sha256"] == d.source_fingerprints("build"), "Frozen build source fingerprints changed")
    require(signature["model_sha256"] == REAL_MODELS[case.name]["sha256"], "Build model hash mismatch")
    values = d.execution_make_vars(case, hw, variant, origin, args)
    require(signature["make_vars"] == values, "Original-origin execution make variables mismatch")
    copied = Path(values["MAIN"] + ".c")
    require(copied.resolve().is_relative_to(origin / "workspaces"), "MAIN escaped isolated workspace")
    require(sha(copied) == sha(d.SW / "llama2_perf_est.c"), "Copied C main differs from frozen producer")
    compiler = signature["compiler"]
    require(compiler["command"] == "riscv64-unknown-elf-gcc" and type(compiler["path"]) is str
            and Path(compiler["path"]).is_absolute(), "Invalid recorded compiler identity")
    require(sha(compiler["path"]) == compiler["sha256"], "Recorded compiler binary changed")
    sim = read_json(log.with_suffix(".log.fixture.json"))
    log_hash = sha(log)
    require(sim["log_sha256"] == log_hash, "Simulation log SHA mismatch")
    require(sim["signature"] == dict(elf_sha256=elf_hash, command=d.sim_command(hw, elf),
            source_sha256=d.source_fingerprints("sim")), "Simulator command/frozen source/ELF mismatch")
    require(d.fixture_export_valid(case, origin, args), "Fixture export validation failed")
    paths = d.fixture_paths(case, origin, args)
    require(signature["fixture_sha256"] == {p.name: sha(p) for p in paths}, "Build fixture hashes mismatch")
    packing = read_json(paths[2])
    require(row["fixture_blob_sha256"] == packing["blob_sha256"] == sha(paths[1])
            and row["fixture_header_sha256"] == packing["header_sha256"] == sha(paths[0]), "Declared fixture hash mismatch")
    blob = paths[1].read_bytes()
    coefficient_proof = verify_ternary3_blob(blob, packing)
    require(coefficient_proof["fixture_count"] == 1
            and coefficient_proof["coefficients_checked"] == REAL_MODELS[case.name]["config"]["dim"] * 4096,
            "Independent coefficient coverage mismatch")
    data = elf.read_bytes()
    symbols = elf_symbols(data)
    require(symbols.get("MiCo_Q8_MatMul", (None, None))[1] == "T", "Missing strong Q8 MatMul override")
    require(any("bncfu_ternary3_gemm" in name for name in symbols)
            and not any("bncfu_radix4_gemm" in name for name in symbols), "Wrong packed backend symbols")
    require(elf_span(data, symbols, "llama_model_data", "llama_model_end") == case.bin_path.read_bytes(), "ELF original raw-model bytes mismatch")
    require(elf_span(data, symbols, "llama_q8_fixture_blob_data", "llama_q8_fixture_blob_end") == blob, "ELF packed fixture bytes mismatch")
    return log, elf, log_hash, elf_hash, packing, compiler


def validate_point(origin: Path, model: str, length: int, case: str) -> dict:
    """Validate exactly one matching row in an ORIGINAL driver output directory.

    Every expected manifest row must exist once. This accepts the two-row old
    archive, but never accepts a duplicate key or an unrelated injected row.
    All artifacts are checked without modifying the original directory.
    """
    try:
        args = point_args(model, length, case)
        origin = Path(origin).resolve()
        d = driver()
        manifest = read_json(origin / "manifest.json")
        hw, variant, names = _manifest(origin, manifest, args, model, d)
        rows = read_json(origin / "results.json")
        require(type(rows) is list and len(rows) == len(names), "Result row count mismatch")
        keys = [(r["model"], r["software_corner"], r["hardware"], r["variant"], r["bncfu_int8_matmul"]) for r in rows]
        expected = {(name, args.corner_name, hw.name, variant.name, 1) for name in names}
        require(len(keys) == len(set(keys)) and set(keys) == expected, "Duplicate/unknown result point key")
        row = rows[keys.index((model, args.corner_name, hw.name, variant.name, 1))]
        model_case = d.LlamaCase(model, d.resolve_model_path(model))
        metadata = REAL_MODELS[model]
        raw_model_metadata(model_case.bin_path.read_bytes(), metadata)
        log, elf, log_hash, elf_hash, packing, compiler = _artifacts(origin, model_case, hw, variant, args, row, d)
        parsed = validate_log(log.read_text(), metadata["config"], 1, str(model_case.bin_path), metadata["sha256"],
                              packing["blob_sha256"], length=length, case=case)
        declared = d.parse_log(model_case, hw, variant, args, log, 0, 0)
        for key, wanted in declared.items():
            _same(row.get(key), wanted, f"Declared row mismatch: {key}")
        metrics = parsed["metrics"]
        output_metrics = {key: value for key, value in metrics.items()
                          if key.startswith("decode_raw_") or key.startswith("decode_group32_")
                          or key in ("head_pure_qmatmul_cycles", "head_full_linear_cycles")}
        position = parsed["actual_decode_position"]
        return dict(model=model, software_corner=args.corner_name, prefill_len=length,
            decode_context_len=length, actual_decode_position=position,
            effective_attention_tokens=position + 1, decode_float_tokens=position % 32 + 1,
            kv_group_size=32, bncfu_int8_matmul=1, q8_weight_format="bncfu-ternary3-v1",
            profile_sink=parsed["profile_sink"], fp32_equivalence="NOT_PROVEN",
            source_dir=str(origin), log_path=str(log), log_sha256=log_hash,
            elf_path=str(elf), elf_sha256=elf_hash, compiler_identity=dict(compiler), **output_metrics)
    except (OSError, KeyError, TypeError, IndexError, UnicodeError, struct.error) as error:
        raise ValidationError(f"Incomplete or malformed point evidence: {error}") from error
