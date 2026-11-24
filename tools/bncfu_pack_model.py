"""Offline, append-only BNCFU packing of generated MiCo Q8 linear weights.

Only the explicit generated Model/model_init/model_forward grammar is supported,
not arbitrary C. Unsupported or ambiguous input raises ValueError. No Torch is
imported. The raw binary is retained verbatim; only selected .data offsets in
its header change. A marker trailer prevents packing output again, even with
its original header. Existing low-bit weights, biases and scales stay put.

pack_model returns (header, binary, JSON-serializable metadata). raw_sha256 and
packed_sha256 cover ENTIRE input/output binaries, including padding and the
output marker. Per-weight hashes cover just their respective tensor bytes.
"""

from functools import lru_cache
import hashlib
import importlib.util
import math
from pathlib import Path
import re


_MARKER = "BNCFU_PACK_MODEL_V1"
_BINARY_MARKER = b"\0" + _MARKER.encode("ascii") + b"\0"
_IDENT = r"[A-Za-z_]\w*"
_INTEGER = r"(?:0|[1-9][0-9]*)"
_FLOAT = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?[fF]?"
_REF = re.compile(r"&\s*model\s*->\s*(" + _IDENT + r")")
_DATA = re.compile(r"\(\s*(qbyte|float)\s*\*\s*\)\s*\(\s*model_weight_data\s*\+\s*(" + _INTEGER + r")\s*\)")
_OPS = {"MiCo_bitlinear_f32": (2, 7), "MiCo_bitlinear3d_f32": (3, 7),
        "MiCo_bitconv1d_f32": (3, 11), "MiCo_bitconv2d_f32": (4, 11)}


@lru_cache(maxsize=1)
def _recoder():
    path = (Path(__file__).resolve().parents[1] / "sw/MiCo-Lib/targets/"
            "vexii_soc/bncfu/weight_recode.py")
    spec = importlib.util.spec_from_file_location("_bncfu_model_weight_recode", path)
    if spec is None or spec.loader is None:
        raise ValueError("BNCFU weight_recode.py is unavailable")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except OSError as error:
        raise ValueError("BNCFU weight_recode.py is unavailable") from error
    return module


def _mask(text):
    """Blank comments/string literals while retaining exact source positions."""
    out = list(text)
    i = 0
    while i < len(text):
        end = None
        if text.startswith("//", i):
            end = text.find("\n", i)
            end = len(text) if end < 0 else end
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            if end < 0:
                raise ValueError("unterminated C comment")
            end += 2
        elif text[i] in "\"'":
            quote, end = text[i], i + 1
            while end < len(text) and text[end] != quote:
                if text[end] == "\n":
                    raise ValueError("unterminated C literal")
                end += 2 if text[end] == "\\" else 1
            if end >= len(text):
                raise ValueError("unterminated C literal")
            end += 1
        if end is None:
            i += 1
        else:
            for j in range(i, end):
                if text[j] != "\n":
                    out[j] = " "
            i = end
    return "".join(out)


def _balanced_end(code, start, opening, closing):
    depth = 0
    for i in range(start, len(code)):
        if code[i] == opening:
            depth += 1
        elif code[i] == closing:
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("unmatched " + opening)


def _function(code, name):
    pattern = r"\bvoid\s+" + name + r"\s*\(\s*Model\s*\*\s*model\s*\)\s*\{"
    matches = list(re.finditer(pattern, code))
    if len(matches) != 1:
        raise ValueError("expected one generated " + name + "(Model* model)")
    start = matches[0].end()
    return start, _balanced_end(code, start - 1, "{", "}")


def _uint(text, context):
    if not re.fullmatch(_INTEGER, text):
        raise ValueError(context + " must be an explicit decimal integer")
    value = int(text)
    if value > 0xFFFFFFFF:
        raise ValueError(context + " exceeds target size_t")
    return value


def _directives(code):
    # No conditional layouts, macro-generated calls, or macro constants: only
    # the normal outer include guard and simple generated dataset defines.
    directives = list(re.finditer(r"^\s*#\s*(\w+)([^\n]*)", code, re.M))
    guards = [m for m in directives if m[1] == "ifndef"]
    ends = [m for m in directives if m[1] == "endif"]
    if len(guards) != 1 or len(ends) != 1:
        raise ValueError("expected one outer generated include guard")
    guard = guards[0][2].strip()
    if not re.fullmatch(_IDENT, guard) or guards[0] != directives[0] or ends[0] != directives[-1]:
        raise ValueError("unsupported preprocessor layout")
    if not any(m[1] == "define" and m[2].strip() == guard for m in directives):
        raise ValueError("missing include guard define")
    for m in directives:
        if m[1] not in ("ifndef", "endif", "include", "define"):
            raise ValueError("conditional/macro layouts are unsupported")
        if m[1] == "define":
            define = m[2].strip()
            if not re.fullmatch(_IDENT, define) or define in {
                "USE_ALT_LAYOUT", "VLEN", "MICO_ALIGN", "BNCFU_WITH_Q2",
                "BNCFU_INT8_MATMUL", "MICO_BNCFU_Q8_OVERRIDE",
            }:
                raise ValueError("unsupported generated header macro: " + define)
    if "\\\n" in code:
        raise ValueError("preprocessor line continuations are unsupported")


def _arguments(code, start, end):
    spans, first, depth = [], start, 0
    for i in range(start, end):
        if code[i] in "([":
            depth += 1
        elif code[i] in ")]":
            depth -= 1
        elif code[i] == "," and depth == 0:
            spans.append((first, i))
            first = i + 1
    if depth:
        raise ValueError("unmatched call argument delimiters")
    if code[first:end].strip():
        spans.append((first, end))
    return [(code[a:b].strip(), a, b) for a, b in spans]


def _parse(code):
    _directives(code)
    declarations = list(re.finditer(r"\bextern\s+uint8_t\s+model_weight_data\s*\[\s*\]\s*;", code))
    if len(declarations) != 1:
        raise ValueError("model_weight_data must be one extern uint8_t byte array")
    data_uses = [(declarations[0].start(), declarations[0].end())]
    structs = list(re.finditer(r"\btypedef\s+struct\s*\{([^{}]*)\}\s*Model\s*;", code))
    if len(structs) != 1:
        raise ValueError("expected one generated Model struct")
    types, allowed = {}, []
    struct = structs[0]
    for match in re.finditer(r"([^;]+);", struct[1]):
        declaration = match[1].strip()
        tensor = re.fullmatch(r"Tensor([0-4])D_(F32|Q8)\s+(" + _IDENT + r")", declaration)
        pool = re.fullmatch(r"float\s*\*\s*(" + _IDENT + r")", declaration)
        if tensor:
            symbol, kind = tensor[3], (int(tensor[1]), tensor[2])
        elif pool:
            symbol, kind = pool[1], None
        else:
            raise ValueError("unsupported Model member: " + declaration)
        if symbol in types:
            raise ValueError("duplicate Model symbol: " + symbol)
        types[symbol] = kind
        allowed.append((struct.start(1) + match.start(), struct.start(1) + match.end()))
    if struct[1].rsplit(";", 1)[-1].strip():
        raise ValueError("malformed Model member")
    init_start, init_end = _function(code, "model_init")
    forward_start, forward_end = _function(code, "model_forward")
    fields, pointers = {}, {}
    init = code[init_start:init_end]
    if "{" in init or "}" in init or init.rsplit(";", 1)[-1].strip():
        raise ValueError("model_init must contain flat generated assignments")
    for match in re.finditer(r"([^;]+);", init):
        statement = match[1].strip()
        assignment = re.fullmatch(r"model\s*->\s*(" + _IDENT + r")\s*"
                                  r"(\.\s*(?:data|scale|wq|shape\s*\[\s*" + _INTEGER + r"\s*\]))?"
                                  r"\s*=\s*(.+)", statement, re.S)
        if not assignment or assignment[1] not in types:
            raise ValueError("unsupported model_init statement: " + statement)
        symbol, field, value = assignment[1], re.sub(r"\s+", "", assignment[2] or ""), assignment[3].strip()
        if field in fields.setdefault(symbol, {}):
            raise ValueError("duplicate initialization: " + symbol + field)
        start, end = init_start + match.start(), init_start + match.end()
        fields[symbol][field] = (value, start, end)
        pointer = _DATA.fullmatch(value)
        if pointer:
            expected_cast = "qbyte" if types[symbol] and types[symbol][1] == "Q8" else "float"
            if field != ".data" or pointer[1] != expected_cast:
                raise ValueError("unsupported tensor pointer cast/assignment: " + symbol)
            pointers[symbol] = (int(pointer[2]), pointer[1])
            data_uses.append((start, end))
        if types[symbol] and types[symbol][1] == "Q8":
            rank = types[symbol][0]
            if field == ".data":
                if not pointer or pointer[1] != "qbyte":
                    raise ValueError("Q8 data must be a constant byte offset: " + symbol)
            elif field == ".scale":
                if not re.fullmatch(_FLOAT, value) or not math.isfinite(float(value.rstrip("fF"))):
                    raise ValueError("Q8 scale must be a finite constant: " + symbol)
            elif field == ".wq":
                _uint(value, symbol + field)
            elif re.fullmatch(r"\.shape\[[0-9]+\]", field):
                if int(field[7:-1]) >= rank:
                    raise ValueError("invalid Q8 shape index: " + symbol)
                _uint(value, symbol + field)
            else:
                raise ValueError("unsupported Q8 initialization: " + symbol + field)
            allowed.append((start, end))

    for match in re.finditer(r"\bmodel_weight_data\b", code):
        if not any(a <= match.start() < match.end() <= b for a, b in data_uses):
            raise ValueError("unmatched/ambiguous model_weight_data use")
    parameters = [m.span() for m in re.finditer(r"\bModel\s*\*\s*model\s*\)", code)]
    for match in re.finditer(r"\bmodel\b", code):
        if (not re.match(r"\s*->", code[match.end():])
                and not any(a <= match.start() < match.end() <= b for a, b in parameters)):
            raise ValueError("whole Model pointer escapes generated tensor references")

    selected, uses = {}, {}
    for match in re.finditer(r"\bMiCo_\w+\b", code):
        name = match[0]
        after = re.match(r"\s*\(", code[match.end():])
        if not after:
            raise ValueError("unmatched MiCo function reference: " + name)
        opening = match.end() + after.end() - 1
        closing = _balanced_end(code, opening, "(", ")")
        if name not in _OPS:
            if name.startswith(("MiCo_bit", "MiCo_Q8_")):
                raise ValueError("unsupported Q8/quantized operation: " + name)
            continue
        if not forward_start <= match.start() < closing < forward_end:
            raise ValueError("quantized call outside model_forward")
        if not re.match(r"\s*;", code[closing + 1:]):
            raise ValueError("quantized call must be an explicit statement")
        args = _arguments(code, opening + 1, closing)
        rank, arity = _OPS[name]
        if len(args) != arity:
            raise ValueError("malformed " + name + " argument count")
        refs = []
        for arg, _, _ in args[:4]:
            ref = _REF.fullmatch(arg)
            if not ref or ref[1] not in types:
                raise ValueError("quantized call requires explicit Model tensor references")
            refs.append(ref[1])
        y, x, weight, bias = refs
        weight_rank = 2 if "linear" in name else rank
        if (types[y] != (rank, "F32") or types[x] != (rank, "F32")
                or types[weight] != (weight_rank, "Q8") or types[bias] != (1, "F32")):
            raise ValueError("unsupported quantized tensor types/layout")
        scalars = [_uint(arg, name + " parameter") for arg, _, _ in args[4:]]
        wq, aq, align = scalars[0], scalars[1], scalars[-1]
        if wq not in (1, 2, 4, 8) or aq not in (1, 2, 4, 8) or not align:
            raise ValueError("invalid quantization/alignment parameters")
        allowed.append(args[2][1:])
        uses.setdefault(weight, set()).add((wq, aq))
        if wq == 8:
            if name not in ("MiCo_bitlinear_f32", "MiCo_bitlinear3d_f32") or aq != 8:
                raise ValueError("unsupported raw Q8-consuming operation: " + name)
            selected.setdefault(weight, []).append((rank, y, x, bias, align))
    # Every Q8 symbol must be a declaration, constant init, or known weight
    # argument. This catches aliases, unknown consumers and pointer escapes.
    q8 = [name for name, kind in types.items() if kind and kind[1] == "Q8"]
    if q8:
        for match in re.finditer(r"\b(?:" + "|".join(map(re.escape, q8)) + r")\b", code):
            if not any(a <= match.start() < match.end() <= b for a, b in allowed):
                raise ValueError("unmatched/ambiguous Q8 use: " + match[0])
    if not selected:
        raise ValueError("no explicit wq=8, aq=8 linear weights found")
    for symbol in selected:
        if uses[symbol] != {(8, 8)}:
            raise ValueError("weight shared by incompatible quantization calls: " + symbol)
    return types, fields, pointers, selected


def _shape(types, fields, symbol):
    rank = types[symbol][0]
    values = fields.get(symbol, {})
    return [_uint(values.get(".shape[%d]" % i, ("",))[0], symbol + " shape") for i in range(rank)]


def _guards(vlen, qtype, raw_hash, packed_hash):
    return f'''\n/* {_MARKER}; append-only Q8 weights. Do not use with the raw/scalar kernel.
 * raw_sha256={raw_hash}
 * packed_sha256={packed_hash}
 */
#define {_MARKER} 1
#if !defined(BNCFU_INT8_MATMUL) || BNCFU_INT8_MATMUL != 1
#error "Packed BNCFU model requires BNCFU_INT8_MATMUL=1"
#endif
#if !defined(MICO_BNCFU_Q8_OVERRIDE) || MICO_BNCFU_Q8_OVERRIDE != 1
#error "Packed BNCFU model requires the BNCFU Q8 override (OPT=bncfu)"
#endif
#if !defined(VLEN) || VLEN != {vlen}
#error "Packed BNCFU model VLEN mismatch (expected {vlen})"
#endif
#if !defined(BNCFU_WITH_Q2) || BNCFU_WITH_Q2 != {int(qtype == '2b')}
#error "Packed BNCFU model BNCFU_WITH_Q2 format mismatch ({qtype})"
#endif
#if !defined(MICO_ALIGN) || MICO_ALIGN < {vlen // 8} || MICO_ALIGN % {vlen // 8} != 0
#error "Packed BNCFU model requires vector-aligned INCLUDE_FILE data"
#endif
#ifdef USE_ALT_LAYOUT
#error "Packed BNCFU model requires contiguous row-major [N,K] weights"
#endif
'''


def pack_model(header_text: str, binary: bytes, *, vlen: int, qtype: str) -> tuple[str, bytes, dict]:
    """Pack explicit generated Q8xQ8 linear calls; reject unsupported C.

    vlen is a power of two in [32,512]. qtype is '1.5b' (exact six-plane
    ternary3) or '2b' (radix4). Logical K must be a multiple of vlen/8 and
    match unpadded input K. Raw qbyte offsets need only byte alignment; new
    packed offsets and the compiled model_weight_data base are vector-aligned.
    The caller must write BOTH returned artifacts, never mix raw/packed ones.
    """
    if not isinstance(header_text, str) or not isinstance(binary, bytes):
        raise ValueError("header_text must be str and binary must be bytes")
    if type(vlen) is not int or not 32 <= vlen <= 512 or vlen & (vlen - 1):
        raise ValueError("vlen must be a power of two from 32 through 512")
    if qtype not in ("1.5b", "2b"):
        raise ValueError("qtype must be '1.5b' or '2b'")
    if _MARKER in header_text or _BINARY_MARKER in binary:
        raise ValueError("already packed BNCFU model; regenerate raw artifacts before repacking")
    code = _mask(header_text)
    types, fields, pointers, selected = _parse(code)
    embeddings = list(re.finditer(r"\bINCLUDE_FILE\s*\(", code))
    if len(embeddings) != 1:
        raise ValueError("expected one generated INCLUDE_FILE weight embedding")
    embedding = embeddings[0]
    close = _balanced_end(code, embedding.end() - 1, "(", ")")
    if not re.fullmatch(r'\s*"\.rodata"\s*,\s*"[^"\\\n]+"\s*,\s*model_weight\s*',
                        header_text[embedding.end():close]):
        raise ValueError("unsupported INCLUDE_FILE model_weight layout")
    recoder, alignment = _recoder(), vlen // 8
    float_ranges = {}
    for symbol, (offset, cast) in pointers.items():
        if offset >= len(binary):
            raise ValueError(symbol + " data offset is out of bounds")
        if cast == "float":
            end = offset + math.prod(_shape(types, fields, symbol)) * 4
            if end > len(binary):
                raise ValueError(symbol + " F32 data range is truncated/out of bounds")
            float_ranges[symbol] = (offset, end)
    output, replacements, weights = bytearray(binary), [], []
    for symbol, calls in selected.items():
        values = fields.get(symbol, {})
        n, k = _shape(types, fields, symbol)
        if not n or not k or k % alignment:
            raise ValueError(symbol + " requires nonempty [N,K], K aligned to VLEN/8")
        if ".scale" not in values or symbol not in pointers or pointers[symbol][1] != "qbyte":
            raise ValueError(symbol + " requires constant raw qbyte data and scale")
        if ".wq" in values and _uint(values[".wq"][0], symbol + ".wq") != 8:
            raise ValueError(symbol + " wq disagrees with explicit call")
        for rank, y, x, bias, align in calls:
            xs, ys, bs = (_shape(types, fields, name) for name in (x, y, bias))
            if (xs[-1] != k or ys[-1] != n or xs[:-1] != ys[:-1]
                    or any(d == 0 for d in xs) or k % align or bs[0] not in (0, n)):
                raise ValueError(symbol + " has incompatible activation/output/bias shape or call alignment")
        original_offset = pointers[symbol][0]
        raw_size = n * k
        if original_offset + raw_size > len(binary):
            raise ValueError(symbol + " raw contiguous N*K bytes are truncated/out of bounds")
        for other, (offset, _) in pointers.items():
            if offset >= len(binary):
                raise ValueError(other + " data offset is out of bounds")
            if other != symbol and original_offset <= offset < original_offset + raw_size:
                raise ValueError(symbol + " raw range overlaps another tensor offset: " + other)
        for other, (start, end) in float_ranges.items():
            if original_offset < end and start < original_offset + raw_size:
                raise ValueError(symbol + " raw range overlaps F32 tensor: " + other)
        raw = binary[original_offset:original_offset + raw_size]
        matrix = [[b if b < 128 else b - 256 for b in raw[row * k:(row + 1) * k]] for row in range(n)]
        packed = recoder.pack_weights(matrix, bits=8, vlen=vlen, qtype=qtype)
        if recoder.unpack_weights(packed, n, k, 8, vlen, qtype) != matrix:
            raise ValueError(symbol + " exact packed roundtrip failed")
        output.extend(bytes((-len(output)) % alignment))
        new_offset = len(output)
        output.extend(packed)
        _, a, b = values[".data"]
        pointer_match = re.search(r"model_weight_data\s*\+\s*(" + _INTEGER + r")", code[a:b])
        if pointer_match is None:
            raise ValueError(symbol + " malformed pointer assignment")
        replacements.append((a + pointer_match.start(1), a + pointer_match.end(1), str(new_offset)))
        scale_literal = values[".scale"][0]
        weights.append(dict(symbol=symbol, shape=[n, k], original_offset=original_offset,
                            new_offset=new_offset, raw_bytes=raw_size, packed_bytes=len(packed),
                            scale=float(scale_literal.rstrip("fF")), scale_literal=scale_literal,
                            scale_retained=True, roundtrip_exact=True, calls=len(calls),
                            raw_sha256=hashlib.sha256(raw).hexdigest(),
                            packed_sha256=hashlib.sha256(packed).hexdigest()))
    marker_offset = len(output)
    output.extend(_BINARY_MARKER)
    packed_binary = bytes(output)
    metadata = dict(format=recoder.TERNARY_FORMAT_ID if qtype == "1.5b" else recoder.FORMAT_ID,
                    vlen=vlen, qtype=qtype, bits=8, planes=6 if qtype == "1.5b" else 4,
                    alignment=alignment, raw_bytes=len(binary), packed_bytes=len(packed_binary),
                    raw_sha256=hashlib.sha256(binary).hexdigest(),
                    packed_sha256=hashlib.sha256(packed_binary).hexdigest(),
                    original_prefix_preserved=True, roundtrip_exact=True,
                    marker_offset=marker_offset, marker_bytes=len(_BINARY_MARKER), weights=weights)
    packed_header = header_text
    for a, b, replacement in sorted(replacements, reverse=True):
        packed_header = packed_header[:a] + replacement + packed_header[b:]
    includes = list(re.finditer(r'^\s*#\s*include[^\n]*\n', packed_header, re.M))
    if not includes:
        raise ValueError("generated header must include MiCo headers")
    insertion = includes[-1].end()
    guards = _guards(vlen, qtype, metadata["raw_sha256"], metadata["packed_sha256"])
    packed_header = packed_header[:insertion] + guards + packed_header[insertion:]
    metadata["raw_header_sha256"] = hashlib.sha256(header_text.encode("utf-8")).hexdigest()
    metadata["packed_header_sha256"] = hashlib.sha256(packed_header.encode("utf-8")).hexdigest()
    return packed_header, packed_binary, metadata
