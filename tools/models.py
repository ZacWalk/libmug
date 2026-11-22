"""Convert the two networks libmug runs into its own form, each as a C++ translation unit.

Usage:
  python tools/models.py sface <face_recognition_sface_2021dec.onnx> <output.cpp>
  python tools/models.py yunet <facedetectcnn-data.cpp> <output.cpp>

docs/design.md#the-networks owns what each network is and how it is stored; this tool owns the conversion. Nothing
outside Python's standard library is needed: the ONNX protobuf is read by hand, as only the fields SFace uses, and
libfacedetection's weights are read from the C++ source it ships them in.

SFace is a straight chain: two scalar operations that bring the input's 0 to 255 into the network's range, fourteen
convolutions each followed by batch normalization and PReLU, a batch normalization, dropout, a flatten, a fully
connected layer and a final batch normalization. Every batch normalization is folded into the layer beside it, which
is exact arithmetic, and dropout is dropped. The weights are then stored as small as the vectors allow: each 1x1
convolution's in 8 bits, in blocks of 32 input channels with a step each, the fully connected layer's in 4 bits, in
blocks of 64 with a step each, and the first convolution's and the depthwise convolutions' - 0.5% of the weights - at
half precision. YuNet's weights are stored as libfacedetection gives them, at single precision. Anything else in
either is refused: the converter knows these networks, not ONNX.

Both are written as one blob of named tensors, defined as an array of 64-bit words, which a compiler reads far
faster than the same bytes as chars, with a 32-bit hash of the blob, from which the model id is made.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
import sys
from array import array
from pathlib import Path

# ---- The blob -------------------------------------------------------------------------------------------

MAGIC = 0x3147554D  # "MUG1"
F32, F16, Q8, Q4, I32 = 0, 1, 2, 3, 4


def pad4(data: bytes) -> bytes:
    return data + b"\0" * (-len(data) % 4)


class Blob:
    """Named tensors, each a header - its name, encoding, block, dimensions and byte count - and its payload, all
    little-endian and four-byte aligned, after the magic and the tensor count."""

    def __init__(self) -> None:
        self.records: list[bytes] = []

    def add(self, name: str, encoding: int, dims: list[int], payload: bytes, block: int = 0) -> None:
        name_bytes = name.encode("ascii")
        header = struct.pack("<I", len(name_bytes)) + pad4(name_bytes)
        header += struct.pack("<III", encoding, block, len(dims)) + struct.pack(f"<{len(dims)}I", *dims)
        self.records.append(header + struct.pack("<I", len(payload)) + pad4(payload))

    def f32(self, name: str, dims: list[int], values) -> None:
        if len(values) != math.prod(dims):
            raise ValueError(f"{name} holds {len(values)} values for {dims}")
        self.add(name, F32, dims, struct.pack(f"<{len(values)}f", *values))

    def f16(self, name: str, dims: list[int], values) -> None:
        if len(values) != math.prod(dims):
            raise ValueError(f"{name} holds {len(values)} values for {dims}")
        self.add(name, F16, dims, struct.pack(f"<{len(values)}e", *values))

    def i32(self, name: str, dims: list[int], values) -> None:
        if len(values) != math.prod(dims):
            raise ValueError(f"{name} holds {len(values)} values for {dims}")
        self.add(name, I32, dims, struct.pack(f"<{len(values)}i", *values))

    def bytes(self) -> bytes:
        return struct.pack("<II", MAGIC, len(self.records)) + b"".join(self.records)


def half(value: float) -> float:
    """value as half precision holds it."""
    return struct.unpack("<e", struct.pack("<e", value))[0]


def quantize_rows(rows: int, cols: int, values, bits: int, block: int) -> tuple[bytes, bytes]:
    """Symmetric integers in blocks of `block` along each row, each block scaled by its largest magnitude: the
    values, then each block's step - what one integer is worth - at half precision. An 8-bit block is its bytes in
    order; a 4-bit block of 64 packs element j into byte j's low nibble and element j + 32 into its high one, each as
    the integer plus 8."""
    if cols % block:
        raise ValueError(f"{cols} values a row do not divide into blocks of {block}")
    qmax = (1 << (bits - 1)) - 1
    blocks = cols // block
    steps: list[float] = []
    out = bytearray(rows * cols if bits == 8 else rows * cols // 2)
    o = 0
    h = block // 2
    for r in range(rows):
        row = r * cols
        for b in range(blocks):
            k0 = row + b * block
            chunk = values[k0:k0 + block]
            largest = max(max(chunk), -min(chunk))
            step = half(largest / qmax) if largest > 0 else 0.0
            if largest > 0 and step == 0.0:
                step = half(2.0 ** -24)
            steps.append(step)
            inverse = 1.0 / step if step else 0.0
            q = [min(qmax, max(-qmax, round(v * inverse))) for v in chunk]
            if bits == 8:
                out[o:o + block] = bytes(v & 0xFF for v in q)
                o += block
            else:
                out[o:o + h] = bytes((q[j] + 8) | ((q[j + h] + 8) << 4) for j in range(h))
                o += h
    return bytes(out), struct.pack(f"<{len(steps)}e", *steps)


def add_quantized(blob: Blob, name: str, rows: int, cols: int, values, bits: int, block: int) -> None:
    packed, steps = quantize_rows(rows, cols, values, bits, block)
    blob.add(name, Q8 if bits == 8 else Q4, [rows, cols], pad4(packed) + steps, block)


# ---- Output ---------------------------------------------------------------------------------------------


def words(data: bytes) -> list[str]:
    padded = data + b"\0" * (-len(data) % 8)
    return [f"0x{v:016x}" for v in struct.unpack(f"<{len(padded) // 8}Q", padded)]


def translation_unit(symbol: str, source: str, data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    model_hash = int.from_bytes(digest[:4], "little")
    values = words(data)
    rows = [",".join(values[k:k + 16]) for k in range(0, len(values), 16)]
    return (f"// Generated by tools/models.py from {source}. Do not edit.\n\n"
            "#include <cstddef>\n#include <cstdint>\n\nnamespace libmug::models\n{\n"
            f"\textern const std::uint64_t {symbol}[];\n\textern const std::size_t {symbol}_size;\n"
            f"\textern const std::uint32_t {symbol}_hash;\n\n"
            f"\talignas(16) const std::uint64_t {symbol}[] = {{\n" + ",\n".join(rows) + "};\n"
            f"\tconst std::size_t {symbol}_size = {len(data)};\n"
            f"\tconst std::uint32_t {symbol}_hash = 0x{model_hash:08x}u;\n}}\n")


def write_if_changed(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.read_text() != text:
        target.write_text(text)


# ---- ONNX, read by hand ---------------------------------------------------------------------------------


def read_varint(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, pos
        shift += 7


def fields(data: bytes) -> dict[int, list]:
    """Every field of one message, by number: varints as ints, the rest as their bytes."""
    out: dict[int, list] = {}
    pos = 0
    end = len(data)
    while pos < end:
        key, pos = read_varint(data, pos)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = read_varint(data, pos)
        elif wire == 1:
            value = data[pos:pos + 8]
            pos += 8
        elif wire == 2:
            length, pos = read_varint(data, pos)
            value = data[pos:pos + length]
            pos += length
        elif wire == 5:
            value = data[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(f"wire type {wire} is not one ONNX uses")
        out.setdefault(number, []).append(value)
    return out


def text(value: bytes) -> str:
    return value.decode("utf-8")


def ints(values: list) -> list[int]:
    """A repeated int64, packed or not."""
    out = []
    for v in values:
        if isinstance(v, int):
            out.append(v)
            continue
        pos = 0
        while pos < len(v):
            n, pos = read_varint(v, pos)
            out.append(n)
    return [n - (1 << 64) if n >= 1 << 63 else n for n in out]


def tensor(data: bytes) -> tuple[str, list[int], array]:
    f = fields(data)
    name = text(f[8][0])
    dims = ints(f.get(1, []))
    if f.get(2, [1])[0] != 1:
        raise ValueError(f"{name} is not float32")
    values = array("f")
    if 9 in f:
        values.frombytes(f[9][0])
    else:
        for packed in f.get(4, []):
            values.frombytes(packed)
    if sys.byteorder != "little":
        values.byteswap()
    if len(values) != math.prod(dims):
        raise ValueError(f"{name} holds {len(values)} values for its shape {dims}")
    return name, dims, values


def attributes(node: dict[int, list]) -> dict[str, object]:
    out: dict[str, object] = {}
    for raw in node.get(5, []):
        a = fields(raw)
        name = text(a[1][0])
        if 2 in a:
            out[name] = struct.unpack("<f", a[2][0])[0]
        elif 3 in a:
            out[name] = ints(a[3])[0]
        elif 8 in a:
            out[name] = ints(a[8])
    return out


# ---- SFace ----------------------------------------------------------------------------------------------

# The kinds of layer the table names, as src/embed.cpp reads them.
INPUT_CONV, DEPTHWISE, POINTWISE, FULLY_CONNECTED = 0, 1, 2, 3


def convert_sface(onnx: bytes) -> bytes:
    model = fields(onnx)
    graph = fields(model[7][0])
    inits = {}
    for raw in graph.get(5, []):
        name, dims, values = tensor(raw)
        inits[name] = (dims, values)

    nodes = [fields(n) for n in graph[1]]

    def node_inputs(n):
        return [text(x) for x in n.get(1, [])]

    def node_output(n):
        return text(n[2][0])

    def op(n):
        return text(n[4][0])

    def scalar(name):
        dims, values = inits[name]
        if len(values) != 1:
            raise ValueError(f"{name} is not a scalar")
        return float(values[0])

    def batch_norm(n):
        """A batch normalization as y = scale * x + shift, per channel."""
        eps = float(attributes(n).get("epsilon", 1e-5))
        _, gamma, beta, mean, var = node_inputs(n)
        g, b, m, v = (inits[x][1] for x in (gamma, beta, mean, var))
        scale = [g[c] / math.sqrt(v[c] + eps) for c in range(len(g))]
        return scale, [b[c] - m[c] * scale[c] for c in range(len(g))]

    blob = Blob()
    table: list[int] = []
    chain = "data"

    def follows(n, kind):
        if op(n) != kind:
            raise ValueError(f"expected {kind}, found {op(n)}")
        if node_inputs(n)[0] != chain:
            raise ValueError(f"{kind} does not follow the chain")

    # The input's 0 to 255 into the network's range, kept apart from the first convolution, whose zero padding is
    # zero in that range.
    follows(nodes[0], "Sub")
    chain = node_output(nodes[0])
    follows(nodes[1], "Mul")
    chain = node_output(nodes[1])
    blob.f32("input", [2], [scalar(node_inputs(nodes[0])[1]), scalar(node_inputs(nodes[1])[1])])

    i = 2
    channels = 3
    size = 112
    pending = None
    layer = 0
    while i < len(nodes):
        n = nodes[i]
        kind = op(n)
        if kind == "Conv":
            follows(n, "Conv")
            a = attributes(n)
            w_dims, w = inits[node_inputs(n)[1]]
            bias = list(inits[node_inputs(n)[2]][1]) if len(node_inputs(n)) > 2 else [0.0] * w_dims[0]
            group = int(a.get("group", 1))
            kh, kw = a["kernel_shape"]
            pads = list(a.get("pads", [0, 0, 0, 0]))
            stride_h, stride_w = a.get("strides", [1, 1])
            if list(a.get("dilations", [1, 1])) != [1, 1] or stride_h != stride_w or len(set(pads)) != 1:
                raise ValueError("a convolution that is dilated, or strided or padded unevenly")
            out_channels = w_dims[0]

            bn = nodes[i + 1]
            if op(bn) != "BatchNormalization" or node_inputs(bn)[0] != node_output(n):
                raise ValueError("a convolution without its batch normalization")
            scale, shift = batch_norm(bn)
            prelu = nodes[i + 2]
            if op(prelu) != "PRelu" or node_inputs(prelu)[0] != node_output(bn):
                raise ValueError("a convolution without its PReLU")
            slopes = list(inits[node_inputs(prelu)[1]][1])
            if len(slopes) != out_channels:
                raise ValueError("a PReLU that is not one slope a channel")

            per_output = len(w) // out_channels
            folded = [w[k] * scale[k // per_output] for k in range(len(w))]
            folded_bias = [bias[c] * scale[c] + shift[c] for c in range(out_channels)]
            pad = pads[0]
            prefix = f"L{layer}"

            if group == 1 and kh == kw == 3 and channels == 3:
                # [out][in][ky][kx] as [ky][kx][in][out]: one input sample's weights for every output together.
                kind_code = INPUT_CONV
                reordered = [folded[((o * 3 + ci) * 3 + ky) * 3 + kx] for ky in range(3) for kx in range(3)
                             for ci in range(3) for o in range(out_channels)]
                blob.f16(f"{prefix}.weight", [9, 3, out_channels], reordered)
            elif group == channels == out_channels and kh == kw == 3:
                # [channel][1][ky][kx] as [ky][kx][channel].
                kind_code = DEPTHWISE
                reordered = [folded[(c * 3 + ky) * 3 + kx] for ky in range(3) for kx in range(3)
                             for c in range(out_channels)]
                blob.f16(f"{prefix}.weight", [9, out_channels], reordered)
            elif group == 1 and kh == kw == 1 and pad == 0 and stride_h == 1:
                # [out][in], quantized along the inputs.
                kind_code = POINTWISE
                add_quantized(blob, f"{prefix}.weight", out_channels, channels, folded, 8, 32)
            else:
                raise ValueError("a convolution of a kind SFace does not use")

            blob.f32(f"{prefix}.bias", [out_channels], folded_bias)
            blob.f32(f"{prefix}.slope", [out_channels], slopes)
            table += [kind_code, channels, out_channels, kh, stride_h, pad]
            size = (size + 2 * pad - kh) // stride_h + 1
            channels = out_channels
            chain = node_output(prelu)
            layer += 1
            i += 3
        elif kind == "BatchNormalization":
            # The batch normalization before the flatten, carried into the fully connected layer.
            follows(n, kind)
            pending = batch_norm(n)
            chain = node_output(n)
            i += 1
        elif kind == "Dropout":
            follows(n, kind)
            chain = node_output(n)
            i += 1
        elif kind == "Flatten":
            follows(n, kind)
            if pending is None:
                raise ValueError("the flatten is not preceded by the batch normalization it expects")
            flat = node_output(n)
            gemm = nodes[i + 1]
            if op(gemm) != "Gemm" or node_inputs(gemm)[0] != flat:
                raise ValueError("the flatten is not followed by its fully connected layer")
            a = attributes(gemm)
            if int(a.get("transB", 0)) != 1 or int(a.get("transA", 0)) != 0:
                raise ValueError("a fully connected layer in a form this converter does not read")
            if float(a.get("alpha", 1.0)) != 1.0 or float(a.get("beta", 1.0)) != 1.0:
                raise ValueError("a scaled fully connected layer")
            w_dims, w = inits[node_inputs(gemm)[1]]
            bias = list(inits[node_inputs(gemm)[2]][1])
            outputs, inputs = w_dims
            positions = size * size
            if inputs != positions * channels:
                raise ValueError("the fully connected layer does not read the whole of the last convolution")
            final = nodes[i + 2]
            if op(final) != "BatchNormalization" or node_inputs(final)[0] != node_output(gemm):
                raise ValueError("the fully connected layer is not followed by its batch normalization")
            out_scale, out_shift = batch_norm(final)
            in_scale, in_shift = pending

            # y = out_scale * (W (in_scale * x + in_shift) + b) + out_shift, as one layer, its inputs reordered from
            # the flatten's channel-major order into libmug's position-major one.
            folded = array("d", [0.0]) * len(w)
            folded_bias = []
            for o in range(outputs):
                row = o * inputs
                s = out_scale[o]
                acc = bias[o]
                for c in range(channels):
                    cs = in_scale[c] * s
                    cb = in_shift[c]
                    source = row + c * positions
                    for p in range(positions):
                        weight = w[source + p]
                        folded[row + p * channels + c] = weight * cs
                        acc += weight * cb
                folded_bias.append(acc * s + out_shift[o])

            add_quantized(blob, f"L{layer}.weight", outputs, inputs, folded, 4, 64)
            blob.f32(f"L{layer}.bias", [outputs], folded_bias)
            table += [FULLY_CONNECTED, inputs, outputs, size, 0, 0]
            chain = node_output(final)
            layer += 1
            i += 3
        else:
            raise ValueError(f"{kind} is not an operation SFace uses")

    if chain != text(fields(graph[12][0])[1][0]):
        raise ValueError("the chain does not end at the graph's output")

    blob.i32("layers", [layer, 6], table)
    return blob.bytes()


# ---- YuNet ----------------------------------------------------------------------------------------------

YUNET_LAYERS = 53


def convert_yunet(source: str) -> bytes:
    arrays = {}
    for m in re.finditer(r"float\s+(\w+)\s*\[([^\]]*)\]\s*=\s*\{([^}]*)\}", source):
        values = [float(v.strip().rstrip("fF")) for v in m.group(3).split(",") if v.strip()]
        expected = math.prod(int(d) for d in m.group(2).split("*"))
        if len(values) != expected:
            raise ValueError(f"{m.group(1)} holds {len(values)} values for {m.group(2)}")
        arrays[m.group(1)] = values

    table = re.search(r"ConvInfoStruct\s+param_pConvInfo\s*\[\s*(\d+)\s*\]\s*=\s*\{(.*)\}\s*;", source, re.S)
    if not table or int(table.group(1)) != YUNET_LAYERS:
        raise ValueError("the layer table is not the 53 layers libmug's YuNet runs")
    entries = re.findall(r"\{\s*(\d+)\s*,\s*(\d+)\s*,\s*(true|false)\s*,\s*(true|false)\s*,\s*(true|false)\s*,"
                         r"\s*(\w+)\s*,\s*(\w+)\s*\}", table.group(2))
    if len(entries) != YUNET_LAYERS:
        raise ValueError("the layer table does not hold 53 entries")

    blob = Blob()
    rows: list[int] = []
    for i, (cin, cout, depthwise, pointwise, relu, weights, biases) in enumerate(entries):
        cin, cout = int(cin), int(cout)
        depthwise, pointwise = depthwise == "true", pointwise == "true"
        if depthwise == pointwise or (depthwise and cin != cout):
            raise ValueError(f"layer {i} is neither a pointwise nor a depthwise convolution")
        w = arrays[weights]
        if len(w) != (9 * cin if depthwise else cin * cout) or len(arrays[biases]) != cout:
            raise ValueError(f"layer {i}'s weights do not match its channels")
        # As libfacedetection reads them: a pointwise layer's [out][in], a depthwise layer's [tap][channel].
        blob.f32(f"L{i}.weight", [9, cin] if depthwise else [cout, cin], w)
        blob.f32(f"L{i}.bias", [cout], arrays[biases])
        rows += [1 if depthwise else 0, cin, cout, 1 if relu == "true" else 0]

    blob.i32("layers", [YUNET_LAYERS, 4], rows)
    return blob.bytes()


# ---- Main -----------------------------------------------------------------------------------------------


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] not in ("sface", "yunet"):
        print("\n".join(__doc__.strip().splitlines()[2:4]), file=sys.stderr)
        return 2
    kind, source, target = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if kind == "sface":
        data = convert_sface(source.read_bytes())
    else:
        data = convert_yunet(source.read_text(encoding="utf-8"))
    write_if_changed(target, translation_unit(kind, source.name, data))
    return 0


if __name__ == "__main__":
    sys.exit(main())
