#!/usr/bin/env python3
"""Zero-dependency TFLite v3 FlatBuffer parser, exporter, and MT8183 VP6 APU compiler/runner."""
from __future__ import annotations

import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

from mtk_apu import (
    APU_GEMM_FLAG_PER_CHANNEL,
    APU_GEMM_FLAG_RELU,
    APU_GRAPH_BO_NONE,
    APU_GRAPH_FLAG_TCM_PINGPONG,
    APU_GRAPH_OP_ADD_I8,
    APU_GRAPH_OP_AVGPOOL_I8,
    APU_GRAPH_OP_CONCAT_I8,
    APU_GRAPH_OP_CONV2D_I8,
    APU_GRAPH_OP_DEPTHWISE_CONV2D_I8,
    APU_GRAPH_OP_GEMM_I8,
    APU_GRAPH_OP_LUT_I8,
    APU_GRAPH_OP_MAXPOOL_I8,
    APU_GRAPH_OP_MUL_I8,
    APU_GRAPH_OP_SOFTMAX_I8,
    ApuGraphStep,
    MTKAPU,
)

# TFLite v3 FlatBuffer schema constants
TFL_TENSOR_FLOAT32 = 0
TFL_TENSOR_INT32 = 2
TFL_TENSOR_UINT8 = 3
TFL_TENSOR_INT8 = 9

TFL_PAD_SAME = 0
TFL_PAD_VALID = 1

TFL_ACT_NONE = 0
TFL_ACT_RELU = 1
TFL_ACT_RELU_N1_TO_1 = 2
TFL_ACT_RELU6 = 3

TFL_OP_ADD = 0
TFL_OP_AVERAGE_POOL_2D = 1
TFL_OP_CONCATENATION = 2
TFL_OP_CONV_2D = 3
TFL_OP_DEPTHWISE_CONV_2D = 4
TFL_OP_FULLY_CONNECTED = 9
TFL_OP_LOGISTIC = 14
TFL_OP_MAX_POOL_2D = 17
TFL_OP_MUL = 18
TFL_OP_RELU = 19
TFL_OP_RELU6 = 21
TFL_OP_RESHAPE = 22
TFL_OP_SOFTMAX = 25
TFL_OP_TANH = 28
TFL_OP_MEAN = 40
TFL_OP_HARD_SWISH = 117

TFL_OPT_CONV2D = 1
TFL_OPT_DEPTHWISE_CONV2D = 2
TFL_OPT_POOL2D = 6
TFL_OPT_FULLY_CONNECTED = 9
TFL_OPT_CONCATENATION = 10
TFL_OPT_SOFTMAX = 13
TFL_OPT_ADD = 17
TFL_OPT_MUL = 18
TFL_OPT_REDUCER = 42


def quantize_multiplier(real_mult: float) -> tuple[int, int]:
    """Convert positive floating-point multiplier into VP6 Q31 (mult, rshift)."""
    if real_mult <= 0.0:
        return 0, 0
    mant, exp = math.frexp(real_mult)
    q31 = int(round(mant * (1 << 31)))
    if q31 == (1 << 31):
        q31 >>= 1
        exp += 1
    rshift = -exp
    return q31, rshift


def _requant_i32_to_i8_ref(acc: int, mult: int, rshift: int, zp_out: int,
                           act_min: int, act_max: int) -> int:
    if rshift < 0:
        lshift = min(-rshift, 30)
        acc = int(np.int32((acc & 0xFFFFFFFF) << lshift))
        rshift = 0
    if rshift >= 32:
        val = zp_out
    elif rshift == 0:
        prod = acc * mult
        half = 1 << 30
        scaled = (prod + half) >> 31 if prod >= 0 else -(((-prod) + half) >> 31)
        val = scaled + zp_out
    else:
        total_shift = 31 + rshift
        half = 1 << (total_shift - 1)
        prod = acc * mult
        scaled = (prod + half) >> total_shift if prod >= 0 else -(((-prod) + half) >> total_shift)
        val = scaled + zp_out
    return max(act_min, min(act_max, val))


def _act_bounds(act: int, scale: float, zp: int) -> tuple[int, int]:
    if act == TFL_ACT_NONE:
        return -128, 127
    if act == TFL_ACT_RELU:
        return max(-128, zp), 127
    if act == TFL_ACT_RELU6:
        lo = max(-128, zp)
        hi = min(127, int(round(6.0 / scale)) + zp)
        return lo, max(lo, hi)
    if act == TFL_ACT_RELU_N1_TO_1:
        lo = max(-128, int(round(-1.0 / scale)) + zp)
        hi = min(127, int(round(1.0 / scale)) + zp)
        return lo, max(lo, hi)
    raise ValueError(f"Unsupported fused activation {act}")


def _same_valid_pad(in_dim: int, k: int, stride: int, padding: int) -> tuple[int, int]:
    if padding == TFL_PAD_VALID:
        return (in_dim - k) // stride + 1, 0
    out_dim = (in_dim + stride - 1) // stride
    pad_total = max(0, (out_dim - 1) * stride + k - in_dim)
    return out_dim, pad_total // 2


# ---------------------------------------------------------------------------
# Minimal FlatBuffer reader for standard TFLite v3 (.tflite) binaries
# ---------------------------------------------------------------------------
class _FBReader:
    def __init__(self, buf: bytes | bytearray | memoryview):
        self.buf = buf
        self.root = struct.unpack_from("<I", buf, 0)[0]

    def _u16(self, off: int) -> int:
        return struct.unpack_from("<H", self.buf, off)[0]

    def _i32(self, off: int) -> int:
        return struct.unpack_from("<i", self.buf, off)[0]

    def _u32(self, off: int) -> int:
        return struct.unpack_from("<I", self.buf, off)[0]

    def _field_off(self, table: int, fid: int) -> int:
        vt = table - self._i32(table)
        vlen = self._u16(vt)
        slot = 4 + fid * 2
        if slot >= vlen:
            return 0
        rel = self._u16(vt + slot)
        return (table + rel) if rel else 0

    def scalar(self, table: int, fid: int, fmt: str, default: Any = 0) -> Any:
        off = self._field_off(table, fid)
        return struct.unpack_from("<" + fmt, self.buf, off)[0] if off else default

    def indirect(self, table: int, fid: int) -> int:
        off = self._field_off(table, fid)
        return (off + self._u32(off)) if off else 0

    def string(self, table: int, fid: int) -> str:
        off = self.indirect(table, fid)
        if not off:
            return ""
        n = self._u32(off)
        return bytes(self.buf[off + 4 : off + 4 + n]).decode("utf-8", errors="replace")

    def vec_scalars(self, table: int, fid: int, fmt: str) -> list[Any]:
        off = self.indirect(table, fid)
        if not off:
            return []
        n = self._u32(off)
        if n == 0:
            return []
        sz = struct.calcsize("<" + fmt)
        return [struct.unpack_from("<" + fmt, self.buf, off + 4 + i * sz)[0] for i in range(n)]

    def vec_bytes(self, table: int, fid: int) -> bytes:
        off = self.indirect(table, fid)
        if not off:
            return b""
        n = self._u32(off)
        return bytes(self.buf[off + 4 : off + 4 + n])

    def vec_tables(self, table: int, fid: int) -> list[int]:
        off = self.indirect(table, fid)
        if not off:
            return []
        n = self._u32(off)
        out = []
        for i in range(n):
            eo = off + 4 + i * 4
            out.append(eo + self._u32(eo))
        return out


# ---------------------------------------------------------------------------
# Minimal FlatBuffer writer to create valid TFLite v3 (.tflite) binaries
# ---------------------------------------------------------------------------
class _FBBuilder:
    def __init__(self):
        self._chunks: list[bytes] = []
        self._size = 0

    def _push(self, raw: bytes | bytearray) -> int:
        b = bytearray(raw)
        pad = (-len(b)) & 7
        if pad:
            b.extend(b"\x00" * pad)
        self._chunks.append(bytes(b))
        self._size += len(b)
        return self._size

    def create_bytes(self, data: bytes) -> int:
        return self._push(struct.pack("<I", len(data)) + data)

    def create_string(self, s: str) -> int:
        return self._create_str(s)

    def _create_str(self, s: str) -> int:
        raw = s.encode("utf-8")
        return self._push(struct.pack("<I", len(raw)) + raw + b"\x00")

    def create_vector_scalars(self, fmt: str, vals: list[Any], align: int = 4) -> int:
        del align
        buf = bytearray(struct.pack("<I", len(vals)))
        if fmt == "q" and len(vals) > 0:
            # Align vector payload to 8 bytes if needed by FlatBuffers int64?
            # Since _push pads start to 8 bytes, payload at +4 isn't 8-aligned if we want strict alignment,
            # wait: struct.unpack reads unaligned cleanly, so +4 is completely safe!
            pass
        for v in vals:
            buf.extend(struct.pack("<" + fmt, v))
        return self._push(buf)

    def create_vector_offsets(self, offsets: list[int]) -> int:
        n_bytes = 4 + 4 * len(offsets)
        pad = (-n_bytes) & 7
        tbl_end = self._size + n_bytes + pad
        buf = bytearray(struct.pack("<I", len(offsets)))
        for idx, tgt_end in enumerate(offsets):
            elem_end = tbl_end - (4 + idx * 4)
            buf.extend(struct.pack("<I", elem_end - tgt_end))
        return self._push(buf)

    def create_table(self, num_fields: int, entries: list[tuple[int, str, int]]) -> int:
        """entries: list of (fid, type ('u8','i8','i32','u32','f32','off'), val)."""
        body_items: list[tuple[int, int, str, Any]] = []
        table_size = 4
        for fid, typ, val in entries:
            if typ in ("u8", "i8"):
                raw = struct.pack("<" + ("B" if typ == "u8" else "b"), val)
            elif typ in ("i32", "u32", "f32"):
                fmt = {"i32": "i", "u32": "I", "f32": "f"}[typ]
                raw = struct.pack("<" + fmt, val)
            elif typ == "off":
                raw = b"\x00\x00\x00\x00"
            else:
                raise ValueError(typ)
            align = 1 if len(raw) == 1 else 4
            table_size = (table_size + align - 1) & ~(align - 1)
            body_items.append((fid, table_size, typ, val if typ == "off" else raw))
            table_size += 4 if typ == "off" else len(raw)

        vlen = 4 + num_fields * 2
        slots = [0] * num_fields
        for fid, foff, _, _ in body_items:
            slots[fid] = foff
        vt_buf = bytearray(struct.pack("<HH", vlen, table_size))
        for s in slots:
            vt_buf.extend(struct.pack("<H", s))
        vt_end = self._push(vt_buf)

        pad = (-table_size) & 7
        tbl_padded_len = table_size + pad
        tbl_end = self._size + tbl_padded_len
        tbl_buf = bytearray(tbl_padded_len)
        # table - i32 == vt => i32 = -(vt_file_off - tbl_file_off) = -(tbl_end - vt_end)
        tbl_buf[0:4] = struct.pack("<i", -(tbl_end - vt_end))
        for _, foff, typ, data_or_tgt in body_items:
            if typ == "off":
                ptr_end = tbl_end - foff
                tbl_buf[foff : foff + 4] = struct.pack("<I", ptr_end - data_or_tgt)
            else:
                tbl_buf[foff : foff + len(data_or_tgt)] = data_or_tgt
        return self._push(tbl_buf)

    def finish(self, root_table: int, file_id: bytes = b"TFL3") -> bytes:
        root_off = 8 + (self._size - root_table)
        hdr = struct.pack("<I4s", root_off, file_id)
        return hdr + b"".join(reversed(self._chunks))


def build_tflite_model(
    tensors: list[dict[str, Any]],
    operators: list[dict[str, Any]],
    inputs: list[int],
    outputs: list[int],
    description: str = "mt8183-apu-tflite",
) -> bytes:
    """Serialize a quantized model dict cleanly into a standard TFLite v3 binary."""
    fb = _FBBuilder()
    # We must adjust offsets because finish() prepends 8-byte header; actually
    # _FBBuilder writes tables in bottom-up order and finish() shifts all relative
    # offsets identically, EXCEPT root_table! Prepending 8 bytes doesn't shift
    # any relative table->vector/vtable offset inside _buf!
    buf_offs = [fb.create_table(1, [])]  # buffer 0 empty
    tensor_offs = []
    op_codes_seen: list[int] = []
    op_code_map: dict[int, int] = {}

    for t in tensors:
        raw_data = t.get("data")
        if raw_data is not None:
            vec_off = fb.create_bytes(bytes(raw_data))
            b_idx = len(buf_offs)
            buf_offs.append(fb.create_table(1, [(0, "off", vec_off)]))
        else:
            b_idx = 0

        q_off = 0
        if t.get("scale") is not None:
            scales = t["scale"] if isinstance(t["scale"], (list, tuple)) else [t["scale"]]
            zps = t.get("zero_point", [0] * len(scales))
            if not isinstance(zps, (list, tuple)):
                zps = [zps]
            s_vec = fb.create_vector_scalars("f", [float(x) for x in scales], 4)
            z_vec = fb.create_vector_scalars("q", [int(x) for x in zps], 8)
            q_entries = [(2, "off", s_vec), (3, "off", z_vec)]
            if "quantized_dimension" in t:
                q_entries.append((6, "i32", int(t["quantized_dimension"])))
            q_off = fb.create_table(7, q_entries)

        shape_vec = fb.create_vector_scalars("i", [int(d) for d in t["shape"]], 4)
        name_off = fb._create_str(t.get("name", "t"))
        t_entries = [
            (0, "off", shape_vec),
            (1, "i8", int(t.get("dtype", TFL_TENSOR_INT8))),
            (2, "u32", b_idx),
            (3, "off", name_off),
        ]
        if q_off:
            t_entries.append((4, "off", q_off))
        tensor_offs.append(fb.create_table(5, t_entries))

    op_offs = []
    for op in operators:
        code = int(op["op"])
        if code not in op_code_map:
            op_code_map[code] = len(op_codes_seen)
            op_codes_seen.append(code)
        oc_idx = op_code_map[code]

        in_vec = fb.create_vector_scalars("i", [int(x) for x in op["inputs"]], 4)
        out_vec = fb.create_vector_scalars("i", [int(x) for x in op["outputs"]], 4)
        opt_type = 0
        opt_off = 0
        opts = op.get("options", {})
        if code == TFL_OP_CONV_2D:
            opt_type = TFL_OPT_CONV2D
            opt_off = fb.create_table(6, [
                (0, "i8", opts.get("padding", TFL_PAD_SAME)),
                (1, "i32", opts.get("stride_w", 1)),
                (2, "i32", opts.get("stride_h", 1)),
                (3, "i8", opts.get("activation", TFL_ACT_NONE)),
            ])
        elif code == TFL_OP_DEPTHWISE_CONV_2D:
            opt_type = TFL_OPT_DEPTHWISE_CONV2D
            opt_off = fb.create_table(7, [
                (0, "i8", opts.get("padding", TFL_PAD_SAME)),
                (1, "i32", opts.get("stride_w", 1)),
                (2, "i32", opts.get("stride_h", 1)),
                (3, "i32", opts.get("depth_multiplier", 1)),
                (4, "i8", opts.get("activation", TFL_ACT_NONE)),
            ])
        elif code in (TFL_OP_MAX_POOL_2D, TFL_OP_AVERAGE_POOL_2D):
            opt_type = TFL_OPT_POOL2D
            opt_off = fb.create_table(6, [
                (0, "i8", opts.get("padding", TFL_PAD_VALID)),
                (1, "i32", opts.get("stride_w", 2)),
                (2, "i32", opts.get("stride_h", 2)),
                (3, "i32", opts.get("filter_width", 2)),
                (4, "i32", opts.get("filter_height", 2)),
                (5, "i8", opts.get("activation", TFL_ACT_NONE)),
            ])
        elif code == TFL_OP_FULLY_CONNECTED:
            opt_type = TFL_OPT_FULLY_CONNECTED
            opt_off = fb.create_table(4, [(0, "i8", opts.get("activation", TFL_ACT_NONE))])
        elif code == TFL_OP_ADD:
            opt_type = TFL_OPT_ADD
            opt_off = fb.create_table(2, [(0, "i8", opts.get("activation", TFL_ACT_NONE))])
        elif code == TFL_OP_MUL:
            opt_type = TFL_OPT_MUL
            opt_off = fb.create_table(1, [(0, "i8", opts.get("activation", TFL_ACT_NONE))])
        elif code == TFL_OP_SOFTMAX:
            opt_type = TFL_OPT_SOFTMAX
            opt_off = fb.create_table(1, [(0, "f32", float(opts.get("beta", 1.0)))])
        elif code == TFL_OP_CONCATENATION:
            opt_type = TFL_OPT_CONCATENATION
            opt_off = fb.create_table(2, [
                (0, "i32", opts.get("axis", 3)),
                (1, "i8", opts.get("activation", TFL_ACT_NONE)),
            ])
        elif code == TFL_OP_MEAN:
            opt_type = TFL_OPT_REDUCER
            opt_off = fb.create_table(1, [(0, "i8", 1 if opts.get("keep_dims", True) else 0)])

        op_entries = [(0, "u32", oc_idx), (1, "off", in_vec), (2, "off", out_vec)]
        if opt_off:
            op_entries.extend([(3, "u8", opt_type), (4, "off", opt_off)])
        op_offs.append(fb.create_table(5, op_entries))

    oc_offs = [
        fb.create_table(4, [
            (0, "i8", code if code < 127 else 127),
            (2, "i32", 1),
            (3, "i32", code),
        ])
        for code in op_codes_seen
    ]
    sg_in = fb.create_vector_scalars("i", inputs, 4)
    sg_out = fb.create_vector_scalars("i", outputs, 4)
    sg_tensors = fb.create_vector_offsets(tensor_offs)
    sg_ops = fb.create_vector_offsets(op_offs)
    sg_name = fb._create_str("main")
    sg_off = fb.create_table(5, [
        (0, "off", sg_tensors),
        (1, "off", sg_in),
        (2, "off", sg_out),
        (3, "off", sg_ops),
        (4, "off", sg_name),
    ])
    m_ocs = fb.create_vector_offsets(oc_offs)
    m_sgs = fb.create_vector_offsets([sg_off])
    m_bufs = fb.create_vector_offsets(buf_offs)
    m_desc = fb._create_str(description)
    root = fb.create_table(5, [
        (0, "u32", 3),
        (1, "off", m_ocs),
        (2, "off", m_sgs),
        (3, "off", m_desc),
        (4, "off", m_bufs),
    ])
    return fb.finish(root)


def parse_tflite_model(data: bytes | str | Path) -> dict[str, Any]:
    """Parse a TFLite v3 .tflite file or bytes object into a Python IR dict."""
    if isinstance(data, (str, Path)):
        raw = Path(data).read_bytes()
    else:
        raw = bytes(data)
    r = _FBReader(raw)
    opcodes = []
    for oc_tbl in r.vec_tables(r.root, 1):
        dep = r.scalar(oc_tbl, 0, "b", 0)
        code = r.scalar(oc_tbl, 3, "i", 0)
        opcodes.append(code if code != 0 else dep)

    bufs = [r.vec_bytes(b_tbl, 0) for b_tbl in r.vec_tables(r.root, 4)]
    sgs = r.vec_tables(r.root, 2)
    if not sgs:
        raise ValueError("No subgraphs in TFLite model")
    sg = sgs[0]

    tensors = []
    for idx, t_tbl in enumerate(r.vec_tables(sg, 0)):
        shape = r.vec_scalars(t_tbl, 0, "i")
        dtype = r.scalar(t_tbl, 1, "b", 0)
        bidx = r.scalar(t_tbl, 2, "I", 0)
        name = r.string(t_tbl, 3) or f"tensor_{idx}"
        q_tbl = r.indirect(t_tbl, 4)
        scale = r.vec_scalars(q_tbl, 2, "f") if q_tbl else []
        zp = r.vec_scalars(q_tbl, 3, "q") if q_tbl else []
        qdim = r.scalar(q_tbl, 6, "i", 0) if q_tbl else 0
        raw_b = bufs[bidx] if bidx < len(bufs) else b""
        arr = None
        if raw_b and shape:
            np_dt = {
                TFL_TENSOR_FLOAT32: np.float32,
                TFL_TENSOR_INT32: np.int32,
                TFL_TENSOR_UINT8: np.uint8,
                TFL_TENSOR_INT8: np.int8,
            }.get(dtype)
            if np_dt is not None:
                arr = np.frombuffer(raw_b, dtype=np_dt).reshape(shape).copy()
        tensors.append({
            "index": idx,
            "name": name,
            "shape": shape,
            "dtype": dtype,
            "scale": scale,
            "zero_point": zp,
            "qdim": qdim,
            "data": arr,
        })

    ops = []
    for op_tbl in r.vec_tables(sg, 3):
        oc_i = r.scalar(op_tbl, 0, "I", 0)
        code = opcodes[oc_i]
        ins = r.vec_scalars(op_tbl, 1, "i")
        outs = r.vec_scalars(op_tbl, 2, "i")
        opt_tbl = r.indirect(op_tbl, 4)
        opts: dict[str, Any] = {}
        if opt_tbl:
            if code == TFL_OP_CONV_2D:
                opts = {
                    "padding": r.scalar(opt_tbl, 0, "b", 0),
                    "stride_w": r.scalar(opt_tbl, 1, "i", 1),
                    "stride_h": r.scalar(opt_tbl, 2, "i", 1),
                    "activation": r.scalar(opt_tbl, 3, "b", 0),
                }
            elif code == TFL_OP_DEPTHWISE_CONV_2D:
                opts = {
                    "padding": r.scalar(opt_tbl, 0, "b", 0),
                    "stride_w": r.scalar(opt_tbl, 1, "i", 1),
                    "stride_h": r.scalar(opt_tbl, 2, "i", 1),
                    "depth_multiplier": r.scalar(opt_tbl, 3, "i", 1),
                    "activation": r.scalar(opt_tbl, 4, "b", 0),
                }
            elif code in (TFL_OP_MAX_POOL_2D, TFL_OP_AVERAGE_POOL_2D):
                opts = {
                    "padding": r.scalar(opt_tbl, 0, "b", 0),
                    "stride_w": r.scalar(opt_tbl, 1, "i", 1),
                    "stride_h": r.scalar(opt_tbl, 2, "i", 1),
                    "filter_width": r.scalar(opt_tbl, 3, "i", 1),
                    "filter_height": r.scalar(opt_tbl, 4, "i", 1),
                    "activation": r.scalar(opt_tbl, 5, "b", 0),
                }
            elif code in (TFL_OP_FULLY_CONNECTED, TFL_OP_ADD, TFL_OP_MUL):
                opts = {"activation": r.scalar(opt_tbl, 0, "b", 0)}
            elif code == TFL_OP_SOFTMAX:
                opts = {"beta": r.scalar(opt_tbl, 0, "f", 1.0)}
            elif code == TFL_OP_CONCATENATION:
                opts = {
                    "axis": r.scalar(opt_tbl, 0, "i", 3),
                    "activation": r.scalar(opt_tbl, 1, "b", 0),
                }
            elif code == TFL_OP_MEAN:
                opts = {"keep_dims": bool(r.scalar(opt_tbl, 0, "b", 1))}
        ops.append({"op": code, "inputs": ins, "outputs": outs, "options": opts})

    return {
        "tensors": tensors,
        "operators": ops,
        "inputs": r.vec_scalars(sg, 1, "i"),
        "outputs": r.vec_scalars(sg, 2, "i"),
    }


def _make_activation_lut(act: str, scale: float, zp: int) -> bytes:
    """Precompute 256-byte INT8 lookup table for LOGISTIC / TANH / HARD_SWISH."""
    xs = (np.arange(-128, 128, dtype=np.float64) - zp) * scale
    if act == "logistic":
        ys = 1.0 / (1.0 + np.exp(-np.clip(xs, -40.0, 40.0)))
        out_s, out_zp = 1.0 / 256.0, -128
    elif act == "tanh":
        ys = np.tanh(xs)
        out_s, out_zp = 1.0 / 128.0, 0
    elif act == "hard_swish":
        ys = xs * np.clip(xs + 3.0, 0.0, 6.0) / 6.0
        out_s, out_zp = scale, zp
    else:
        raise ValueError(act)
    q = np.clip(np.rint(ys / out_s) + out_zp, -128, 127).astype(np.int8)
    return q.tobytes()


def _make_softmax_exp_lut(in_scale: float, beta: float = 1.0) -> bytes:
    """Precompute 256 x uint32 Q16 exp(-diff * in_scale * beta) LUT."""
    diffs = np.arange(256, dtype=np.float64)
    vals = np.rint(65536.0 * np.exp(-diffs * in_scale * beta)).astype(np.uint32)
    return vals.tobytes()


# ---------------------------------------------------------------------------
# Compiled VP6 APU Runner for TFLite models (single-RPC graph & dual-core split)
# ---------------------------------------------------------------------------
class TFLiteAPURunner:
    """Compile and run quantized INT8 .tflite models on MT8183 dual VP6 DSPs."""

    def __init__(self, model: bytes | str | Path, apu: MTKAPU | None = None,
                 dual_core: bool = False, core: int = 0):
        self.ir = parse_tflite_model(model)
        self._owns_apu = apu is None
        self.apu = apu if apu is not None else MTKAPU()
        self.dual_core = dual_core and self.apu.is_online(0) and self.apu.is_online(1)
        self.core = core
        self._bos: list[Any] = []
        self._plan = self._compile()

    def close(self) -> None:
        for bo in self._bos:
            bo.close()
        self._bos.clear()
        if self._owns_apu:
            self.apu.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _alloc_bo(self, size: int):
        bo = self.apu.alloc_bo(max(64, size))
        self._bos.append(bo)
        return bo

    @staticmethod
    def _t_bytes(t: dict[str, Any]) -> int:
        return int(np.prod(t["shape"]))

    def _t_q(self, tid: int) -> tuple[list[float], list[int]]:
        t = self.ir["tensors"][tid]
        return t["scale"] or [1.0], [int(x) for x in (t["zero_point"] or [0])]

    def _build_conv_step(
        self, step: ApuGraphStep, code: int, op: dict[str, Any],
        a_off: int = 0, c_off: int = 0,
        oh_override: int | None = None, in_h_override: int | None = None,
        pad_top_override: int | None = None,
    ) -> None:
        t_in = self.ir["tensors"][op["inputs"][0]]
        t_flt = self.ir["tensors"][op["inputs"][1]]
        t_out = self.ir["tensors"][op["outputs"][0]]
        has_bias = len(op["inputs"]) >= 3 and op["inputs"][2] >= 0
        dw = code == TFL_OP_DEPTHWISE_CONV_2D
        opts = op["options"]

        _, in_h, in_w, in_c = t_in["shape"]
        _, out_h, out_w, out_c = t_out["shape"]
        _, kh, kw, _ = t_flt["shape"]
        sh, sw = opts.get("stride_h", 1), opts.get("stride_w", 1)
        pad_t = opts.get("_pad_top")
        pad_l = opts.get("_pad_left")
        if pad_t is None or pad_l is None:
            _, pad_t = _same_valid_pad(in_h, kh, sh, opts.get("padding", TFL_PAD_SAME))
            _, pad_l = _same_valid_pad(in_w, kw, sw, opts.get("padding", TFL_PAD_SAME))

        s_in, zp_in = self._t_q(op["inputs"][0])
        s_flt, zp_flt = self._t_q(op["inputs"][1])
        s_out, zp_out = self._t_q(op["outputs"][0])
        act_min, act_max = _act_bounds(opts.get("activation", TFL_ACT_NONE), s_out[0], zp_out[0])

        step.op = APU_GRAPH_OP_DEPTHWISE_CONV2D_I8 if dw else APU_GRAPH_OP_CONV2D_I8
        step.a_off = a_off
        step.c_off = c_off
        c = step.u.conv
        c.in_h = in_h_override if in_h_override is not None else in_h
        c.in_w = in_w
        c.in_c = in_c
        c.out_h = oh_override if oh_override is not None else out_h
        c.out_w = out_w
        c.out_c = in_c if dw else out_c
        c.kh = kh
        c.kw = kw
        c.stride_h = sh
        c.stride_w = sw
        c.pad_top = pad_top_override if pad_top_override is not None else pad_t
        c.pad_left = pad_l
        c.zp_in = zp_in[0]
        c.zp_filt = zp_flt[0]
        c.zp_out = zp_out[0]
        c.mult = act_min
        c.shift = act_max
        c.flags = APU_GEMM_FLAG_PER_CHANNEL
        c.has_bias = 1 if has_bias else 0

    def _compile(self) -> dict[str, Any]:
        tensors = self.ir["tensors"]
        ops = self.ir["operators"]
        # Pack all constant weights / LUTs in one static RO buffer per core,
        # biases in one static bias buffer, qparams in one static qp buffer,
        # and assign dynamic tensor offsets into ping/pong scratch buffers!
        const_chunks = bytearray()
        const_loc: dict[tuple[int, str], tuple[int, int]] = {}

        def add_const(key: tuple[int, str], raw: bytes) -> int:
            if key in const_loc:
                return const_loc[key][0]
            while len(const_chunks) & 15:
                const_chunks.append(0)
            off = len(const_chunks)
            const_chunks.extend(raw)
            const_loc[key] = (off, len(raw))
            return off

        # Assign tensor aliases (RESHAPE shares upstream tensor buffer)
        alias = {i: i for i in range(len(tensors))}
        for op in ops:
            if op["op"] == TFL_OP_RESHAPE:
                alias[op["outputs"][0]] = alias[op["inputs"][0]]

        # Collect active dynamic activation tensors and alternate across two scratch pools
        in_tid = alias[self.ir["inputs"][0]]
        out_tid = alias[self.ir["outputs"][0]]
        in_size = self._t_bytes(tensors[in_tid])
        out_size = self._t_bytes(tensors[out_tid])

        # Simple bump offsets for dynamic activations in bo_actA (bo=1) vs bo_actB (bo=2)
        # Assign each non-const tensor to a distinct slot inside a single unified
        # activation arena (`bo=1` or ping/pong `bo=2,3` if all fit <=64KiB!).
        dyn_off: dict[int, int] = {}
        dyn_bo: dict[int, int] = {}
        tcm_ok = True
        act_sizes = [self._t_bytes(t) for t in tensors if t["data"] is None]
        if max(act_sizes, default=0) > 65536:
            tcm_ok = False

        # Liveness-aware TCM_PINGPONG allocator across bo=2 and bo=3 (2 x 64 KiB).
        active_ops = [op for op in ops if op["op"] != TFL_OP_RESHAPE]
        last_use: dict[int, int] = {out_tid: len(active_ops)}
        for idx, op in enumerate(active_ops):
            for tid in op["inputs"]:
                if tid >= 0 and tensors[tid]["data"] is None:
                    aid = alias[tid]
                    last_use[aid] = max(last_use.get(aid, -1), idx)

        free_list: dict[int, list[tuple[int, int]]] = {2: [], 3: []}
        hi: dict[int, int] = {2: 0, 3: 0}
        alloc_info: dict[int, tuple[int, int, int]] = {}

        def _tcm_alloc(bo_id: int, sz: int) -> int | None:
            fl = free_list[bo_id]
            for k, (foff, fsz) in enumerate(fl):
                if fsz >= sz:
                    fl.pop(k)
                    if fsz > sz:
                        fl.append((foff + sz, fsz - sz))
                        fl.sort()
                    return foff
            if hi[bo_id] + sz <= 65536:
                off = hi[bo_id]
                hi[bo_id] += sz
                return off
            return None

        def _tcm_free(bo_id: int, off: int, sz: int) -> None:
            fl = free_list[bo_id]
            fl.append((off, sz))
            fl.sort()
            merged: list[tuple[int, int]] = []
            for s, l in fl:
                if merged and merged[-1][0] + merged[-1][1] == s:
                    ps, pl = merged[-1]
                    merged[-1] = (ps, pl + l)
                else:
                    merged.append((s, l))
            free_list[bo_id] = merged

        if tcm_ok:
            in_sz64 = (in_size + 63) & ~63
            off0 = _tcm_alloc(2, in_sz64)
            if off0 is None:
                tcm_ok = False
            else:
                dyn_bo[in_tid] = 2
                dyn_off[in_tid] = off0
                alloc_info[in_tid] = (2, off0, in_sz64)

        for idx, op in enumerate(active_ops):
            if not tcm_ok:
                break
            oid = alias[op["outputs"][0]]
            if oid not in dyn_off:
                sz = (self._t_bytes(tensors[oid]) + 63) & ~63
                in0 = alias[op["inputs"][0]]
                pref = 3 if dyn_bo.get(in0, 2) == 2 else 2
                placed = None
                for side in (pref, 5 - pref):
                    off = _tcm_alloc(side, sz)
                    if off is not None:
                        placed = (side, off)
                        break
                if placed is None:
                    tcm_ok = False
                    break
                dyn_bo[oid], dyn_off[oid] = placed
                alloc_info[oid] = (placed[0], placed[1], sz)
            # Release inputs whose last use was this step
            for tid in op["inputs"]:
                if tid >= 0 and tensors[tid]["data"] is None:
                    aid = alias[tid]
                    if last_use.get(aid, -1) == idx and aid in alloc_info:
                        bo_id, off, sz = alloc_info.pop(aid)
                        _tcm_free(bo_id, off, sz)

        if not tcm_ok:
            # Fallback to large DRAM scratch arena (bo=1)
            arena_off = 0
            dyn_off.clear()
            dyn_bo.clear()
            for idx, t in enumerate(tensors):
                aid = alias[idx]
                if t["data"] is not None or aid in dyn_off:
                    continue
                sz = (self._t_bytes(tensors[aid]) + 63) & ~63
                dyn_bo[aid] = 1
                dyn_off[aid] = arena_off
                arena_off += sz
            arena_size = max(64, arena_off)
        else:
            arena_size = 65536

        # Build steps list
        steps: list[ApuGraphStep] = []
        op_meta: list[dict[str, Any]] = []
        for op in ops:
            code = op["op"]
            if code == TFL_OP_RESHAPE:
                continue
            st = ApuGraphStep()
            in0 = alias[op["inputs"][0]]
            out0 = alias[op["outputs"][0]]
            st.a_bo = dyn_bo[in0]
            st.a_off = dyn_off[in0]
            st.b_bo = APU_GRAPH_BO_NONE
            st.c_bo = dyn_bo[out0]
            st.c_off = dyn_off[out0]
            st.bias_bo = APU_GRAPH_BO_NONE
            st.qparams_bo = APU_GRAPH_BO_NONE

            if code in (TFL_OP_CONV_2D, TFL_OP_DEPTHWISE_CONV_2D):
                flt_tid = op["inputs"][1]
                flt = tensors[flt_tid]["data"]
                if code == TFL_OP_DEPTHWISE_CONV_2D:
                    flt = flt.reshape(-1)
                else:
                    flt = flt.reshape(-1)
                b_bo_idx = 4 if tcm_ok else 2
                st.b_bo = b_bo_idx
                st.b_off = add_const((flt_tid, "flt"), flt.astype(np.int8).tobytes())

                if len(op["inputs"]) >= 3 and op["inputs"][2] >= 0:
                    btid = op["inputs"][2]
                    braw = tensors[btid]["data"].astype(np.int32).tobytes()
                    st.bias_bo = b_bo_idx
                    st.bias_off = add_const((btid, "bias"), braw)

                s_in, _ = self._t_q(op["inputs"][0])
                s_flt, _ = self._t_q(flt_tid)
                s_out, _ = self._t_q(op["outputs"][0])
                out_ch = tensors[out0]["shape"][-1]
                if len(s_flt) == 1:
                    s_flt = s_flt * out_ch
                q_arr = np.empty((out_ch, 2), dtype=np.int32)
                for ch in range(out_ch):
                    m, sh = quantize_multiplier((s_in[0] * s_flt[ch]) / s_out[0])
                    q_arr[ch, 0] = m
                    q_arr[ch, 1] = sh
                st.qparams_bo = b_bo_idx
                st.qparams_off = add_const((id(op), "qp"), q_arr.tobytes())
                self._build_conv_step(st, code, op, a_off=st.a_off, c_off=st.c_off)
                op_meta.append({"kind": "conv", "op": op, "step": st})

            elif code == TFL_OP_FULLY_CONNECTED:
                w_tid = op["inputs"][1]
                w_arr = tensors[w_tid]["data"]  # TFLite [N, K]
                n_out, k_in = w_arr.shape
                w_t = np.ascontiguousarray(w_arr.T, dtype=np.int8)  # [K, N]
                b_bo_idx = 4 if tcm_ok else 2
                st.b_bo = b_bo_idx
                st.b_off = add_const((w_tid, "fc_t"), w_t.tobytes())

                has_bias = len(op["inputs"]) >= 3 and op["inputs"][2] >= 0
                if has_bias:
                    btid = op["inputs"][2]
                    st.bias_bo = b_bo_idx
                    st.bias_off = add_const((btid, "bias"), tensors[btid]["data"].astype(np.int32).tobytes())

                m_rows = self._t_bytes(tensors[in0]) // k_in
                s_in, zp_in = self._t_q(op["inputs"][0])
                s_w, zp_w = self._t_q(w_tid)
                s_out, zp_out = self._t_q(op["outputs"][0])
                act_min, act_max = _act_bounds(op["options"].get("activation", TFL_ACT_NONE), s_out[0], zp_out[0])
                if len(s_w) == 1:
                    s_w = s_w * n_out
                q_arr = np.empty((n_out, 2), dtype=np.int32)
                for ch in range(n_out):
                    m, sh = quantize_multiplier((s_in[0] * s_w[ch]) / s_out[0])
                    q_arr[ch, 0] = m
                    q_arr[ch, 1] = sh
                st.qparams_bo = b_bo_idx
                st.qparams_off = add_const((id(op), "qp"), q_arr.tobytes())

                st.op = APU_GRAPH_OP_GEMM_I8
                g = st.u.gemm
                g.m = m_rows
                g.n = n_out
                g.k = k_in
                g.zp_a = zp_in[0]
                g.zp_b = zp_w[0]
                g.zp_out = zp_out[0]
                g.mult = act_min
                g.shift = act_max
                g.flags = APU_GEMM_FLAG_PER_CHANNEL
                g.has_bias = 1 if has_bias else 0
                op_meta.append({"kind": "fc", "op": op, "step": st})

            elif code in (TFL_OP_MAX_POOL_2D, TFL_OP_AVERAGE_POOL_2D, TFL_OP_MEAN):
                _, in_h, in_w, in_c = tensors[in0]["shape"]
                _, out_h, out_w, _ = tensors[out0]["shape"]
                opts = op["options"]
                if code == TFL_OP_MEAN:
                    kh, kw, sh, sw, pt, pl = in_h, in_w, 1, 1, 0, 0
                    st.op = APU_GRAPH_OP_AVGPOOL_I8
                else:
                    kh, kw = opts.get("filter_height", 2), opts.get("filter_width", 2)
                    sh, sw = opts.get("stride_h", 2), opts.get("stride_w", 2)
                    _, pt = _same_valid_pad(in_h, kh, sh, opts.get("padding", TFL_PAD_VALID))
                    _, pl = _same_valid_pad(in_w, kw, sw, opts.get("padding", TFL_PAD_VALID))
                    st.op = APU_GRAPH_OP_MAXPOOL_I8 if code == TFL_OP_MAX_POOL_2D else APU_GRAPH_OP_AVGPOOL_I8
                s_in, zp_in = self._t_q(op["inputs"][0])
                s_out, zp_out = self._t_q(op["outputs"][0])
                act_min, act_max = _act_bounds(opts.get("activation", TFL_ACT_NONE), s_out[0], zp_out[0])
                p = st.u.avgpool
                p.in_h, p.in_w, p.in_c = in_h, in_w, in_c
                p.out_h, p.out_w = out_h, out_w
                p.kh, p.kw, p.stride_h, p.stride_w = kh, kw, sh, sw
                p.pad_top, p.pad_left = pt, pl
                p.zp_in, p.zp_out = zp_in[0], zp_out[0]
                if code in (TFL_OP_AVERAGE_POOL_2D, TFL_OP_MEAN) and (s_in[0] != s_out[0] or zp_in[0] != zp_out[0]):
                    p.mult, p.shift = quantize_multiplier(s_in[0] / s_out[0])
                else:
                    p.mult, p.shift = 0, 0
                p.act_min, p.act_max = act_min, act_max
                op_meta.append({"kind": "pool", "op": op, "step": st})

            elif code == TFL_OP_ADD:
                in1 = alias[op["inputs"][1]]
                st.b_bo = dyn_bo[in1]
                st.b_off = dyn_off[in1]
                s_a, zp_a = self._t_q(op["inputs"][0])
                s_b, zp_b = self._t_q(op["inputs"][1])
                s_o, zp_o = self._t_q(op["outputs"][0])
                max_s = max(s_a[0], s_b[0]) * 2.0
                ma, sha = quantize_multiplier(s_a[0] / (s_o[0] * (1 << 0)))
                # Use common left-shift scale: scale_a/out = (m_a/2^31) * 2^(-sh)
                # Adjust ma, mb to a shared right shift = max(sha, shb)
                mb, shb = quantize_multiplier(s_b[0] / s_o[0])
                # Actually scale inputs into common 2*max_s intermediate or direct common shift:
                # Recompute ma, mb for common shift = min(sha, shb) (smaller right-shift => larger value!)
                common_sh = min(sha, shb)
                # Make sure neither overflows 31-bit mult when scaled to common_sh:
                # Wait: larger shift means smaller multiplier! So take min right shift -> max multiplier -> clamp!
                # Even cleaner: pick target_sh so max(s_a, s_b)/s_o * 2^target_sh fits in [0.5, 1.0)
                _, common_sh = quantize_multiplier(max(s_a[0], s_b[0]) / s_o[0])
                real_scale_pow = 2.0 ** common_sh
                ma = int(round((s_a[0] / s_o[0]) * real_scale_pow * (1 << 31)))
                mb = int(round((s_b[0] / s_o[0]) * real_scale_pow * (1 << 31)))
                if max(ma, mb) >= (1 << 31):
                    ma >>= 1
                    mb >>= 1
                    common_sh -= 1
                st.op = APU_GRAPH_OP_ADD_I8
                a = st.u.add
                a.count = self._t_bytes(tensors[out0])
                a.zp_a, a.zp_b, a.zp_out = zp_a[0], zp_b[0], zp_o[0]
                a.mult_a, a.mult_b, a.shift = ma, mb, common_sh
                a.flags = APU_GEMM_FLAG_RELU if op["options"].get("activation", 0) == TFL_ACT_RELU else 0
                op_meta.append({"kind": "add", "op": op, "step": st})

            elif code == TFL_OP_MUL:
                in1 = alias[op["inputs"][1]]
                if tensors[in1]["data"] is not None:
                    b_bo_idx = 4 if tcm_ok else 2
                    st.b_bo = b_bo_idx
                    st.b_off = add_const((in1, "mul_b"), tensors[in1]["data"].astype(np.int8).tobytes())
                else:
                    st.b_bo = dyn_bo[in1]
                    st.b_off = dyn_off[in1]
                s_a, zp_a = self._t_q(op["inputs"][0])
                s_b, zp_b = self._t_q(op["inputs"][1])
                s_o, zp_o = self._t_q(op["outputs"][0])
                m, sh = quantize_multiplier((s_a[0] * s_b[0]) / s_o[0])
                st.op = APU_GRAPH_OP_MUL_I8
                mu = st.u.mul
                mu.count = self._t_bytes(tensors[out0])
                mu.b_count = self._t_bytes(tensors[in1])
                mu.zp_a, mu.zp_b, mu.zp_out = zp_a[0], zp_b[0], zp_o[0]
                mu.mult, mu.shift = m, sh
                mu.flags = APU_GEMM_FLAG_RELU if op["options"].get("activation", 0) == TFL_ACT_RELU else 0
                op_meta.append({"kind": "mul", "op": op, "step": st})

            elif code == TFL_OP_CONCATENATION:
                if len(op["inputs"]) != 2:
                    raise NotImplementedError("Only 2-input CONCATENATION supported")
                in1 = alias[op["inputs"][1]]
                st.b_bo = dyn_bo[in1]
                st.b_off = dyn_off[in1]
                axis = op["options"].get("axis", 3)
                shape_o = tensors[out0]["shape"]
                if axis < 0:
                    axis += len(shape_o)
                outer = int(np.prod(shape_o[:axis])) if axis > 0 else 1
                a_bytes = self._t_bytes(tensors[in0]) // outer
                b_bytes = self._t_bytes(tensors[in1]) // outer
                st.op = APU_GRAPH_OP_CONCAT_I8
                st.u.concat.outer = outer
                st.u.concat.a_bytes = a_bytes
                st.u.concat.b_bytes = b_bytes
                op_meta.append({"kind": "concat", "op": op, "step": st})

            elif code in (TFL_OP_LOGISTIC, TFL_OP_TANH, TFL_OP_HARD_SWISH):
                act_name = {
                    TFL_OP_LOGISTIC: "logistic",
                    TFL_OP_TANH: "tanh",
                    TFL_OP_HARD_SWISH: "hard_swish",
                }[code]
                s_in, zp_in = self._t_q(op["inputs"][0])
                lut_raw = _make_activation_lut(act_name, s_in[0], zp_in[0])
                b_bo_idx = 4 if tcm_ok else 2
                st.op = APU_GRAPH_OP_LUT_I8
                st.b_bo = b_bo_idx
                st.b_off = add_const((id(op), "lut"), lut_raw)
                st.u.lut.count = self._t_bytes(tensors[out0])
                st.u.lut.flags = 0
                op_meta.append({"kind": "lut", "op": op, "step": st})

            elif code == TFL_OP_SOFTMAX:
                s_in, _ = self._t_q(op["inputs"][0])
                _, zp_o = self._t_q(op["outputs"][0])
                beta = op["options"].get("beta", 1.0)
                exp_lut = _make_softmax_exp_lut(s_in[0], beta)
                b_bo_idx = 4 if tcm_ok else 2
                dim = tensors[out0]["shape"][-1]
                outer = self._t_bytes(tensors[out0]) // dim
                st.op = APU_GRAPH_OP_SOFTMAX_I8
                st.b_bo = b_bo_idx
                st.b_off = add_const((id(op), "sm_lut"), exp_lut)
                st.u.softmax.outer = outer
                st.u.softmax.dim = dim
                st.u.softmax.zp_out = zp_o[0]
                op_meta.append({"kind": "softmax", "op": op, "step": st})

            else:
                raise NotImplementedError(f"Unsupported TFLite BuiltinOperator {code}")

            steps.append(st)

        # Allocate persistent single-core EXEC_GRAPH BOs
        bo_steps = self._alloc_bo(len(steps) * 128)
        step_arr = (ApuGraphStep * len(steps))(*steps)
        bo_steps.write(bytes(step_arr))
        bo_const = self._alloc_bo(max(64, len(const_chunks)))
        if const_chunks:
            bo_const.write(bytes(const_chunks))

        if tcm_ok:
            bo_p0 = self._alloc_bo(65536)
            bo_p1 = self._alloc_bo(65536)
            bo_dummy = self._alloc_bo(64)
            data_bos = [bo_dummy, bo_p0, bo_p1, bo_const]
            g_flags = APU_GRAPH_FLAG_TCM_PINGPONG
        else:
            bo_arena = self._alloc_bo(arena_size)
            data_bos = [bo_arena, bo_const]
            g_flags = 0

        # Optionally prepare dual-core per-layer BO pairs (separate BOs per core!)
        dual_layers = []
        if self.dual_core:
            # Build per-layer parallel execution entries for heavy spatial Conv2D/DWConv2D/GEMM
            # and single-core fallback steps for lightweight tail layers
            bo_const_c1 = self._alloc_bo(max(64, len(const_chunks)))
            if const_chunks:
                bo_const_c1.write(bytes(const_chunks))
            bo_steps_c0 = self._alloc_bo(256)
            bo_steps_c1 = self._alloc_bo(256)
            max_slice_bytes = max(act_sizes + [in_size, out_size, 64])
            bo_in_c0 = self._alloc_bo(max_slice_bytes)
            bo_out_c0 = self._alloc_bo(max_slice_bytes)
            bo_in_c1 = self._alloc_bo(max_slice_bytes)
            bo_out_c1 = self._alloc_bo(max_slice_bytes)
            dual_layers = {
                "bo_const_c0": bo_const,
                "bo_const_c1": bo_const_c1,
                "bo_steps_c0": bo_steps_c0,
                "bo_steps_c1": bo_steps_c1,
                "bo_in_c0": bo_in_c0,
                "bo_out_c0": bo_out_c0,
                "bo_in_c1": bo_in_c1,
                "bo_out_c1": bo_out_c1,
                "op_meta": op_meta,
            }

        return {
            "tcm_ok": tcm_ok,
            "g_flags": g_flags,
            "bo_steps": bo_steps,
            "num_steps": len(steps),
            "data_bos": data_bos,
            "in_tid": in_tid,
            "out_tid": out_tid,
            "in_size": in_size,
            "out_size": out_size,
            "in_bo": data_bos[dyn_bo[in_tid] - 1],
            "out_bo": data_bos[dyn_bo[out_tid] - 1],
            "in_off": dyn_off[in_tid],
            "out_off": dyn_off[out_tid],
            "in_shape": tuple(tensors[in_tid]["shape"]),
            "out_shape": tuple(tensors[out_tid]["shape"]),
            "alias": alias,
            "dual": dual_layers,
        }

    def infer(self, inp: np.ndarray) -> tuple[np.ndarray, int]:
        """Run one quantized inference and return (int8 output array, VP6 cycles)."""
        p = self._plan
        arr = np.ascontiguousarray(inp, dtype=np.int8)
        if not self.dual_core:
            # Zero-copy into mapped BO slice
            in_view = np.frombuffer(p["in_bo"]._bo_view if hasattr(p["in_bo"], "_bo_view") else b"", dtype=np.int8) if False else None
            # Use ctypes memmove into bo.write when offset == 0, else whole bo
            if p["in_off"] == 0:
                p["in_bo"].write(arr.tobytes())
            else:
                buf = bytearray(p["in_bo"].read())
                buf[p["in_off"] : p["in_off"] + p["in_size"]] = arr.tobytes()
                p["in_bo"].write(bytes(buf))
            cyc = self.apu.exec_graph(
                p["bo_steps"], p["num_steps"], p["data_bos"],
                flags=p["g_flags"], core=self.core,
            )
            raw_out = p["out_bo"].read(p["out_off"] + p["out_size"])
            out_arr = np.frombuffer(
                raw_out, dtype=np.int8, count=p["out_size"], offset=p["out_off"]
            ).reshape(p["out_shape"]).copy()
            return out_arr, cyc

        return self._infer_dual_frame(arr)

    def _infer_dual_frame(self, arr: np.ndarray) -> tuple[np.ndarray, int]:
        """Execute a single frame using spatial/row dual-core parallelism on heavy layers."""
        p = self._plan
        d = p["dual"]
        alias = p["alias"]
        act_bufs: dict[int, np.ndarray] = {p["in_tid"]: arr.reshape(p["in_shape"])}
        tot_cyc = 0

        for m in d["op_meta"]:
            op = m["op"]
            st: ApuGraphStep = m["step"]
            in0 = alias[op["inputs"][0]]
            out0 = alias[op["outputs"][0]]
            x = act_bufs[in0]
            out_shape = tuple(self.ir["tensors"][out0]["shape"])

            if m["kind"] == "conv":
                c = st.u.conv
                macs = c.out_h * c.out_w * c.out_c * c.kh * c.kw * (1 if st.op == APU_GRAPH_OP_DEPTHWISE_CONV2D_I8 else c.in_c)
                if c.out_h >= 2 and macs >= 200_000:
                    oh0 = c.out_h // 2
                    oh1 = c.out_h - oh0
                    end0 = min(c.in_h - 1, (oh0 - 1) * c.stride_h - c.pad_top + c.kh - 1)
                    in_h0 = max(1, end0 + 1)

                    start1 = oh0 * c.stride_h - c.pad_top
                    if start1 < 0:
                        pad_top1 = -start1
                        in_off1 = 0
                    else:
                        pad_top1 = 0
                        in_off1 = start1
                    end1 = min(c.in_h - 1, (c.out_h - 1) * c.stride_h - c.pad_top + c.kh - 1)
                    in_h1 = max(1, min(c.in_h - in_off1, end1 - in_off1 + 1))

                    s0 = ApuGraphStep()
                    s0.op = st.op
                    s0.a_bo, s0.b_bo, s0.c_bo = 1, 3, 2
                    s0.bias_bo = 3 if st.bias_bo != APU_GRAPH_BO_NONE else APU_GRAPH_BO_NONE
                    s0.qparams_bo = 3 if st.qparams_bo != APU_GRAPH_BO_NONE else APU_GRAPH_BO_NONE
                    s0.b_off, s0.bias_off, s0.qparams_off = st.b_off, st.bias_off, st.qparams_off
                    s0.u.conv = c
                    s0.u.conv.in_h = in_h0
                    s0.u.conv.out_h = oh0

                    s1 = ApuGraphStep()
                    s1.op = st.op
                    s1.a_bo, s1.b_bo, s1.c_bo = 1, 3, 2
                    s1.bias_bo = s0.bias_bo
                    s1.qparams_bo = s0.qparams_bo
                    s1.b_off, s1.bias_off, s1.qparams_off = st.b_off, st.bias_off, st.qparams_off
                    s1.u.conv = c
                    s1.u.conv.in_h = in_h1
                    s1.u.conv.out_h = oh1
                    s1.u.conv.pad_top = pad_top1

                    d["bo_in_c0"].write(np.ascontiguousarray(x[:, :in_h0]).tobytes())
                    d["bo_in_c1"].write(np.ascontiguousarray(x[:, in_off1:in_off1 + in_h1]).tobytes())
                    d["bo_steps_c0"].write(bytes(s0))
                    d["bo_steps_c1"].write(bytes(s1))

                    j0 = self.apu.exec_graph_submit(
                        d["bo_steps_c0"], 1,
                        [d["bo_in_c0"], d["bo_out_c0"], d["bo_const_c0"]], core=0,
                    )
                    j1 = self.apu.exec_graph_submit(
                        d["bo_steps_c1"], 1,
                        [d["bo_in_c1"], d["bo_out_c1"], d["bo_const_c1"]], core=1,
                    )
                    cyc0 = self.apu.exec_graph_wait(j0)
                    cyc1 = self.apu.exec_graph_wait(j1)
                    tot_cyc += max(cyc0, cyc1)

                    row_bytes = c.out_w * c.out_c
                    b0 = d["bo_out_c0"].read(oh0 * row_bytes)
                    b1 = d["bo_out_c1"].read(oh1 * row_bytes)
                    out_arr = np.empty(out_shape, dtype=np.int8)
                    out_arr[:, :oh0] = np.frombuffer(b0, dtype=np.int8).reshape((1, oh0, c.out_w, c.out_c))
                    out_arr[:, oh0:] = np.frombuffer(b1, dtype=np.int8).reshape((1, oh1, c.out_w, c.out_c))
                    act_bufs[out0] = out_arr
                    continue

            elif m["kind"] == "fc" and st.u.gemm.m >= 2 and (st.u.gemm.m * st.u.gemm.n * st.u.gemm.k >= 200_000):
                g = st.u.gemm
                m0 = g.m // 2
                m1 = g.m - m0
                x_flat = np.ascontiguousarray(x.reshape((g.m, g.k)), dtype=np.int8)

                s0 = ApuGraphStep()
                s0.op = APU_GRAPH_OP_GEMM_I8
                s0.a_bo, s0.b_bo, s0.c_bo = 1, 3, 2
                s0.bias_bo = 3 if st.bias_bo != APU_GRAPH_BO_NONE else APU_GRAPH_BO_NONE
                s0.qparams_bo = 3 if st.qparams_bo != APU_GRAPH_BO_NONE else APU_GRAPH_BO_NONE
                s0.b_off, s0.bias_off, s0.qparams_off = st.b_off, st.bias_off, st.qparams_off
                s0.u.gemm = g
                s0.u.gemm.m = m0

                s1 = ApuGraphStep()
                s1.op = APU_GRAPH_OP_GEMM_I8
                s1.a_bo, s1.b_bo, s1.c_bo = 1, 3, 2
                s1.bias_bo = s0.bias_bo
                s1.qparams_bo = s0.qparams_bo
                s1.b_off, s1.bias_off, s1.qparams_off = st.b_off, st.bias_off, st.qparams_off
                s1.u.gemm = g
                s1.u.gemm.m = m1

                d["bo_in_c0"].write(x_flat[:m0].tobytes())
                d["bo_in_c1"].write(x_flat[m0:].tobytes())
                d["bo_steps_c0"].write(bytes(s0))
                d["bo_steps_c1"].write(bytes(s1))

                j0 = self.apu.exec_graph_submit(
                    d["bo_steps_c0"], 1,
                    [d["bo_in_c0"], d["bo_out_c0"], d["bo_const_c0"]], core=0,
                )
                j1 = self.apu.exec_graph_submit(
                    d["bo_steps_c1"], 1,
                    [d["bo_in_c1"], d["bo_out_c1"], d["bo_const_c1"]], core=1,
                )
                cyc0 = self.apu.exec_graph_wait(j0)
                cyc1 = self.apu.exec_graph_wait(j1)
                tot_cyc += max(cyc0, cyc1)
                out_arr = np.empty((g.m, g.n), dtype=np.int8)
                out_arr[:m0] = np.frombuffer(d["bo_out_c0"].read(m0 * g.n), dtype=np.int8).reshape((m0, g.n))
                out_arr[m0:] = np.frombuffer(d["bo_out_c1"].read(m1 * g.n), dtype=np.int8).reshape((m1, g.n))
                act_bufs[out0] = out_arr.reshape(out_shape)
                continue

            # Single-core step (bo=1 in, bo=2 out, bo=3 const or bo=2 second-in)
            s = ApuGraphStep()
            s.op = st.op
            s.a_bo, s.c_bo = 1, 2
            s.b_bo = st.b_bo
            s.bias_bo = 3 if st.bias_bo != APU_GRAPH_BO_NONE else APU_GRAPH_BO_NONE
            s.qparams_bo = 3 if st.qparams_bo != APU_GRAPH_BO_NONE else APU_GRAPH_BO_NONE
            s.b_off, s.bias_off, s.qparams_off = st.b_off, st.bias_off, st.qparams_off
            s.u = st.u
            d["bo_in_c0"].write(np.ascontiguousarray(x, dtype=np.int8).tobytes())
            data_bos = [d["bo_in_c0"], d["bo_out_c0"], d["bo_const_c0"]]
            if len(op["inputs"]) >= 2 and m["kind"] in ("add", "mul", "concat") and self.ir["tensors"][op["inputs"][1]]["data"] is None:
                # Place second dynamic input into bo=4 (index 4 -> data_bos[3])
                x1 = act_bufs[alias[op["inputs"][1]]]
                d["bo_in_c1"].write(np.ascontiguousarray(x1, dtype=np.int8).tobytes())
                s.b_bo = 4
                s.b_off = 0
                data_bos.append(d["bo_in_c1"])
            elif s.b_bo != APU_GRAPH_BO_NONE:
                s.b_bo = 3
            d["bo_steps_c0"].write(bytes(s))
            tot_cyc += self.apu.exec_graph(d["bo_steps_c0"], 1, data_bos, core=0)
            out_n = int(np.prod(out_shape))
            act_bufs[out0] = np.frombuffer(
                d["bo_out_c0"].read(out_n), dtype=np.int8, count=out_n
            ).reshape(out_shape).copy()

        # Resolve final output (in case final op was RESHAPE)
        final_tid = p["out_tid"]
        return act_bufs[final_tid].reshape(p["out_shape"]).copy(), tot_cyc


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Evaluator for TFLite INT8 verification
# ---------------------------------------------------------------------------
def tflite_ref_infer(model: bytes | str | Path, inp: np.ndarray) -> np.ndarray:
    ir = parse_tflite_model(model)
    tensors = ir["tensors"]
    vals: dict[int, np.ndarray] = {}
    for idx, t in enumerate(tensors):
        if t["data"] is not None:
            vals[idx] = t["data"]
    vals[ir["inputs"][0]] = np.asarray(inp, dtype=np.int8).reshape(tensors[ir["inputs"][0]]["shape"]).copy()

    def t_q(tid: int):
        t = tensors[tid]
        return t["scale"] or [1.0], [int(z) for z in (t["zero_point"] or [0])]

    for op in ir["operators"]:
        c = op["op"]
        in0 = op["inputs"][0]
        out0 = op["outputs"][0]
        x = vals[in0]
        opts = op["options"]
        out_shape = tuple(tensors[out0]["shape"])

        if c == TFL_OP_RESHAPE:
            vals[out0] = x.reshape(out_shape).copy()
        elif c in (TFL_OP_CONV_2D, TFL_OP_DEPTHWISE_CONV_2D):
            dw = c == TFL_OP_DEPTHWISE_CONV_2D
            flt = vals[op["inputs"][1]]
            bias = vals[op["inputs"][2]] if len(op["inputs"]) >= 3 and op["inputs"][2] >= 0 else None
            _, in_h, in_w, in_c = x.shape
            _, oh, ow, oc = out_shape
            _, kh, kw, _ = flt.shape
            sh, sw = opts.get("stride_h", 1), opts.get("stride_w", 1)
            _, pt = _same_valid_pad(in_h, kh, sh, opts.get("padding", TFL_PAD_SAME))
            _, pl = _same_valid_pad(in_w, kw, sw, opts.get("padding", TFL_PAD_SAME))
            s_i, zp_i = t_q(in0)
            s_f, zp_f = t_q(op["inputs"][1])
            s_o, zp_o = t_q(out0)
            if len(s_f) == 1:
                s_f = s_f * oc
            amin, amax = _act_bounds(opts.get("activation", 0), s_o[0], zp_o[0])
            qps = [quantize_multiplier((s_i[0] * s_f[ch]) / s_o[0]) for ch in range(oc)]
            out = np.empty(out_shape, dtype=np.int8)
            for oy in range(oh):
                for ox in range(ow):
                    for ch in range(oc):
                        acc = int(bias[ch]) if bias is not None else 0
                        for ky in range(kh):
                            iy = oy * sh - pt + ky
                            if 0 <= iy < in_h:
                                for kx in range(kw):
                                    ix = ox * sw - pl + kx
                                    if 0 <= ix < in_w:
                                        if dw:
                                            acc += (int(x[0, iy, ix, ch]) - zp_i[0]) * (int(flt[0, ky, kx, ch]) - zp_f[0])
                                        else:
                                            for ic in range(in_c):
                                                acc += (int(x[0, iy, ix, ic]) - zp_i[0]) * (int(flt[ch, ky, kx, ic]) - zp_f[0])
                        m, shf = qps[ch]
                        out[0, oy, ox, ch] = _requant_i32_to_i8_ref(acc, m, shf, zp_o[0], amin, amax)
            vals[out0] = out
        elif c == TFL_OP_FULLY_CONNECTED:
            w = vals[op["inputs"][1]]
            bias = vals[op["inputs"][2]] if len(op["inputs"]) >= 3 and op["inputs"][2] >= 0 else None
            n_out, k_in = w.shape
            m_rows = x.size // k_in
            xf = x.reshape((m_rows, k_in))
            s_i, zp_i = t_q(in0)
            s_w, zp_w = t_q(op["inputs"][1])
            s_o, zp_o = t_q(out0)
            if len(s_w) == 1:
                s_w = s_w * n_out
            amin, amax = _act_bounds(opts.get("activation", 0), s_o[0], zp_o[0])
            out = np.empty((m_rows, n_out), dtype=np.int8)
            for i in range(m_rows):
                for j in range(n_out):
                    acc = int(bias[j]) if bias is not None else 0
                    for p_i in range(k_in):
                        acc += (int(xf[i, p_i]) - zp_i[0]) * (int(w[j, p_i]) - zp_w[0])
                    m, shf = quantize_multiplier((s_i[0] * s_w[j]) / s_o[0])
                    out[i, j] = _requant_i32_to_i8_ref(acc, m, shf, zp_o[0], amin, amax)
            vals[out0] = out.reshape(out_shape)
        elif c in (TFL_OP_MAX_POOL_2D, TFL_OP_AVERAGE_POOL_2D, TFL_OP_MEAN):
            _, in_h, in_w, in_c = x.shape
            _, oh, ow, _ = out_shape
            if c == TFL_OP_MEAN:
                kh, kw, sh, sw, pt, pl = in_h, in_w, 1, 1, 0, 0
            else:
                kh, kw = opts.get("filter_height", 2), opts.get("filter_width", 2)
                sh, sw = opts.get("stride_h", 2), opts.get("stride_w", 2)
                _, pt = _same_valid_pad(in_h, kh, sh, opts.get("padding", TFL_PAD_VALID))
                _, pl = _same_valid_pad(in_w, kw, sw, opts.get("padding", TFL_PAD_VALID))
            s_i, zp_i = t_q(in0)
            s_o, zp_o = t_q(out0)
            amin, amax = _act_bounds(opts.get("activation", 0), s_o[0], zp_o[0])
            out = np.empty(out_shape, dtype=np.int8)
            for oy in range(oh):
                for ox in range(ow):
                    iy0 = oy * sh - pt
                    ix0 = ox * sw - pl
                    patch = x[0, max(0, iy0):min(in_h, iy0 + kh), max(0, ix0):min(in_w, ix0 + kw), :]
                    if c == TFL_OP_MAX_POOL_2D:
                        out[0, oy, ox] = np.clip(patch.max(axis=(0, 1)), amin, amax)
                    else:
                        cnt = patch.shape[0] * patch.shape[1]
                        sums = patch.astype(np.int32).sum(axis=(0, 1))
                        out[0, oy, ox] = np.clip(np.rint(sums / cnt), amin, amax).astype(np.int8)
            vals[out0] = out
        elif c == TFL_OP_ADD:
            y = vals[op["inputs"][1]]
            s_a, zp_a = t_q(in0)
            s_b, zp_b = t_q(op["inputs"][1])
            s_o, zp_o = t_q(out0)
            real = (x.astype(np.float64) - zp_a[0]) * s_a[0] + (y.astype(np.float64) - zp_b[0]) * s_b[0]
            if opts.get("activation", 0) == TFL_ACT_RELU:
                real = np.maximum(real, 0.0)
            vals[out0] = np.clip(np.rint(real / s_o[0]) + zp_o[0], -128, 127).astype(np.int8)
        elif c == TFL_OP_MUL:
            y = vals[op["inputs"][1]]
            s_a, zp_a = t_q(in0)
            s_b, zp_b = t_q(op["inputs"][1])
            s_o, zp_o = t_q(out0)
            real = ((x.astype(np.float64) - zp_a[0]) * s_a[0]) * ((y.astype(np.float64) - zp_b[0]) * s_b[0])
            if opts.get("activation", 0) == TFL_ACT_RELU:
                real = np.maximum(real, 0.0)
            vals[out0] = np.clip(np.rint(real / s_o[0]) + zp_o[0], -128, 127).astype(np.int8)
        elif c == TFL_OP_CONCATENATION:
            ax = opts.get("axis", 3)
            vals[out0] = np.concatenate([x, vals[op["inputs"][1]]], axis=ax)
        elif c in (TFL_OP_LOGISTIC, TFL_OP_TANH, TFL_OP_HARD_SWISH):
            s_i, zp_i = t_q(in0)
            name = {TFL_OP_LOGISTIC: "logistic", TFL_OP_TANH: "tanh", TFL_OP_HARD_SWISH: "hard_swish"}[c]
            lut = np.frombuffer(_make_activation_lut(name, s_i[0], zp_i[0]), dtype=np.int8)
            vals[out0] = lut[x.astype(np.int32) + 128]
        elif c == TFL_OP_SOFTMAX:
            s_i, _ = t_q(in0)
            _, zp_o = t_q(out0)
            beta = opts.get("beta", 1.0)
            xf = x.reshape((-1, out_shape[-1])).astype(np.float64) * s_i[0] * beta
            exps = np.exp(xf - xf.max(axis=1, keepdims=True))
            probs = exps / exps.sum(axis=1, keepdims=True)
            vals[out0] = np.clip(np.rint(probs * 256.0) + zp_o[0], -128, 127).astype(np.int8).reshape(out_shape)
        else:
            raise NotImplementedError(c)

    return vals[ir["outputs"][0]]


def _self_test_and_benchmark() -> None:
    print("=== TFLite .tflite End-to-End Verification & Dual-Core Benchmark ===")
    rng = np.random.default_rng(42)

    # 1. Build a real .tflite v3 MobileNet-SE-ResNet hybrid INT8 model:
    #    Input[1,32,32,16] -> DWConv3x3(SAME, RELU6) -> PW Conv1x1(32, per-ch, RELU)
    #    -> SE-branch MeanPool -> Conv1x1(32) -> Sigmoid -> Mul(ch broadcast)
    #    -> Conv3x3_a(16) || Conv3x3_b(16) -> Concat(32) -> MeanPool(1,1,32) -> FC(10) -> Softmax
    in_x = rng.integers(-60, 60, size=(1, 32, 32, 16), dtype=np.int8)
    dw_w = rng.integers(-15, 16, size=(1, 3, 3, 16), dtype=np.int8)
    dw_b = rng.integers(-40, 41, size=(16,), dtype=np.int32)
    pw_w = rng.integers(-12, 13, size=(32, 1, 1, 16), dtype=np.int8)
    pw_b = rng.integers(-60, 61, size=(32,), dtype=np.int32)
    se_w = rng.integers(-10, 11, size=(32, 1, 1, 32), dtype=np.int8)
    se_b = rng.integers(-20, 21, size=(32,), dtype=np.int32)
    ca_w = rng.integers(-10, 11, size=(16, 3, 3, 32), dtype=np.int8)
    ca_b = rng.integers(-30, 31, size=(16,), dtype=np.int32)
    cb_w = rng.integers(-10, 11, size=(16, 3, 3, 32), dtype=np.int8)
    cb_b = rng.integers(-30, 31, size=(16,), dtype=np.int32)
    fc_w = rng.integers(-12, 13, size=(10, 32), dtype=np.int8)
    fc_b = rng.integers(-40, 41, size=(10,), dtype=np.int32)

    s_dw_flt = [0.02 + 0.001 * i for i in range(16)]
    s_pw_flt = [0.015 + 0.0005 * i for i in range(32)]
    s_ca_flt = [0.008 + 0.0003 * i for i in range(16)]
    s_cb_flt = [0.008 + 0.0003 * i for i in range(16)]

    tensors = [
        {"name": "input", "shape": [1, 32, 32, 16], "dtype": TFL_TENSOR_INT8, "scale": [0.05], "zero_point": [0]},         # 0
        {"name": "dw_w", "shape": [1, 3, 3, 16], "dtype": TFL_TENSOR_INT8, "scale": s_dw_flt, "zero_point": [0]*16, "data": dw_w.tobytes()}, # 1
        {"name": "dw_b", "shape": [16], "dtype": TFL_TENSOR_INT32, "data": dw_b.tobytes()},                                # 2
        {"name": "dw_out", "shape": [1, 32, 32, 16], "dtype": TFL_TENSOR_INT8, "scale": [0.08], "zero_point": [-128]},     # 3
        {"name": "pw_w", "shape": [32, 1, 1, 16], "dtype": TFL_TENSOR_INT8, "scale": s_pw_flt, "zero_point": [0]*32, "data": pw_w.tobytes()}, # 4
        {"name": "pw_b", "shape": [32], "dtype": TFL_TENSOR_INT32, "data": pw_b.tobytes()},                                # 5
        {"name": "pw_out", "shape": [1, 32, 32, 32], "dtype": TFL_TENSOR_INT8, "scale": [0.06], "zero_point": [-128]},     # 6
        {"name": "se_pool", "shape": [1, 1, 1, 32], "dtype": TFL_TENSOR_INT8, "scale": [0.06], "zero_point": [-128]},      # 7
        {"name": "se_w", "shape": [32, 1, 1, 32], "dtype": TFL_TENSOR_INT8, "scale": [0.02], "zero_point": [0], "data": se_w.tobytes()}, # 8
        {"name": "se_b", "shape": [32], "dtype": TFL_TENSOR_INT32, "data": se_b.tobytes()},                                # 9
        {"name": "se_lin", "shape": [1, 1, 1, 32], "dtype": TFL_TENSOR_INT8, "scale": [0.05], "zero_point": [0]},         # 10
        {"name": "se_sig", "shape": [1, 1, 1, 32], "dtype": TFL_TENSOR_INT8, "scale": [1/256], "zero_point": [-128]},     # 11
        {"name": "se_mul", "shape": [1, 32, 32, 32], "dtype": TFL_TENSOR_INT8, "scale": [0.06], "zero_point": [-128]},     # 12
        {"name": "ca_w", "shape": [16, 3, 3, 32], "dtype": TFL_TENSOR_INT8, "scale": s_ca_flt, "zero_point": [0]*16, "data": ca_w.tobytes()}, # 13
        {"name": "ca_b", "shape": [16], "dtype": TFL_TENSOR_INT32, "data": ca_b.tobytes()},                                # 14
        {"name": "ca_out", "shape": [1, 32, 32, 16], "dtype": TFL_TENSOR_INT8, "scale": [0.08], "zero_point": [-128]},     # 15
        {"name": "cb_w", "shape": [16, 3, 3, 32], "dtype": TFL_TENSOR_INT8, "scale": s_cb_flt, "zero_point": [0]*16, "data": cb_w.tobytes()}, # 16
        {"name": "cb_b", "shape": [16], "dtype": TFL_TENSOR_INT32, "data": cb_b.tobytes()},                                # 17
        {"name": "cb_out", "shape": [1, 32, 32, 16], "dtype": TFL_TENSOR_INT8, "scale": [0.08], "zero_point": [-128]},     # 18
        {"name": "cat_out", "shape": [1, 32, 32, 32], "dtype": TFL_TENSOR_INT8, "scale": [0.08], "zero_point": [-128]},    # 19
        {"name": "gap_out", "shape": [1, 1, 1, 32], "dtype": TFL_TENSOR_INT8, "scale": [0.08], "zero_point": [-128]},     # 20
        {"name": "flat_out", "shape": [1, 32], "dtype": TFL_TENSOR_INT8, "scale": [0.08], "zero_point": [-128]},          # 21
        {"name": "fc_w", "shape": [10, 32], "dtype": TFL_TENSOR_INT8, "scale": [0.02], "zero_point": [0], "data": fc_w.tobytes()}, # 22
        {"name": "fc_b", "shape": [10], "dtype": TFL_TENSOR_INT32, "data": fc_b.tobytes()},                                # 23
        {"name": "logits", "shape": [1, 10], "dtype": TFL_TENSOR_INT8, "scale": [0.1], "zero_point": [0]},                # 24
        {"name": "probs", "shape": [1, 10], "dtype": TFL_TENSOR_INT8, "scale": [1/256], "zero_point": [-128]},            # 25
    ]
    operators = [
        {"op": TFL_OP_DEPTHWISE_CONV_2D, "inputs": [0, 1, 2], "outputs": [3], "options": {"padding": TFL_PAD_SAME, "stride_h": 1, "stride_w": 1, "activation": TFL_ACT_RELU6}},
        {"op": TFL_OP_CONV_2D, "inputs": [3, 4, 5], "outputs": [6], "options": {"padding": TFL_PAD_SAME, "stride_h": 1, "stride_w": 1, "activation": TFL_ACT_RELU}},
        {"op": TFL_OP_MEAN, "inputs": [6], "outputs": [7], "options": {"keep_dims": True}},
        {"op": TFL_OP_CONV_2D, "inputs": [7, 8, 9], "outputs": [10], "options": {"padding": TFL_PAD_VALID, "stride_h": 1, "stride_w": 1, "activation": TFL_ACT_NONE}},
        {"op": TFL_OP_LOGISTIC, "inputs": [10], "outputs": [11], "options": {}},
        {"op": TFL_OP_MUL, "inputs": [6, 11], "outputs": [12], "options": {"activation": TFL_ACT_NONE}},
        {"op": TFL_OP_CONV_2D, "inputs": [12, 13, 14], "outputs": [15], "options": {"padding": TFL_PAD_SAME, "stride_h": 1, "stride_w": 1, "activation": TFL_ACT_RELU}},
        {"op": TFL_OP_CONV_2D, "inputs": [12, 16, 17], "outputs": [18], "options": {"padding": TFL_PAD_SAME, "stride_h": 1, "stride_w": 1, "activation": TFL_ACT_RELU}},
        {"op": TFL_OP_CONCATENATION, "inputs": [15, 18], "outputs": [19], "options": {"axis": 3}},
        {"op": TFL_OP_MEAN, "inputs": [19], "outputs": [20], "options": {"keep_dims": True}},
        {"op": TFL_OP_RESHAPE, "inputs": [20], "outputs": [21], "options": {}},
        {"op": TFL_OP_FULLY_CONNECTED, "inputs": [21, 22, 23], "outputs": [24], "options": {"activation": TFL_ACT_NONE}},
        {"op": TFL_OP_SOFTMAX, "inputs": [24], "outputs": [25], "options": {"beta": 1.0}},
    ]
    model_bytes = build_tflite_model(tensors, operators, [0], [25])
    ref_out = tflite_ref_infer(model_bytes, in_x)

    with MTKAPU() as apu:
        with TFLiteAPURunner(model_bytes, apu=apu, dual_core=False) as r_1c:
            out_1c, cyc_1c = r_1c.infer(in_x)
            diff_1c = int(np.max(np.abs(out_1c.astype(np.int32) - ref_out.astype(np.int32))))
            assert diff_1c <= 1, f"1C TFLite diff={diff_1c}\nout={out_1c}\nref={ref_out}"
            r_1c.infer(in_x)
            t0 = time.monotonic()
            for _ in range(10):
                r_1c.infer(in_x)
            dt_1c = (time.monotonic() - t0) * 100.0
            print(f"[PASS] TFLite v3 13-op SE-ConcatNet 1C (max_diff={diff_1c} LSB): {dt_1c:.2f} ms/frame ({cyc_1c} VP6 cyc)")

        with TFLiteAPURunner(model_bytes, apu=apu, dual_core=True) as r_2c:
            out_2c, cyc_2c = r_2c.infer(in_x)
            diff_2c = int(np.max(np.abs(out_2c.astype(np.int32) - ref_out.astype(np.int32))))
            assert diff_2c <= 1, f"2C TFLite diff={diff_2c}"
            r_2c.infer(in_x)
            t0 = time.monotonic()
            for _ in range(10):
                r_2c.infer(in_x)
            dt_2c = (time.monotonic() - t0) * 100.0
            print(f"[PASS] TFLite v3 13-op SE-ConcatNet 2C single-frame (max_diff={diff_2c} LSB): {dt_2c:.2f} ms/frame")

        # 2. Pure single-frame Conv2D 64x64x16 -> 64x64x32 (1C vs 2C spatial split!)
        large_conv_m = build_tflite_model(
            tensors=[
                {"name": "x", "shape": [1, 64, 64, 16], "dtype": TFL_TENSOR_INT8, "scale": [0.05], "zero_point": [0]},
                {"name": "w", "shape": [32, 3, 3, 16], "dtype": TFL_TENSOR_INT8, "scale": [0.02], "zero_point": [0],
                 "data": rng.integers(-12, 13, size=(32, 3, 3, 16), dtype=np.int8).tobytes()},
                {"name": "b", "shape": [32], "dtype": TFL_TENSOR_INT32,
                 "data": rng.integers(-50, 51, size=(32,), dtype=np.int32).tobytes()},
                {"name": "y", "shape": [1, 64, 64, 32], "dtype": TFL_TENSOR_INT8, "scale": [0.08], "zero_point": [-128]},
            ],
            operators=[{"op": TFL_OP_CONV_2D, "inputs": [0, 1, 2], "outputs": [3],
                        "options": {"padding": TFL_PAD_SAME, "stride_h": 1, "stride_w": 1, "activation": TFL_ACT_RELU}}],
            inputs=[0], outputs=[3],
        )
        lx = rng.integers(-60, 60, size=(1, 64, 64, 16), dtype=np.int8)
        with TFLiteAPURunner(large_conv_m, apu=apu, dual_core=False) as l1, \
             TFLiteAPURunner(large_conv_m, apu=apu, dual_core=True) as l2:
            y1, c1 = l1.infer(lx)
            y2, c2 = l2.infer(lx)
            assert np.array_equal(y1, y2), "1C vs 2C Conv2D spatial split mismatch"
            t0 = time.monotonic()
            for _ in range(10):
                l1.infer(lx)
            ms1 = (time.monotonic() - t0) * 100.0
            t0 = time.monotonic()
            for _ in range(10):
                l2.infer(lx)
            ms2 = (time.monotonic() - t0) * 100.0
            macs = 64 * 64 * 32 * 3 * 3 * 16
            print(
                f"[BENCH] Single-Frame Conv2D 64x64x16->32 ({macs/1e6:.2f}M MACs): "
                f"1C={ms1:.2f} ms ({macs/(ms1*1e-3)/1e6:.1f} MOPS) | "
                f"2C={ms2:.2f} ms ({macs/(ms2*1e-3)/1e6:.1f} MOPS) | speedup={ms1/ms2:.2f}x"
            )


if __name__ == "__main__":
    _self_test_and_benchmark()
