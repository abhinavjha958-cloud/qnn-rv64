#!/usr/bin/env python3
"""Offline "compiler": convert an int8 TFLite model into static data for the
bare-metal RV64 inference engine.

Outputs (into OUT_DIR):
  model.bin       weights / biases / requant params / input image (binary blob,
                  pulled into the ELF with .incbin)
  model_layers.h  layer table (shapes, strides, quant params, blob offsets,
                  arena offsets, golden output checksums, MAC counts)

Usage: python -I scripts/export_model.py MODEL.tflite GOLDEN.npz OUT_DIR
"""
import math
import os
import sys

import numpy as np
import tflite

OP = {v: k for k, v in tflite.BuiltinOperator.__dict__.items() if not k.startswith("_")}
NPDT = {tflite.TensorType.INT8: np.int8, tflite.TensorType.UINT8: np.uint8,
        tflite.TensorType.INT32: np.int32, tflite.TensorType.INT64: np.int64}

# Engine opcodes (must match src/nn/nn.h)
OP_CONV, OP_DW, OP_ADD, OP_AVGPOOL, OP_FC, OP_SOFTMAX = range(6)
OPNAMES = ["CONV", "DW", "ADD", "AVGPOOL", "FC", "SOFTMAX"]


# ---------------------------------------------------------------- TFLite math
def quantize_multiplier(m):
    """tflite::QuantizeMultiplier (double -> Q31 significand + shift)."""
    if m == 0.0:
        return 0, 0
    q, shift = math.frexp(m)
    q_fixed = int(math.floor(q * (1 << 31) + 0.5)) if q >= 0 else -int(math.floor(-q * (1 << 31) + 0.5))
    if q_fixed == (1 << 31):
        q_fixed //= 2
        shift += 1
    if shift < -31:
        shift, q_fixed = 0, 0
    if shift > 30:
        shift, q_fixed = 30, (1 << 31) - 1
    return q_fixed, shift


def pack_rq(mult, shift, zp, single_round=0):
    """qrequant rs2 operand: [31:0] M, [39:32] shift, [55:40] zero point, [56] rounding mode."""
    assert -(1 << 31) <= mult < (1 << 31) and -128 <= shift <= 127 and -32768 <= zp <= 32767
    return (mult & 0xFFFFFFFF) | ((shift & 0xFF) << 32) | ((zp & 0xFFFF) << 40) | ((single_round & 1) << 56)


def act_range(fused, scale, zp):
    lo, hi = -128, 127
    q = lambda r: zp + int(round(r / scale))
    if fused == tflite.ActivationFunctionType.RELU:
        lo = max(lo, q(0.0))
    elif fused == tflite.ActivationFunctionType.RELU6:
        lo, hi = max(lo, q(0.0)), min(hi, q(6.0))
    elif fused != tflite.ActivationFunctionType.NONE:
        raise NotImplementedError(f"activation {fused}")
    return lo, hi


def same_pad(in_sz, k, s, padding):
    if padding == tflite.Padding.VALID:
        return (in_sz - k) // s + 1, 0
    out = (in_sz + s - 1) // s
    total = max((out - 1) * s + k - in_sz, 0)
    return out, total // 2


def fnv1a(arr):
    h = 0x811C9DC5
    for b in np.ascontiguousarray(arr).view(np.uint8).ravel().tolist():
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


# ---------------------------------------------------------------- model access
class Model:
    def __init__(self, path):
        self.buf = open(path, "rb").read()
        self.m = tflite.Model.GetRootAsModel(self.buf, 0)
        self.g = self.m.Subgraphs(0)

    def t(self, i):
        return self.g.Tensors(i)

    def shape(self, i):
        return [int(x) for x in self.t(i).ShapeAsNumpy()]

    def qp(self, i):
        q = self.t(i).Quantization()
        sc = q.ScaleAsNumpy().astype(np.float64)
        zp = q.ZeroPointAsNumpy().astype(np.int64)
        return sc, zp

    def data(self, i):
        t = self.t(i)
        raw = self.m.Buffers(t.Buffer()).DataAsNumpy()
        return np.frombuffer(raw.tobytes(), dtype=NPDT[t.Type()]).reshape(self.shape(i))

    def ops(self):
        for k in range(self.g.OperatorsLength()):
            op = self.g.Operators(k)
            code = self.m.OperatorCodes(op.OpcodeIndex())
            name = OP[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
            ins = [op.Inputs(j) for j in range(op.InputsLength())]
            outs = [op.Outputs(j) for j in range(op.OutputsLength())]
            yield k, name, op, ins, outs


def options(op, cls):
    o = cls()
    t = op.BuiltinOptions()
    o.Init(t.Bytes, t.Pos)
    return o


# ---------------------------------------------------------------- blob builder
class Blob:
    def __init__(self):
        self.parts, self.size = [], 0

    def add(self, arr, align=64):
        pad = (-self.size) % align
        if pad:
            self.parts.append(b"\0" * pad)
            self.size += pad
        off = self.size
        b = np.ascontiguousarray(arr).tobytes()
        self.parts.append(b)
        self.size += len(b)
        return off

    def bytes(self):
        return b"".join(self.parts)


def main():
    model_path, golden_path, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    M = Model(model_path)
    G = np.load(golden_path)
    gold = lambda ti: G[f"t{ti}"]
    blob = Blob()

    # ---- pass 1: build the engine layer list (tensor ids for liveness)
    alias = {}      # tensor -> tensor whose storage it shares (RESHAPE)
    layers = []     # dicts
    input_tensor = None
    root = lambda ti: alias.get(ti, ti)

    for k, name, op, ins, outs in M.ops():
        if name == "QUANTIZE" and input_tensor is None:
            # uint8 -> int8 input conversion, same scale: done offline.
            src, dst = ins[0], outs[0]
            (s_in, z_in), (s_out, z_out) = M.qp(src), M.qp(dst)
            assert s_in[0] == s_out[0] and z_in[0] - z_out[0] == 128
            x8 = (G["input_u8"].astype(np.int16) - 128).astype(np.int8)
            assert np.array_equal(x8, gold(dst)), "input quantization mismatch"
            input_tensor = dst
            input_blob_off = blob.add(x8)
            continue
        if name == "QUANTIZE":   # final int8 -> uint8 of the softmax: +128, done at print time
            continue
        if name == "RESHAPE":
            alias[outs[0]] = root(ins[0])
            continue

        L = dict(name=name, tflite_idx=k, inp=root(ins[0]), in2=None, out=outs[0],
                 kh=1, kw=1, stride=1, pad_t=0, pad_l=0, macs=0,
                 w_off=0, w2_off=0, b_off=0, bf_off=0, rq_off=0,
                 in_zp=0, in2_zp=0, out_zp=0, act_min=-128, act_max=127,
                 m1=0, s1=0, m2=0, s2=0, mo=0, so=0)
        ish, osh = M.shape(ins[0]), M.shape(outs[0])
        in_sc, in_zp = M.qp(ins[0])
        out_sc, out_zp = M.qp(outs[0])
        L["in_zp"], L["out_zp"] = int(in_zp[0]), int(out_zp[0])
        if len(ish) == 4:
            L["ih"], L["iw"], L["ic"] = ish[1:]
        else:
            L["ih"], L["iw"], L["ic"] = 1, 1, ish[-1]
        if len(osh) == 4:
            L["oh"], L["ow"], L["oc"] = osh[1:]
        else:
            L["oh"], L["ow"], L["oc"] = 1, 1, osh[-1]

        if name in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            w = M.data(ins[1])
            w_sc, w_zp = M.qp(ins[1])
            assert np.all(w_zp == 0), "weights must be symmetric"
            b = M.data(ins[2]).astype(np.int64)
            if name == "CONV_2D":
                o = options(op, tflite.Conv2DOptions)
                L["op"] = OP_CONV
                L["kh"], L["kw"] = w.shape[1], w.shape[2]
                assert o.StrideH() == o.StrideW()
                L["stride"] = o.StrideH()
                oh, L["pad_t"] = same_pad(L["ih"], L["kh"], L["stride"], o.Padding())
                ow, L["pad_l"] = same_pad(L["iw"], L["kw"], L["stride"], o.Padding())
                assert (oh, ow) == (L["oh"], L["ow"])
                fused = o.FusedActivationFunction()
                K = L["kh"] * L["kw"] * L["ic"]
                w2 = w.reshape(L["oc"], K)
            elif name == "DEPTHWISE_CONV_2D":
                o = options(op, tflite.DepthwiseConv2DOptions)
                assert o.DepthMultiplier() == 1
                L["op"] = OP_DW
                L["kh"], L["kw"] = w.shape[1], w.shape[2]
                assert o.StrideH() == o.StrideW()
                L["stride"] = o.StrideH()
                oh, L["pad_t"] = same_pad(L["ih"], L["kh"], L["stride"], o.Padding())
                ow, L["pad_l"] = same_pad(L["iw"], L["kw"], L["stride"], o.Padding())
                assert (oh, ow) == (L["oh"], L["ow"])
                fused = o.FusedActivationFunction()
                w2 = None
            else:
                o = options(op, tflite.FullyConnectedOptions)
                L["op"] = OP_FC
                fused = o.FusedActivationFunction()
                K = L["ic"]
                w2 = w.reshape(L["oc"], K)

            # per-channel requantization parameters
            nch = L["oc"]
            w_sc = np.broadcast_to(w_sc, (nch,))
            rq = np.zeros(nch, dtype=np.uint64)
            for c in range(nch):
                if L["op"] == OP_FC:
                    # GetQuantizedConvolutionMultipler: float32 product, then / out (double)
                    eff = float(np.float32(in_sc[0]) * np.float32(w_sc[c])) / float(out_sc[0])
                else:
                    eff = float(in_sc[0]) * float(w_sc[c]) / float(out_sc[0])
                mm, ss = quantize_multiplier(eff)
                # LiteRT's reference FULLY_CONNECTED rounds once (TFLITE_SINGLE_ROUNDING
                # semantics); its conv kernels use gemmlowp double rounding. Verified
                # against the golden tensors (see EXPERIMENTS.md).
                rq[c] = pack_rq(mm, ss, L["out_zp"], 1 if L["op"] == OP_FC else 0)
            L["act_min"], L["act_max"] = act_range(fused, float(out_sc[0]), L["out_zp"])

            if L["op"] == OP_DW:
                wd = w.reshape(L["kh"], L["kw"], L["ic"]).astype(np.int8)
                L["w_off"] = blob.add(wd)
                L["macs"] = L["oh"] * L["ow"] * L["oc"] * L["kh"] * L["kw"]
                # folded bias, valid for interior output pixels (all taps inside the image)
                bf = b - L["in_zp"] * wd.astype(np.int64).sum(axis=(0, 1))
                L["bf_off"] = blob.add(bf.astype(np.int32))
            else:
                L["w_off"] = blob.add(w.astype(np.int8))          # OHWI / [O][I] original
                # GEMM-friendly copy: rows padded to a multiple of 8 (stem: 27 -> 32)
                Kp = (K + 7) // 8 * 8
                wp = np.zeros((L["oc"], Kp), dtype=np.int8)
                wp[:, :K] = w2
                L["w2_off"] = blob.add(wp) if Kp != K else L["w_off"]
                L["kpad"] = Kp
                L["macs"] = L["oh"] * L["ow"] * L["oc"] * K
                # zero-point folding: sum((a - za) w) + b = sum(a w) + (b - za * sum(w))
                bf = b - L["in_zp"] * w2.astype(np.int64).sum(axis=1)
                assert np.all(np.abs(bf) < (1 << 31))
                L["bf_off"] = blob.add(bf.astype(np.int32))
            L["b_off"] = blob.add(b.astype(np.int32))
            L["rq_off"] = blob.add(rq)

        elif name == "ADD":
            o = options(op, tflite.AddOptions)
            L["op"] = OP_ADD
            L["in2"] = root(ins[1])
            s1, z1 = M.qp(ins[0])
            s2, z2 = M.qp(ins[1])
            assert M.shape(ins[0]) == M.shape(ins[1])
            L["in_zp"], L["in2_zp"] = int(z1[0]), int(z2[0])
            left_shift = 20
            tmis = 2.0 * max(float(s1[0]), float(s2[0]))
            L["m1"], L["s1"] = quantize_multiplier(float(s1[0]) / tmis)
            L["m2"], L["s2"] = quantize_multiplier(float(s2[0]) / tmis)
            L["mo"], L["so"] = quantize_multiplier(tmis / ((1 << left_shift) * float(out_sc[0])))
            assert L["s1"] <= 0 and L["s2"] <= 0 and L["so"] <= 0
            L["act_min"], L["act_max"] = act_range(o.FusedActivationFunction(), float(out_sc[0]), L["out_zp"])

        elif name == "AVERAGE_POOL_2D":
            o = options(op, tflite.Pool2DOptions)
            L["op"] = OP_AVGPOOL
            L["kh"], L["kw"] = o.FilterHeight(), o.FilterWidth()
            assert (L["kh"], L["kw"]) == (L["ih"], L["iw"]) and L["oh"] == 1, "global pool only"
            assert in_sc[0] == out_sc[0] and in_zp[0] == out_zp[0]
            L["act_min"], L["act_max"] = act_range(o.FusedActivationFunction(), float(out_sc[0]), L["out_zp"])

        elif name == "SOFTMAX":
            o = options(op, tflite.SoftmaxOptions)
            L["op"] = OP_SOFTMAX
            beta = float(o.Beta())
            kScaledDiffIntegerBits = 5
            real = min(beta * float(in_sc[0]) * (1 << (31 - kScaledDiffIntegerBits)), (1 << 31) - 1.0)
            L["m1"], L["s1"] = quantize_multiplier(real)            # input_multiplier, left shift
            assert L["s1"] >= 0
            max_in = ((1 << kScaledDiffIntegerBits) - 1) * (1 << (31 - kScaledDiffIntegerBits)) / (1 << L["s1"])
            L["m2"] = -int(math.floor(max_in))                       # diff_min
            assert float(out_sc[0]) == 1.0 / 256 and L["out_zp"] == -128
        else:
            raise NotImplementedError(name)

        L["golden"] = fnv1a(gold(outs[0]).astype(np.int8))
        layers.append(L)

    # ---- pass 2: static arena allocation with liveness (first fit)
    tensors = {}
    order = [input_tensor] + [L["out"] for L in layers]
    last_use = {t: -1 for t in order}
    for i, L in enumerate(layers):
        for t in (L["inp"], L["in2"]):
            if t is not None:
                last_use[t] = i
    last_use[layers[-1]["out"]] = len(layers)
    nbytes = lambda t: int(np.prod(M.shape(t)))
    live = []        # (off, size, tensor)
    arena = 0

    def alloc(t):
        nonlocal arena
        size = (nbytes(t) + 63) // 64 * 64
        live.sort()
        cur = 0
        for off, sz, _ in live:
            if off - cur >= size:
                break
            cur = max(cur, off + sz)
        live.append((cur, size, t))
        arena = max(arena, cur + size)
        tensors[t] = cur

    alloc(input_tensor)
    for i, L in enumerate(layers):
        alloc(L["out"])     # inputs still live while output allocated
        live[:] = [e for e in live if last_use[e[2]] > i]

    for L in layers:
        L["in_off"] = tensors[L["inp"]]
        L["in2_off"] = tensors[L["in2"]] if L["in2"] is not None else 0
        L["out_off"] = tensors[L["out"]]

    # ---- emit
    with open(os.path.join(out_dir, "model.bin"), "wb") as f:
        f.write(blob.bytes())

    fields = ["op", "kh", "kw", "stride", "pad_t", "pad_l", "ih", "iw", "ic", "oh", "ow", "oc",
              "kpad", "in_off", "in2_off", "out_off", "w_off", "w2_off", "b_off", "bf_off", "rq_off",
              "in_zp", "in2_zp", "out_zp", "act_min", "act_max",
              "m1", "s1", "m2", "s2", "mo", "so", "golden", "macs"]
    total_macs = sum(L["macs"] for L in layers)
    with open(os.path.join(out_dir, "model_layers.h"), "w") as f:
        f.write("/* AUTO-GENERATED by scripts/export_model.py -- do not edit */\n")
        f.write("#pragma once\n#include \"nn/nn.h\"\n\n")
        f.write(f"#define N_LAYERS {len(layers)}\n#define ARENA_SIZE {arena}\n")
        f.write(f"#define INPUT_BLOB_OFF {input_blob_off}\n#define INPUT_ARENA_OFF {tensors[input_tensor]}\n")
        f.write(f"#define INPUT_SIZE {nbytes(input_tensor)}\n#define TOTAL_MACS {total_macs}ULL\n")
        f.write(f"#define MODEL_BLOB_SIZE {blob.size}\n")
        im2col = max([L["oh"] * L["ow"] * L["kpad"] for L in layers
                      if L["op"] == OP_CONV and (L["kh"] > 1 or L["stride"] > 1)] + [64])
        f.write(f"#define IM2COL_SIZE {im2col}\n\n")
        f.write("static const layer_t layers[N_LAYERS] = {\n")
        for L in layers:
            L.setdefault("kpad", 0)
            vals = ", ".join(f".{k}={int(L[k]) if k != 'golden' else hex(L[k])}" for k in fields)
            f.write(f"  {{ {vals} }},  /* tflite op {L['tflite_idx']}: {L['name']} */\n")
        f.write("};\n")
    narrow = [L["tflite_idx"] for L in layers if L["op"] in (OP_CONV, OP_DW, OP_FC)
              and (L["act_min"], L["act_max"]) != (-128, 127)]
    print("layers whose fused activation is narrower than int8 saturation:", narrow or "none")
    print(f"layers={len(layers)} blob={blob.size} B arena={arena} B total MACs={total_macs:,}")
    for op in range(6):
        sel = [L for L in layers if L["op"] == op]
        if sel:
            print(f"  {OPNAMES[op]:8s} n={len(sel):3d} MACs={sum(L['macs'] for L in sel):>12,}")
    pw = sum(L["macs"] for L in layers if L["op"] == OP_CONV and L["kh"] == 1)
    print(f"  (1x1 pointwise share of MACs: {100.0 * pw / total_macs:.1f}%)")


if __name__ == "__main__":
    main()
