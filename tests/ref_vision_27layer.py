#!/usr/bin/env python3
"""Expected full ViT encoder outputs (27 layers) for P3-2b x27 slice.

Same LCG input as ref_vision_patch.py. Runs the whole encoder in
numpy f32 from the vision GGUF: patch+bias+pos, then per layer
LN1/QKV/attn/out/resid/LN2/MLP(fc1,GELU-tanh,fc2)/resid. Prints
B (layer0 out row0, regression), T8/T16/T24 (tap layer outputs
row0), Y (layer26 output row0) hex-bit lines matching serial dumps.
"""
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ref_granite_vision import GGUFProv  # noqa: E402
from ref_vision_patch import lcg_matrix  # noqa: E402


def hx(row):
    return "".join("%08x" % struct.unpack("<I", struct.pack("<f", np.float32(v)))[0]
                   for v in row[:8])


def ln(x, w, b):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-6) * w + b


def gelu_tanh(x):
    return (0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))).astype(np.float32)


def main():
    gg = GGUFProv(sys.argv[1], None)
    X = np.zeros((1024, 1024), dtype=np.float32)
    X[:, :768] = lcg_matrix()
    Wp = gg.get("patch_emb.weight")[:, :768]
    x = X[:, :768] @ Wp.T + gg.get("patch_emb.bias") + gg.get("pos_emb.weight")
    for layer in range(27):
        p = f"blk.{layer}."
        h = ln(x, gg.get(p + "ln1_w"), gg.get(p + "ln1_b"))

        def proj(name):
            return h @ gg.get(f"{p}{name}.weight")[:, :1152].T + gg.get(f"{p}{name}.bias")

        q, k, v = proj("q"), proj("k"), proj("v")
        outs = []
        for hh in range(16):
            qh = q[:, hh * 72:(hh + 1) * 72] * (72 ** -0.5)
            kh = k[:, hh * 72:(hh + 1) * 72]
            vh = v[:, hh * 72:(hh + 1) * 72]
            sc = qh @ kh.T
            ee = np.exp(sc - sc.max(axis=-1, keepdims=True))
            pp = ee / ee.sum(axis=-1, keepdims=True)
            outs.append(pp @ vh)
        concat = np.concatenate(outs, axis=1)
        x = x + concat @ gg.get(p + "out.weight")[:, :1152].T + gg.get(p + "out.bias")
        h2 = ln(x, gg.get(p + "ln2_w"), gg.get(p + "ln2_b"))
        fc1 = h2 @ gg.get(p + "fc1.weight")[:, :1152].T + gg.get(p + "fc1.bias")
        g = gelu_tanh(fc1)
        x = x + g @ gg.get(p + "fc2.weight")[:, :4304].T + gg.get(p + "fc2.bias")
        if layer == 0:
            print("B" + hx(x[0]))
        if layer == 8:
            print("T8" + hx(x[0]))
        if layer == 16:
            print("T16" + hx(x[0]))
        if layer == 24:
            print("T24" + hx(x[0]))
        if layer == 26:
            print("Y" + hx(x[0]))


if __name__ == "__main__":
    main()
