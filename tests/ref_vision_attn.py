#!/usr/bin/env python3
"""Expected attention values for P3-2b ViT layer0 (head 0).

Same LCG input as ref_vision_patch.py. Computes patch+bias+pos, LN1,
Q/K/V, head-0 scores (pre-softmax), softmax, attn output head0, and
the post-out-proj residual row0. Prints S/A/R hex-bit lines matching
the engine serial dumps.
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


def main():
    gg = GGUFProv(sys.argv[1], None)
    X = np.zeros((1024, 1024), dtype=np.float32)
    X[:, :768] = lcg_matrix()
    Wp = gg.get("patch_emb.weight")[:, :768]
    x = X[:, :768] @ Wp.T + gg.get("patch_emb.bias") + gg.get("pos_emb.weight")
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    ln = (x - mu) / np.sqrt(var + 1e-6) * gg.get("blk.0.ln1_w") + gg.get("blk.0.ln1_b")

    def proj(name):
        return ln @ gg.get(f"blk.0.{name}.weight")[:, :1152].T + gg.get(f"blk.0.{name}.bias")

    q, k, v = proj("q"), proj("k"), proj("v")
    h = 0
    qs = q[:, h * 72:(h + 1) * 72] * (72 ** -0.5)
    ks = k[:, h * 72:(h + 1) * 72]
    vs = v[:, h * 72:(h + 1) * 72]
    scores = qs @ ks.T
    print("S" + hx(scores[0]))
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    p = e / e.sum(axis=-1, keepdims=True)
    attn = p @ vs
    print("A" + hx(attn[0]))
    # full attention all heads + out proj + residual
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
    resid = x + concat @ gg.get("blk.0.out.weight")[:, :1152].T + gg.get("blk.0.out.bias")
    print("R" + hx(resid[0]))


if __name__ == "__main__":
    main()
