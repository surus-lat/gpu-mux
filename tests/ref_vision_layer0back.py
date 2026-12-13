#!/usr/bin/env python3
"""Expected layer0 back-half values (LN2/MLP/residual) for P3-2b.

Same LCG input as ref_vision_patch.py. Computes full layer0 front +
attention (as ref_vision_attn.py), then LN2, fc1+ bias, GELU-tanh,
fc2+bias, final residual. Prints N (ln2 row0), G (gelu row0),
B (post-residual row0) hex-bit lines matching engine serial dumps.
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
    mu2 = resid.mean(-1, keepdims=True)
    var2 = resid.var(-1, keepdims=True)
    ln2 = (resid - mu2) / np.sqrt(var2 + 1e-6) * gg.get("blk.0.ln2_w") + gg.get("blk.0.ln2_b")
    print("N" + hx(ln2[0]))
    fc1raw = ln2 @ gg.get("blk.0.fc1.weight")[:, :1152].T
    print("F" + hx(fc1raw[0]))
    fc1 = fc1raw + gg.get("blk.0.fc1.bias")
    print("D" + hx(fc1[0]))
    g = (0.5 * fc1 * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (fc1 + 0.044715 * fc1 ** 3)))).astype(np.float32)
    print("G" + hx(g[0]))
    fc2raw = g @ gg.get("blk.0.fc2.weight")[:, :4304].T
    print("E" + hx(fc2raw[0]))
    fin = resid + fc2raw + gg.get("blk.0.fc2.bias")
    print("C" + hx((fc2raw + gg.get("blk.0.fc2.bias"))[0]))
    print("B" + hx(fin[0]))


if __name__ == "__main__":
    main()
