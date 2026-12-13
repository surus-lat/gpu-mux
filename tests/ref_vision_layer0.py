#!/usr/bin/env python3
"""Expected layer0-front values for the P3-2b ViT smoke slice 2.

Same LCG patch matrix as ref_vision_patch.py; computes
  x = patches @ patch_emb.W^T + patch_emb.b + pos_emb
  ln = LayerNorm(x, blk0.ln1)          (eps 1e-6, with bias)
  q = ln @ blk0.q.W^T + blk0.q.b
and prints row0 first-8 float bits for ln ('L') and q ('Q') matching
the engine serial dumps.
"""
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ref_granite_vision import GGUFProv  # noqa: E402
from ref_vision_patch import lcg_matrix  # noqa: E402


def layernorm(x, w, b, eps=1e-6):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def hexbits(row):
    return "".join("%08x" % struct.unpack("<I", struct.pack("<f", np.float32(v)))[0]
                   for v in row[:8])


def main():
    gguf_path = sys.argv[1]
    gg = GGUFProv(gguf_path, None)
    X = lcg_matrix()
    Wp = gg.get("patch_emb.weight")[:, :768]
    # GGUF dims [768,1152] -> reader returns [1152,768]
    x = X @ Wp.T + gg.get("patch_emb.bias") + gg.get("pos_emb.weight")
    ln = layernorm(x.astype(np.float64), gg.get("blk.0.ln1_w").astype(np.float64),
                   gg.get("blk.0.ln1_b").astype(np.float64))
    q = ln @ gg.get("blk.0.q.weight")[:, :1152].astype(np.float64).T + gg.get("blk.0.q.bias")
    print("L" + hexbits(ln[0]))
    print("Q" + hexbits(q[0]))
    print("ln[0,:4] =", [float(np.float32(v)) for v in ln[0, :4]])
    print("q[0,:4]  =", [float(np.float32(v)) for v in q[0, :4]])


if __name__ == "__main__":
    main()
