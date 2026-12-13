#!/usr/bin/env python3
"""Expected values for the P3-2b vision patch-embed GEMM smoke test.

Mirrors the engine LCG patch matrix exactly (state = state*1103515245 +
12345 mod 2^32; u = ((state>>16) & 32767); v = u/32768 - 0.5), dequantizes
patch_emb.weight from the converted vision GGUF, and prints output row 0
first 8 floats as hex bit patterns (matching the serial 'VP' dump) plus
their float values.
"""
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ref_granite_vision import GGUFProv  # noqa: E402


def lcg_matrix(rows=1024, cols=768):
    n = rows * cols
    states = np.empty(n, dtype=np.uint64)
    s = np.uint64(12345)
    a = np.uint64(1103515245)
    c = np.uint64(12345)
    mask = np.uint64(0xFFFFFFFF)
    # numpy loop over 786k elements is fine
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        s = (s * a + c) & mask
        u = (int(s) >> 16) & 32767
        out[i] = np.float32(u) * np.float32(1.0 / 32768.0) - np.float32(0.5)
    return out.reshape(rows, cols)


def main():
    gguf_path = sys.argv[1]
    gg = GGUFProv(gguf_path, None)
    W = gg.get("patch_emb.weight")  # [1152, 768] dequantized, GGUF Q8_0
    print("W shape", W.shape, "maxabs", float(np.abs(W).max()))
    X = np.zeros((1024, 1024), dtype=np.float32)
    X[:, :768] = lcg_matrix()
    y0 = W.astype(np.float64) @ X[0].astype(np.float64)
    hexbits = "".join("%08x" % struct.unpack("<I", struct.pack("<f", np.float32(v)))[0]
                      for v in y0[:8])
    print("VP" + hexbits)
    print("y0[:8] =", [float(np.float32(v)) for v in y0[:8]])


if __name__ == "__main__":
    main()
