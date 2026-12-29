#!/usr/bin/env python3
"""Streaming relrms of a Q4_K GGUF vs its Q8_0 twin (shared tensor names).

Samples Q4_K blocks evenly (one Q4_K block = 256 values = 8 consecutive Q8
blocks), dequantizes both, accumulates per-tensor and params-weighted
relative RMS error. F32 tensors are skipped (identical payloads).

Usage: python3 relerr_q4_vs_q8.py <q8.gguf> <q4k.gguf> [samples_per_tensor]
"""
import mmap, struct, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_k import dequantize_q4k_rows

MAX_SAMPLES = int(sys.argv[3]) if len(sys.argv) > 3 else 1024


def parse(path):
    f = open(path, "rb")
    magic, ver, nt, nkv = struct.unpack("<IIQQ", f.read(24))
    def rd_str():
        n, = struct.unpack("<Q", f.read(8)); return f.read(n).decode()
    def rd_val(t):
        if t == 8:
            n, = struct.unpack("<Q", f.read(8)); return f.read(n)
        if t == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            return [rd_val(et) for _ in range(n)]
        sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[t]
        return f.read(sz)
    for _ in range(nkv):
        rd_str(); rd_val(struct.unpack("<I", f.read(4))[0])
    T = {}
    for _ in range(nt):
        name = rd_str(); nd, = struct.unpack("<I", f.read(4))
        dims = struct.unpack("<%dQ" % nd, f.read(8 * nd))
        tt, off = struct.unpack("<IQ", f.read(12))
        T[name] = (dims, tt, off)
    ds = ((f.tell() + 31) & ~31)
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    return mm, ds, T


def main():
    mm8, ds8, T8 = parse(sys.argv[1])
    mm4, ds4, T4 = parse(sys.argv[2])
    tot_se = tot_ss = 0.0
    rows = []
    for name in sorted(set(T8) & set(T4)):
        d8, t8, o8 = T8[name]
        d4, t4, o4 = T4[name]
        if t8 != 8 or t4 != 12:
            continue
        n, k = int(d8[1]), int(d8[0])
        nb4 = n * (k // 256)
        s = min(MAX_SAMPLES, nb4)
        idx = np.arange(0, nb4, max(1, nb4 // s))[:s]
        se = ss = 0.0
        for b in idx:
            q8raw = np.frombuffer(bytes(mm8[ds8 + o8 + b * 8 * 34: ds8 + o8 + (b * 8 + 8) * 34]),
                                  dtype=np.uint8).reshape(-1, 34)
            sc = q8raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
            q = q8raw[:, 2:].view(np.int8).astype(np.float32)
            a = (q * sc[:, None]).reshape(-1)                      # 256 values
            b = dequantize_q4k_rows(bytes(mm4[ds4 + o4 + b * 144: ds4 + o4 + (b + 1) * 144]),
                                    1, 256).reshape(-1).astype(np.float32)
            se += float(np.sum((a - b) ** 2)); ss += float(np.sum(b ** 2))
        tot_se += se; tot_ss += ss
        rows.append((name, n, k, se / max(ss, 1e-30)))
    print(f"{'tensor':44s} {'N':>6s} {'K':>6s} relMSE")
    for name, n, k, r in rows:
        print(f"{name:44s} {n:6d} {k:6d} {r:.4f}")
    print(f"TOTAL (params-weighted): relrms = {np.sqrt(tot_se / tot_ss):.4f}")


if __name__ == "__main__":
    main()