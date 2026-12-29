#!/usr/bin/env python3
"""Requantize engine Q8_0 GGUFs to Q4_K (GGUF type 12), streaming, <1GB RAM.

Source: existing *-q8_0.gguf (Q8_0 blocks: 2B fp16 scale + 32B int8 / 32 elems).
Output: Q4_K blocks (256 elems / 144 B): 2B d + 2B dmin + 12B scales
(16 x 6-bit, llama.cpp packing) + 128B nibbles. K of every 2D weight is a
multiple of 256, so no padding. Non-2D / non-Q8 tensors copied byte-identical.
Embeddings (token_embd, output.weight) stay Q8_0 (engine fast paths).

Error report per tensor: dequant(Q4) vs dequant(Q8): RMSE, max abs, mean rel.
Run: ~/venv-g/bin/python tests/reqquant_q4.py <in.gguf> <out.gguf> [--keep-embed]
"""
import mmap
import struct
import sys
from pathlib import Path

import numpy as np

T_F32, T_Q8, T_Q4K = 0, 8, 12
ALIGN = 32
KEEP_EMBED_PREFIXES = ("token_embd", "output.weight", "output_norm", "tok_embeddings")


def dequant_q8(raw: np.ndarray, nelem: int) -> np.ndarray:
    nb = nelem // 32
    blocks = raw.reshape(nb, 34)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    q = blocks[:, 2:34].view(np.int8).astype(np.float32)
    return (d[:, None] * q).reshape(-1)[:nelem]


def _unpack6bit(sc: np.ndarray) -> np.ndarray:
    b = sc.astype(np.uint64)
    lo = b[:, 0]
    for k in range(1, 8):
        lo |= b[:, k] << (8 * k)
    hi = b[:, 8]
    for k in range(9, 12):
        hi |= b[:, k] << (8 * (k - 8))
    out = np.empty((sc.shape[0], 16), dtype=np.uint16)
    for i in range(10):
        out[:, i] = ((lo >> (6 * i)) & 63).astype(np.uint16)
    out[:, 10] = (((lo >> 60) | (hi << 4)) & 63).astype(np.uint16)
    for i in range(11, 16):
        out[:, i] = ((hi >> (6 * i - 62)) & 63).astype(np.uint16)
    return out


def _pack6bit(vals: np.ndarray) -> np.ndarray:
    lo = np.zeros(vals.shape[0], dtype=np.uint64)
    hi = np.zeros(vals.shape[0], dtype=np.uint64)
    v = vals.astype(np.uint64)
    for i in range(10):
        lo |= (v[:, i] & 63) << (6 * i)
    lo |= (v[:, 10] & 15) << 60
    hi |= (v[:, 10] >> 4)
    for i in range(11, 16):
        hi |= (v[:, i] & 63) << (6 * i - 62)
    out = np.empty((vals.shape[0], 12), dtype=np.uint8)
    for k in range(8):
        out[:, k] = ((lo >> (8 * k)) & 255).astype(np.uint8)
    for k in range(4):
        out[:, 8 + k] = ((hi >> (8 * k)) & 255).astype(np.uint8)
    return out


def dequant_q4k(raw: np.ndarray, nelem: int) -> np.ndarray:
    nb = nelem // 256
    blocks = raw.reshape(nb, 144)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)[:, None, None]
    dmin = blocks[:, 2:4].copy().view(np.float16).astype(np.float32)[:, None, None]
    s = _unpack6bit(blocks[:, 4:16]).astype(np.float32)[:, :, None]
    q = blocks[:, 16:144]
    qv = np.empty((nb, 256), dtype=np.float32)
    qv[:, 0::2] = (q & 0x0F).astype(np.float32)
    qv[:, 1::2] = ((q >> 4) & 0x0F).astype(np.float32)
    qv = qv.reshape(nb, 16, 16)
    return (d * s * qv - dmin * s).reshape(-1)[:nelem]


def quant_q4k_row(x: np.ndarray) -> bytes:
    """One row (len K, K%256==0) -> Q4_K stream. Engine semantics:
    w = s*(d*q - dmin); per superblock d=A/472.5, dmin=A/63 (A=max|x|);
    per 16-elem subblock s = ceil(63*max(-lo,hi)/A); q = round((x + s*dmin)/(s*d))."""
    nb = x.size // 256
    xb = x.reshape(nb, 256)
    A = np.abs(xb).max(axis=1)
    Asafe = np.where(A > 0, A, 1.0)
    d = (A / 472.5).astype(np.float16)
    dmin = (A / 63.0).astype(np.float16)
    d32 = d.astype(np.float32)[:, None, None]
    dm32 = dmin.astype(np.float32)[:, None, None]
    sub = xb.reshape(nb, 16, 16)
    lo = sub.min(axis=2)
    hi = sub.max(axis=2)
    m = np.maximum(-lo, hi)
    s = np.ceil(63.0 * m / Asafe[:, None])
    s = np.clip(s, 0, 63).astype(np.uint16)
    s3 = s.astype(np.float32)[:, :, None]
    step = s3 * d32
    q = np.where(step > 0, np.round((sub + s3 * dm32) / np.where(step > 0, step, 1.0)), 0.0)
    q = np.clip(q, 0, 15).astype(np.uint8).reshape(nb, 256)
    qs = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    out = np.empty((nb, 144), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(nb, 2)
    out[:, 2:4] = dmin.view(np.uint8).reshape(nb, 2)
    out[:, 4:16] = _pack6bit(s)
    out[:, 16:144] = qs
    return out.tobytes()


SZ = {0: 4, 1: 2}  # GGML tensor types present: 0=F32, 1=F16 (8=Q8_0 special-cased)


def size_of(ty, nelem):
    if ty == 8:
        return nelem // 32 * 34
    if ty in SZ:
        return nelem * SZ[ty]
    raise ValueError(f"tensor type {ty}")


def read_str(f):
    n, = struct.unpack("<Q", f.read(8))
    return f.read(n).decode()


def read_val(f, t):
    # GGUF metadata types: 0..7 ints/floats (1,1,2,2,4,4,4,1 B), 8=str, 9=arr, 10..12=8B
    if t == 0: return struct.unpack("<b", f.read(1))[0]
    if t == 1: return struct.unpack("<B", f.read(1))[0]
    if t == 2: return struct.unpack("<h", f.read(2))[0]
    if t == 3: return struct.unpack("<H", f.read(2))[0]
    if t == 4: return struct.unpack("<i", f.read(4))[0]
    if t == 5: return struct.unpack("<I", f.read(4))[0]
    if t == 6: return struct.unpack("<f", f.read(4))[0]
    if t == 7: return struct.unpack("<?", f.read(1))[0]
    if t == 8: return read_str(f)
    if t == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        return (et, [read_val(f, et) for _ in range(n)])
    if t == 10: return struct.unpack("<q", f.read(8))[0]
    if t == 11: return struct.unpack("<Q", f.read(8))[0]
    if t == 12: return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"kv type {t}")


def write_val(f, t, v):
    fmt = {0: "<b", 1: "<B", 2: "<h", 3: "<H", 4: "<i", 5: "<I", 6: "<f", 7: "<?",
           10: "<q", 11: "<Q", 12: "<d"}
    if t == 8:
        b = v.encode("utf-8")
        f.write(struct.pack("<Q", len(b)) + b)
    elif t == 9:
        et, arr = v
        f.write(struct.pack("<IQ", et, len(arr)))
        for x in arr:
            write_val(f, et, x)
    else:
        f.write(struct.pack(fmt[t], v))


def read_header(f):
    magic, ver, nt, nkv = struct.unpack("<IIQQ", f.read(24))
    assert magic == 0x46554747 and ver == 3
    kvs = []
    for _ in range(nkv):
        k = read_str(f)
        t, = struct.unpack("<I", f.read(4))
        kvs.append((k, t, read_val(f, t)))
    tensors = []
    for _ in range(nt):
        name = read_str(f)
        nd, = struct.unpack("<I", f.read(4))
        dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        t, off = struct.unpack("<IQ", f.read(12))
        tensors.append({"name": name, "dims": dims, "type": t, "off": off})
    # engine: data_base = align-up(end of tensor infos); offsets relative to it
    data_base = (f.tell() + ALIGN - 1) & ~(ALIGN - 1)
    return kvs, tensors, data_base


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    keep_embed = "--keep-embed" in sys.argv
    fin = open(inp, "rb")
    kvs, tensors, data_base = read_header(fin)
    mm = mmap.mmap(fin.fileno(), 0, access=mmap.ACCESS_READ)
    # pass 1: plan sizes
    off = 0
    plan = []
    for t in tensors:
        dims, ty = t["dims"], t["type"]
        nelem = 1
        for d in dims:
            nelem *= d
        nd = len(dims)
        is_embed = keep_embed and any(t["name"].startswith(p) for p in KEEP_EMBED_PREFIXES)
        req = ty == 8 and nd == 2 and dims[1] % 256 == 0 and not is_embed
        if req:
            nb = dims[0] * (dims[1] // 256) * 144
            nty = 12
        elif ty == 8:
            nb = nelem // 32 * 34
            nty = 8
        else:
            nb = size_of(ty, nelem)
            nty = ty
        off = (off + 31) & ~31
        plan.append((req, nty, nb, off))
        off += nb
    # pass 2: emit
    fout = open(outp, "wb")
    fout.write(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs)))
    for k, t, v in kvs:
        kb = k.encode("utf-8")
        fout.write(struct.pack("<Q", len(kb)) + kb)
        fout.write(struct.pack("<I", t))
        write_val(fout, t, v)
    for t, (req, nty, nb, off) in zip(tensors, plan):
        nm = t["name"].encode()
        fout.write(struct.pack("<Q", len(nm)) + nm)
        fout.write(struct.pack("<I", len(t["dims"])))
        fout.write(struct.pack("<" + "Q" * len(t["dims"]), *t["dims"]))
        fout.write(struct.pack("<IQ", nty, off))
    H = fout.tell()
    data_base_out = (H + ALIGN - 1) & ~(ALIGN - 1)
    rows = []
    for t, (req, nty, nb, off) in zip(tensors, plan):
        dims, ty = t["dims"], t["type"]
        fout.seek(data_base_out + off)
        nelem = 1
        for d in dims:
            nelem *= d
        if req:
            K = dims[1]
            se = mx = rel = sq = 0.0
            n = 0
            src = data_base + t["off"]
            for r in range(dims[0]):
                raw = np.frombuffer(mm[src:src + (K // 32) * 34], dtype=np.uint8)
                src += (K // 32) * 34
                x = dequant_q8(raw, K)
                qb = quant_q4k_row(x)
                fout.write(qb)
                x4 = dequant_q4k(np.frombuffer(qb, dtype=np.uint8), K)
                e = x4 - x
                se += float((e * e).sum())
                sq += float((x * x).sum())
                mx = max(mx, float(np.abs(e).max()))
                rel += float((np.abs(e) / (np.abs(x) + 1e-6)).sum())
                n += K
            rms = (sq / n) ** 0.5
            rows.append((t["name"], 12, nelem * 34 // 32, nb,
                         (se / n) ** 0.5, mx, rel / n,
                         (se / n) ** 0.5 / max(rms, 1e-9)))
        else:
            sz = size_of(ty, nelem)
            fout.write(mm[data_base + t["off"]:data_base + t["off"] + sz])
            rows.append((t["name"], nty, sz, nb, 0.0, 0.0, 0.0, 0.0))
    fout.close()
    tot_in = sum(r[2] for r in rows)
    tot_out = sum(r[3] for r in rows)
    print(f"{inp} -> {outp}  file={Path(outp).stat().st_size}")
    print(f"{'tensor':44s} {'ty':>3s} {'in':>12s} {'out':>12s} {'rmse':>10s} {'maxabs':>10s} {'meanrel':>9s} {'relrms':>8s}")
    for name, ty, si, so, rm, mx, rl, rr in rows:
        print(f"{name[:44]:44s} {ty:3d} {si:12d} {so:12d} {rm:10.3e} {mx:10.3e} {rl:9.3e} {rr:8.3e}")
    print(f"TOTAL data in={tot_in} out={tot_out}")


if __name__ == "__main__":
    main()