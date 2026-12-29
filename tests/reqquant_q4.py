#!/usr/bin/env python3
"""Requantize engine Q8_0 GGUFs to canonical GGML Q4_K (GGUF type 12), streaming.

Source: existing *-q8_0.gguf (Q8_0 blocks: 2B fp16 scale + 32B int8 / 32 elems).
Output: Q4_K blocks (256 elems / 144 B) in the canonical GGML layout expected by
k_gemv_q4k_1w / EMIT_Q4K_COMPUTE_BLK (see quant_k.py):
  [0:2] d fp16 | [2:4] dmin fp16
  [4:16] 8x6-bit scales + 8x6-bit mins (llama.cpp packed-12B layout)
  [16:144] 128 nibble bytes: 4 chunks x 32 bytes, chunk c low nibbles = elems
           64c..64c+31 (subblock 2c), high nibbles = 64c+32..64c+63 (subblock 2c+1).
`quant_k.quantize_q4k_rows` is a port of llama.cpp quantize_row_q4_K_ref.
Non-Q8 tensors copied byte-identical. Embeddings (token_embd, output.weight,
output_norm, tok_embeddings) stay Q8_0 with --keep-embed (and token_embd stays
Q8_0 whenever dims[1] % 256 != 0, preserving the legacy plan).

Error report per tensor (stderr): dequant(Q4) vs dequant(Q8): rmse, max abs,
mean rel, relrms. Output may be `-` (stdout) for streaming to a remote host;
ALL logs go to stderr so stdout is pure GGUF bytes. The final stderr line
reports SHA256 and SIZE of the emitted stream.

Run: ~/venv-g/bin/python tests/reqquant_q4.py <in.gguf> <out.gguf|-> [--keep-embed]
Env: REQ_WORKERS (default 3), REQ_CHUNK_BLOCKS (default 4096).
"""
import hashlib
import mmap
import multiprocessing as mp
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from quant_k import quantize_q4k_rows, dequantize_q4k_rows

T_F32, T_Q8, T_Q4K = 0, 8, 12
ALIGN = 32
KEEP_EMBED_PREFIXES = ("token_embd", "output.weight", "output_norm", "tok_embeddings")


def dequant_q8(raw: np.ndarray, nelem: int) -> np.ndarray:
    nb = nelem // 32
    blocks = raw.reshape(nb, 34)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1, 1)
    q = blocks[:, 2:34].view(np.int8).astype(np.float32)
    return (d * q).reshape(-1)[:nelem]


def size_of(ty, nelem):
    if ty == 8:
        return nelem // 32 * 34
    if ty == 0:
        return nelem * 4
    if ty == 1:
        return nelem * 2
    raise ValueError(f"tensor type {ty}")


def read_str(f):
    n, = struct.unpack("<Q", f.read(8))
    return f.read(n).decode()


def read_val(f, t):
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
    data_base = (f.tell() + ALIGN - 1) & ~(ALIGN - 1)
    return kvs, tensors, data_base


class HashedOut:
    def __init__(self, stream):
        self.s = stream
        self.h = hashlib.sha256()
        self.n = 0

    def write(self, b):
        self.s.write(b)
        self.h.update(b)
        self.n += len(b)

    def flush(self):
        self.s.flush()


_SRC_MM = None
_SRC_F = None


def _init_worker(path):
    global _SRC_MM, _SRC_F
    _SRC_F = open(path, "rb")
    _SRC_MM = mmap.mmap(_SRC_F.fileno(), 0, access=mmap.ACCESS_READ)


def _quant_chunk(task):
    src_off, nblocks = task
    nbytes = nblocks * 272  # 256 elems: 8 Q8_0 blocks * 34 B
    raw = np.frombuffer(_SRC_MM[src_off:src_off + nbytes], dtype=np.uint8)
    x = dequant_q8(raw, nblocks * 256).astype(np.float32)
    qb = quantize_q4k_rows(x.reshape(nblocks, 256))
    x4 = dequantize_q4k_rows(qb, nblocks, 256).reshape(-1)
    e = x4 - x
    se = float(np.dot(e, e))
    sq = float(np.dot(x, x))
    mx = float(np.abs(e).max()) if e.size else 0.0
    rel = float((np.abs(e) / (np.abs(x) + 1e-6)).sum())
    return qb, se, sq, mx, rel, int(x.size)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    keep_embed = "--keep-embed" in sys.argv
    if len(args) != 2:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    inp, outp = args
    workers = int(os.environ.get("REQ_WORKERS", "3"))
    chunk_blocks = int(os.environ.get("REQ_CHUNK_BLOCKS", "4096"))

    fin = open(inp, "rb")
    kvs, tensors, data_base = read_header(fin)
    mm = mmap.mmap(fin.fileno(), 0, access=mmap.ACCESS_READ)

    off = 0
    plan = []
    for t in tensors:
        dims, ty = t["dims"], t["type"]
        nelem = 1
        for d in dims:
            nelem *= d
        nd = len(dims)
        is_embed = keep_embed and any(t["name"].startswith(p) for p in KEEP_EMBED_PREFIXES)
        req = ty == T_Q8 and nd == 2 and dims[1] % 256 == 0 and not is_embed
        if req:
            assert nelem % 256 == 0, (t["name"], dims)
            nb = nelem // 256 * 144
            nty = T_Q4K
        elif ty == T_Q8:
            nb = nelem // 32 * 34
            nty = T_Q8
        else:
            nb = size_of(ty, nelem)
            nty = ty
        off = (off + 31) & ~31
        plan.append((req, nty, nb, off))
        off += nb

    if outp == "-":
        out_stream = sys.stdout.buffer
    else:
        out_stream = open(outp, "wb")
    fout = HashedOut(out_stream)

    fout.write(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs)))
    for k, t, v in kvs:
        kb = k.encode("utf-8")
        fout.write(struct.pack("<Q", len(kb)) + kb)
        fout.write(struct.pack("<I", t))
        write_val(fout, t, v)
    for t, (req, nty, nb, toff) in zip(tensors, plan):
        nm = t["name"].encode()
        fout.write(struct.pack("<Q", len(nm)) + nm)
        fout.write(struct.pack("<I", len(t["dims"])))
        fout.write(struct.pack("<" + "Q" * len(t["dims"]), *t["dims"]))
        fout.write(struct.pack("<IQ", nty, toff))
    H = fout.n
    data_base_out = (H + ALIGN - 1) & ~(ALIGN - 1)
    if data_base_out > H:
        fout.write(b"\x00" * (data_base_out - H))

    pool = None
    if workers > 1:
        pool = mp.get_context("fork").Pool(
            workers, initializer=_init_worker, initargs=(inp,))
    else:
        _init_worker(inp)

    rows = []
    tot_se = tot_sq = 0.0
    worst_relrms = 0.0
    t_start = time.time()
    for idx, (t, (req, nty, nb, toff)) in enumerate(zip(tensors, plan)):
        dims, ty = t["dims"], t["type"]
        nelem = 1
        for d in dims:
            nelem *= d
        cur = fout.n - data_base_out
        if cur != toff:
            raise RuntimeError(f"offset mismatch at {t['name']}: cur={cur} want={toff}")
        if req:
            nblocks = nelem // 256
            src = data_base + t["off"]
            tasks = []
            b = 0
            while b < nblocks:
                cb = min(chunk_blocks, nblocks - b)
                tasks.append((src + b * 272, cb))
                b += cb
            se_sum = sq_sum = rel_sum = mx_all = 0.0
            n_all = 0
            results = pool.imap(_quant_chunk, tasks, chunksize=1) if pool else map(_quant_chunk, tasks)
            for qb, se, sq, mx, rel, n in results:
                fout.write(qb)
                se_sum += se
                sq_sum += sq
                mx_all = max(mx_all, mx)
                rel_sum += rel
                n_all += n
            rmse = (se_sum / n_all) ** 0.5
            rms = (sq_sum / n_all) ** 0.5
            relrms = rmse / max(rms, 1e-12)
            worst_relrms = max(worst_relrms, relrms)
            tot_se += se_sum
            tot_sq += sq_sum
            rows.append((t["name"], 12, nelem * 34 // 32, nb,
                         rmse, mx_all, rel_sum / n_all, relrms))
        else:
            sz = size_of(ty, nelem)
            fout.write(mm[data_base + t["off"]:data_base + t["off"] + sz])
            rows.append((t["name"], nty, sz, nb, 0.0, 0.0, 0.0, 0.0))
        if (idx + 1) % 200 == 0:
            fout.flush()
            print(f"[{idx+1}/{len(tensors)}] {time.time()-t_start:.0f}s", file=sys.stderr)

    if pool:
        pool.close()
        pool.join()
    fout.flush()
    if outp != "-":
        out_stream.close()
    tot_in = sum(r[2] for r in rows)
    tot_out = sum(r[3] for r in rows)
    print(f"{inp} -> {outp}  file={fout.n}  time={time.time()-t_start:.1f}s", file=sys.stderr)
    print(f"{'tensor':44s} {'ty':>3s} {'in':>12s} {'out':>12s} {'rmse':>10s} {'maxabs':>10s} {'meanrel':>9s} {'relrms':>8s}", file=sys.stderr)
    for name, nty, si, so, rm, mx, rl, rr in rows:
        print(f"{name[:44]:44s} {nty:3d} {si:12d} {so:12d} {rm:10.3e} {mx:10.3e} {rl:9.3e} {rr:8.3e}", file=sys.stderr)
    print(f"TOTAL data in={tot_in} out={tot_out} worst_relrms={worst_relrms:.4f}", file=sys.stderr)
    print(f"SHA256 {fout.h.hexdigest()} SIZE {fout.n}", file=sys.stderr)


if __name__ == "__main__":
    main()
