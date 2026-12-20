#!/usr/bin/env python3
"""Minimal GGUF v3 inspector: metadata + tensor type histogram (host-side)."""
import struct, sys
from collections import Counter

TYPES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",9:"Q8_1",
         10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",
         22:"IQ4_XS",30:"BF16"}

def rd_str(f):
    n, = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8")

def main(path):
    f = open(path, "rb")
    magic, ver, ntensor, nkv = struct.unpack("<IIQQ", f.read(24))
    assert magic == 0x46554747, "not GGUF"
    meta = {}
    for _ in range(nkv):
        k = rd_str(f)
        try:
            t, = struct.unpack("<I", f.read(4))
        except MemoryError:
            print("  !! truncated at", k); break
        if t == 4: v, = struct.unpack("<I", f.read(4))
        elif t == 6: v, = struct.unpack("<f", f.read(4))
        elif t == 7: v, = struct.unpack("<?", f.read(1))
        elif t == 8: v = rd_str(f)
        elif t == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            v = f"array[{n}]of{et}"
            if et == 8:
                for _ in range(n): rd_str(f)
            else: f.read(4*n)
        else: v = f"?{t}"
        meta[k] = v
    for k in sorted(meta):
        if k.startswith("tokenizer.ggml."): continue
        print(f"  {k} = {meta[k]}")
    hist = Counter(); total = 0
    names = []
    for _ in range(ntensor):
        name = rd_str(f)
        nd, = struct.unpack("<I", f.read(4))
        dims = struct.unpack("<" + "Q"*nd, f.read(8*nd))
        t, off = struct.unpack("<IQ", f.read(12))
        names.append((name, dims, TYPES.get(t, t)))
        hist[TYPES.get(t, t)] += 1
        total += off + _block_bytes(dims, t) if False else 0
    print("  tensors:", ntensor, dict(hist))
    for name, dims, t in names[:40]:
        print(f"    {name} {dims} {t}")
    if len(names) > 40: print(f"    ... +{len(names)-40} more")

def _block_bytes(dims, t):
    return 0

if __name__ == "__main__":
    for p in sys.argv[1:]:
        print("==", p)
        main(p)
