#!/usr/bin/env python3
"""Q4_K layout pin: canonical GGML Q4_K reader vs quant_k vs real files.

Layout (canonical GGML Q4_K, type 12):
  144 B superblock = [0:2] f16 d | [2:4] f16 dmin | [4:16] scales/mins | [16:144] qs.
Scale packing (_pack_scales, get_scale_min_k4), 8 six-bit scales s[], 8 mins m[]:
  p[j]   = s[j] | (s[j+4] >> 4) << 6        j<4
  p[4+j] = m[j] | (m[j+4] >> 4) << 6        j<4
  p[8+j] = (s[j+4] & 0xF) | ((m[j+4] & 0xF) << 4)   j<4
Nibbles: 4 chunks x 32 bytes; chunk c byte l: low nibble = elem 64c+l
(subblock 2c), high nibble = elem 64c+l+32 (subblock 2c+1).
dequant: y = d*s*q - dmin*m.
k_gemv_q4k_1w / EMIT_Q4K_COMPUTE_BLK reads exactly this layout: verified by
running the real SASS in sass_emu on crafted super-blocks (L2 match 3.5e-5,
non-canonical mismatch 1.5e2).
NOTE: tests/reqquant_q4_legacy.py used an incompatible linear 6-bit scale
concat + interleaved nibble packing; files it produced (e.g. Dec 26
granite/cohere/qwen Q4_K GGUFs) fail this layout. reqquant_q4.py now uses
quant_k.quantize_q4k_rows (canonical).
"""
import json, mmap, os, re, struct, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from quant_k import quantize_q4k_rows, dequantize_q4k_rows

ROOT = Path.home()
B = Path(os.environ.get("GPUMUX_GGUF_DIR", ROOT / "gpu-mux/00-engine/baremetal/build"))
COHERE = Path(os.environ.get("GPUMUX_COHERE_Q4", B / "CohereTranscribe2-q4_k.gguf"))
SRC = ROOT / "models/cohere-transcribe-2.0/model.safetensors"


def unpack_spec(p):
    """Spec-independent reader of the 12 packed scale/min bytes."""
    s = [0] * 8
    m = [0] * 8
    for j in range(4):
        s[j] = p[j] & 0x3F
        m[j] = p[4 + j] & 0x3F
        s[4 + j] = (p[8 + j] & 0xF) | ((p[j] >> 6) << 4)
        m[4 + j] = (p[8 + j] >> 4) | ((p[4 + j] >> 6) << 4)
    return s, m


def dequant_sb(blk):
    d = float(np.frombuffer(blk[0:2], dtype="<f2")[0])
    dmin = float(np.frombuffer(blk[2:4], dtype="<f2")[0])
    s, m = unpack_spec(blk[4:16])
    qs = np.frombuffer(blk[16:144], dtype=np.uint8)
    lo = qs & 0xF
    hi = qs >> 4
    q = np.empty(256, dtype=np.uint8)
    for g in range(4):
        q[g * 64:g * 64 + 32] = lo[g * 32:(g + 1) * 32]
        q[g * 64 + 32:(g + 1) * 64] = hi[g * 32:(g + 1) * 32]
    return d, dmin, d * np.repeat(np.array(s, np.float32), 32) * q - dmin * np.repeat(np.array(m, np.float32), 32)


def bf16(raw):
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).copy()


def test_roundtrip():
    for mat in (np.ones((2, 256), np.float32),
                np.tile(np.linspace(-1, 1, 256), (3, 1)).astype(np.float32)):
        p = quantize_q4k_rows(np.ascontiguousarray(mat))
        back = dequantize_q4k_rows(p, mat.shape[0], mat.shape[1])
        rel = np.linalg.norm(back - mat) / np.linalg.norm(mat)
        assert rel < 0.05 and np.isfinite(back).all(), rel
    print("PASS roundtrip (rel < 0.05, finite)")


def test_reader_matches_quant_k():
    rng = np.random.default_rng(3)
    mat = rng.standard_normal((4, 512)).astype(np.float32) * 0.05
    p = quantize_q4k_rows(np.ascontiguousarray(mat))
    dq = dequantize_q4k_rows(p, 4, 512)
    mine = np.empty_like(dq)
    for r in range(4):
        for sb in range(2):
            blk = p[(r * 2 + sb) * 144:(r * 2 + sb + 1) * 144]
            d, dmin, y = dequant_sb(blk)
            mine[r, sb * 256:(sb + 1) * 256] = y
    assert np.allclose(mine, dq, atol=1e-6), float(np.abs(mine - dq).max())
    print("PASS spec-reader == quant_k dequant (allclose 1e-6)")


def gguf_tables(path):
    g = open(path, "rb")
    magic, ver, nt, nkv = struct.unpack("<IIQQ", g.read(24))
    assert magic == 0x46554747
    def rd_str(f):
        n, = struct.unpack("<Q", f.read(8)); return f.read(n).decode()
    def rd_val(f, t):
        if t == 0: return struct.unpack("<b", f.read(1))[0]
        if t in (1, 7): return struct.unpack("<B", f.read(1))[0]
        if t in (2, 3): return struct.unpack("<H", f.read(2))[0]
        if t in (4, 5): return struct.unpack("<I", f.read(4))[0]
        if t == 6: return struct.unpack("<f", f.read(4))[0]
        if t == 8: return rd_str(f)
        if t == 9:
            et, = struct.unpack("<I", f.read(4)); n, = struct.unpack("<Q", f.read(8))
            return [rd_val(f, et) for _ in range(n)]
        if t == 10: return struct.unpack("<q", f.read(8))[0]
        if t == 11: return struct.unpack("<Q", f.read(8))[0]
        if t == 12: return struct.unpack("<d", f.read(8))[0]
        raise ValueError(t)
    for _ in range(nkv):
        rd_str(g); t, = struct.unpack("<I", g.read(4)); rd_val(g, t)
    out = []
    for _ in range(nt):
        name = rd_str(g); nd, = struct.unpack("<I", g.read(4))
        dims = struct.unpack("<%dQ" % nd, g.read(8 * nd))
        tt, off = struct.unpack("<IQ", g.read(12))
        out.append((name, dims, tt, off))
    return g, out, (g.tell() + 31) & ~31


def test_cohere_file_vs_source():
    if not (COHERE.exists() and SRC.exists()):
        print("SKIP cohere file/source"); return
    sf = open(SRC, "rb")
    hlen, = struct.unpack("<Q", sf.read(8))
    header = json.loads(sf.read(hlen))
    mm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
    base = 8 + hlen
    def src_f32(name):
        info = header[name]
        s, e = info["data_offsets"]
        return bf16(mm[base + s:base + e]).reshape(info["shape"])
    g, tensors, ds = gguf_tables(COHERE)
    worst, n_checked = 0.0, 0
    for name, dims, tt, off in tensors:
        if tt != 12: continue
        m = re.match(r"enc\.(\d+)\.ff([12])\.(gate|up|down)\.weight", name)
        if not m: continue
        src = src_f32("encoder.layers.%s.feed_forward%s.%s_proj.weight" % m.groups())
        rows, k = src.shape
        if k % 256: continue
        g.seek(ds + off)
        raw = g.read((k // 256) * 144 * rows)
        dq = dequantize_q4k_rows(raw, rows, k).reshape(rows, k)
        mine = np.empty_like(dq)
        for r in range(rows):
            for sb in range(k // 256):
                d, dmin, y = dequant_sb(raw[(r * (k // 256) + sb) * 144:][:144])
                mine[r, sb * 256:(sb + 1) * 256] = y
        assert np.allclose(mine, dq, atol=1e-6)
        rel = float(np.linalg.norm(dq - src) / np.linalg.norm(src))
        assert np.isfinite(dq).all() and rel < 0.12, (name, rel)
        worst = max(worst, rel); n_checked += 1
    print(f"PASS cohere file ({n_checked} ff tensors): relerr max={worst:.4f} < 0.12, finite")


def q8_dequant_block(raw):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    sc = b[:, :2].copy().view("<f2").astype(np.float32).reshape(-1, 1)
    q = b[:, 2:].view(np.int8).astype(np.float32)
    return (sc * q).reshape(-1)


def test_plausibility():
    for path, q8path, tag in (
        (B / "Granite-Docling-text-q4_k.gguf", B / "Granite-Docling-text-q8_0.gguf", "granite"),
        (B / "Qwen3.5-0.8B-q4_k_m.gguf", B / "Qwen3.5-0.8B-Q8_0-wts2.gguf", "qwen"),
        (COHERE, B / "CohereTranscribe2-q8_0.gguf", "cohere"),
    ):
        if not path.exists():
            print(f"SKIP {tag} file"); continue
        g, tensors, ds = gguf_tables(path)
        q8m = None
        if q8path.exists():
            g8, t8, ds8 = gguf_tables(q8path)
            q8m = (g8, {n: (dims, tt, off) for n, dims, tt, off in t8}, ds8)
        n = 0
        for name, dims, tt, off in tensors:
            if tt != 12:
                continue
            rows, k = dims[1], dims[0]
            if k % 256:
                continue
            g.seek(ds + off)
            raw = g.read(min((k // 256) * 144 * rows, 144 * 8))
            for sb in range(len(raw) // 144):
                d, dmin, y = dequant_sb(raw[sb * 144:(sb + 1) * 144])
                assert np.isfinite(y).all() and abs(float(np.max(np.abs(y)))) < 1e3, (
                    tag, name, sb, d, dmin)
                n += 1
            if q8m is not None:
                g8, tab8, ds8 = q8m
                if name in tab8:
                    d8, t8_, o8 = tab8[name]
                    if t8_ == 8 and list(d8) == list(dims):
                        g8.seek(ds8 + o8)
                        q8raw = g8.read(8 * 34)
                        ref = q8_dequant_block(q8raw)
                        d, dmin, y0 = dequant_sb(raw[:144])
                        rel = float(np.linalg.norm(y0 - ref) /
                                    max(np.linalg.norm(ref), 1e-12))
                        assert rel < 0.2, (tag, name, "canonical relerr", rel)
        print(f"PASS {tag} plausibility: {n} super-blocks finite, |y| < 1e3; canonical row0 rel vs q8 ok")


def test_small_reconvert():
    if not SRC.exists():
        print("SKIP reconvert"); return
    sf = open(SRC, "rb")
    hlen, = struct.unpack("<Q", sf.read(8))
    header = json.loads(sf.read(hlen))
    mm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
    info = header["encoder.layers.0.feed_forward1.down_proj.weight"]
    s, e = info["data_offsets"]
    src = bf16(mm[8 + hlen + s:8 + hlen + e]).reshape(info["shape"])[:4]
    p = quantize_q4k_rows(np.ascontiguousarray(src))
    dq = dequantize_q4k_rows(p, 4, src.shape[1])
    rel = float(np.linalg.norm(dq - src) / np.linalg.norm(src))
    assert np.isfinite(dq).all() and rel < 0.1, rel
    print(f"PASS small reconvert (4 rows down_proj): relerr={rel:.4f} < 0.1, finite")


if __name__ == "__main__":
    test_roundtrip()
    test_reader_matches_quant_k()
    test_cohere_file_vs_source()
    test_plausibility()
    test_small_reconvert()
    print("ALL OK")