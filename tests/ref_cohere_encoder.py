#!/usr/bin/env python3
"""Full 48-layer Cohere encoder forward in numpy (float32), hw synthetic 1s signal.

Reuses ref_cohere_hw2.py via exec-import (signal + log-mel + subsampler: the
module-level `out` is the [T=13, 1280] encoder input). Runs all 48 conformer
blocks (macaron FF / qk-norm+RoPE attn / conv module / FF2, 0.5 residual on
both FFs) on GGUF-dequantized weights. The converter folds BN into the
depthwise conv, so this reference applies NO BN (validates the fold at scale).
Final RMSNorm (enc.final_norm.weight, eps 2.44e-10). Golden dumps for the
engine encoder: row0/row12 first-8 hex + XOR checksum of all f32 bits.
Internal cross-check: layer0 output vs a direct single-block computation using
the frontend script's formulas copied verbatim.
"""
import json, mmap, struct
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
GGUF = HERE / "00-engine/baremetal/build/CohereTranscribe2-q8_0.gguf"
SRC = Path.home() / "models/cohere-transcribe-2.0/model.safetensors"

# ---- source header (for unpadded-K slicing of padded Q8 tensors) ----
sf = open(SRC, "rb")
hlen, = struct.unpack("<Q", sf.read(8))
header = json.loads(sf.read(hlen))

# ---- exec-import hw2: signal, mel, valid, gf32/gq8/gq8k, subsample `out` ----
ns = {"__name__": "ref_cohere_hw2", "__file__": str(HERE / "tests/ref_cohere_hw2.py")}
exec(compile((HERE / "tests/ref_cohere_hw2.py").read_text(), "ref_cohere_hw2.py", "exec"), ns)
gf32, gq8 = ns["gf32"], ns["gq8"]
mel, valid = ns["mel"], ns["valid"]
enc_in = ns["out"]          # [T8=13, 1280] subsampler output
Tv = enc_in.shape[0]        # all rows valid (100 -> 50 -> 25 -> 13 chain)
print(f"enc_in shape={enc_in.shape} valid={valid} Tv={Tv}")

# ---- Q8 dequant sliced to checkpoint K (same helper as ref_cohere_frontend) ----
_ENC_Q8_RENAME = {
    "ff1.gate.weight": "feed_forward1.gate_proj.weight",
    "ff1.up.weight": "feed_forward1.up_proj.weight",
    "ff1.down.weight": "feed_forward1.down_proj.weight",
    "ff2.gate.weight": "feed_forward2.gate_proj.weight",
    "ff2.up.weight": "feed_forward2.up_proj.weight",
    "ff2.down.weight": "feed_forward2.down_proj.weight",
    "attn.q.weight": "self_attn.linear_q.weight",
    "attn.k.weight": "self_attn.linear_k.weight",
    "attn.v.weight": "self_attn.linear_v.weight",
    "attn.o.weight": "self_attn.linear_out.weight",
    "conv.pw1.weight": "conv.pointwise_conv1.weight",
    "conv.pw2.weight": "conv.pointwise_conv2.weight",
}
def gq8k_enc(name):
    m = gq8(name)
    i, rest = name.split(".", 2)[1], name.split(".", 2)[2]
    sname = f"encoder.layers.{i}." + _ENC_Q8_RENAME[rest]
    k = header[sname]["shape"][1]
    assert m.shape[1] >= k, (name, m.shape, k)
    return m[:, :k]

# ---- primitives (verbatim from ref_cohere_frontend.py) ----
def silu(v): return v * (0.5 * (1.0 + np.tanh(0.5 * v)))
def rmsnorm(v, w, eps=2.44140625e-10):
    return (v * (1.0 / np.sqrt(np.mean(v.astype(np.float64)**2, axis=-1, keepdims=True) + eps)).astype(np.float32) * w)
def rope_cos_sin(T, dim=160, theta=10000.0):
    inv = 1.0 / theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim)  # [80]
    pos = np.arange(T, dtype=np.float64)
    fr = np.outer(pos, inv)  # [T,80]
    emb = np.concatenate([fr, fr], axis=-1)  # [T,160]
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)
def rotate_half(v):
    a, b = v[..., :v.shape[-1]//2], v[..., v.shape[-1]//2:]
    return np.concatenate([-b, a], axis=-1)

# ---- conformer block (formulas verbatim from _enc_block0_impl, parameterized) ----
def enc_block(x, i, Tv):
    T, D = x.shape
    H, HD = 8, 160
    g = lambda n: gf32(f"enc.{i}.{n}")
    q8 = lambda n: gq8k_enc(f"enc.{i}.{n}")
    # FF1 macaron
    r = rmsnorm(x, g("norm_ff1.weight"))
    ff = (silu(r @ q8("ff1.gate.weight").T + g("ff1.gate.bias")) * (r @ q8("ff1.up.weight").T + g("ff1.up.bias"))) @ q8("ff1.down.weight").T + g("ff1.down.bias")
    x = x + 0.5 * ff
    # attn (qk-norm + RoPE, valid frames only)
    r = rmsnorm(x, g("norm_attn.weight"))
    q = (r @ q8("attn.q.weight").T).reshape(T, H, HD)
    k = (r @ q8("attn.k.weight").T).reshape(T, H, HD)
    v = (r @ q8("attn.v.weight").T).reshape(T, H, HD)
    def qknorm(t, w):
        ms = np.mean(t.astype(np.float64)**2, axis=-1, keepdims=True)
        return (t * (1.0/np.sqrt(ms + 2.44140625e-10)).astype(np.float32) * w)
    q, k = qknorm(q, g("attn.q_norm.weight")), qknorm(k, g("attn.k_norm.weight"))
    cos, sin = rope_cos_sin(T)
    q = q * cos[:, None, :] + rotate_half(q) * sin[:, None, :]
    k = k * cos[:, None, :] + rotate_half(k) * sin[:, None, :]
    qc, kc, vc = q[:Tv], k[:Tv], v[:Tv]
    att = np.empty((Tv, H, HD), dtype=np.float32)
    for hh in range(H):
        s = (qc[:, hh] @ kc[:, hh].T) * (HD ** -0.5)
        s = s - s.max(axis=-1, keepdims=True)
        e = np.exp(s); e /= e.sum(axis=-1, keepdims=True)
        att[:, hh] = e @ vc[:, hh]
    x = x.copy(); x[:Tv] += att.reshape(Tv, D) @ q8("attn.o.weight").T + g("attn.o.bias")
    # conv module (dw BN folded by converter -> no BN here)
    r = rmsnorm(x, g("norm_conv.weight"))
    pw1 = q8("conv.pw1.weight") @ r.T + g("conv.pw1.bias")[:, None]  # [2560,T]
    glu = pw1[:D] * (1.0/(1.0+np.exp(-pw1[D:])))
    glu[:, Tv:] = 0.0
    dw = gf32(f"enc.{i}.conv.dw.weight").reshape(1280, 9)
    dwb = gf32(f"enc.{i}.conv.dw.bias")
    gp = np.pad(glu, ((0,0),(4,4)))
    conv = np.zeros_like(glu)
    for tap in range(9):
        conv += dw[:, tap][:, None] * gp[:, tap:tap+T]
    conv += dwb[:, None]
    conv = silu(conv)
    x = x + (conv.T @ q8("conv.pw2.weight").T + g("conv.pw2.bias"))
    # FF2 macaron
    r = rmsnorm(x, g("norm_ff2.weight"))
    ff = (silu(r @ q8("ff2.gate.weight").T + g("ff2.gate.bias")) * (r @ q8("ff2.up.weight").T + g("ff2.up.bias"))) @ q8("ff2.down.weight").T + g("ff2.down.bias")
    x = x + 0.5 * ff
    return x

# ---- internal cross-check: verbatim frontend block0 copy (hardcoded layer 0) ----
def enc_block0_copy(h):
    # _enc_block0_impl (ref_cohere_frontend.py) copied verbatim: layer 0, GGUF
    # weights (BN folded -> use_bn=False path), same primitives.
    T, D = h.shape
    H, HD = 8, 160
    g = lambda n: gf32(f"enc.0.{n}")
    q8 = lambda n: gq8k_enc(f"enc.0.{n}")
    x = h
    r = rmsnorm(x, g("norm_ff1.weight"))
    ff = (silu(r @ q8("ff1.gate.weight").T + g("ff1.gate.bias")) * (r @ q8("ff1.up.weight").T + g("ff1.up.bias"))) @ q8("ff1.down.weight").T + g("ff1.down.bias")
    x = x + 0.5 * ff
    r = rmsnorm(x, g("norm_attn.weight"))
    q = (r @ q8("attn.q.weight").T).reshape(T, H, HD)
    k = (r @ q8("attn.k.weight").T).reshape(T, H, HD)
    v = (r @ q8("attn.v.weight").T).reshape(T, H, HD)
    def qknorm(t, w):
        ms = np.mean(t.astype(np.float64)**2, axis=-1, keepdims=True)
        return (t * (1.0/np.sqrt(ms + 2.44140625e-10)).astype(np.float32) * w)
    q, k = qknorm(q, g("attn.q_norm.weight")), qknorm(k, g("attn.k_norm.weight"))
    cos, sin = rope_cos_sin(T)
    q = q * cos[:, None, :] + rotate_half(q) * sin[:, None, :]
    k = k * cos[:, None, :] + rotate_half(k) * sin[:, None, :]
    qc, kc, vc = q[:Tv], k[:Tv], v[:Tv]
    att = np.empty((Tv, H, HD), dtype=np.float32)
    for hh in range(H):
        s = (qc[:, hh] @ kc[:, hh].T) * (HD ** -0.5)
        s = s - s.max(axis=-1, keepdims=True)
        e = np.exp(s); e /= e.sum(axis=-1, keepdims=True)
        att[:, hh] = e @ vc[:, hh]
    x = x.copy(); x[:Tv] += att.reshape(Tv, D) @ q8("attn.o.weight").T + g("attn.o.bias")
    r = rmsnorm(x, g("norm_conv.weight"))
    pw1 = q8("conv.pw1.weight") @ r.T + g("conv.pw1.bias")[:, None]
    glu = pw1[:D] * (1.0/(1.0+np.exp(-pw1[D:])))
    glu[:, Tv:] = 0.0
    dw = gf32("enc.0.conv.dw.weight").reshape(1280, 9)
    dwb = gf32("enc.0.conv.dw.bias")
    gp = np.pad(glu, ((0,0),(4,4)))
    conv = np.zeros_like(glu)
    for tap in range(9):
        conv += dw[:, tap][:, None] * gp[:, tap:tap+T]
    conv += dwb[:, None]
    conv = silu(conv)
    x = x + (conv.T @ q8("conv.pw2.weight").T + g("conv.pw2.bias"))
    r = rmsnorm(x, g("norm_ff2.weight"))
    ff = (silu(r @ q8("ff2.gate.weight").T + g("ff2.gate.bias")) * (r @ q8("ff2.up.weight").T + g("ff2.up.bias"))) @ q8("ff2.down.weight").T + g("ff2.down.bias")
    x = x + 0.5 * ff
    return x

# ---- full 48-layer forward ----
x = enc_in.copy()
l0_loop = None
for i in range(48):
    x = enc_block(x, i, Tv)
    if i == 0:
        l0_loop = x.copy()
final = rmsnorm(x, gf32("enc.final_norm.weight"))

def hx(vals): return "".join("%08x" % (int(np.float32(v).view(np.int32)) & 0xffffffff) for v in vals[:8])
l0_copy = enc_block0_copy(enc_in.copy())
print("XCHECK row0[:4] frontend-copy", [float(v) for v in l0_copy[0, :4]])
print("XCHECK row0[:4] loop-layer0  ", [float(v) for v in l0_loop[0, :4]])
assert np.array_equal(l0_copy, l0_loop), "layer0 cross-check mismatch"
print("XCHECK exact:", np.array_equal(l0_copy, l0_loop))
print("ENCrow0 ", hx(final[0]))
print("ENCrow12", hx(final[12]))
bits = final.view(np.uint32).ravel()
acc = np.uint32(0)
for b in bits:
    acc ^= b
print("ENCchecksum", "%08x" % int(acc))
print("ENCfinal shape", final.shape)
print("DONE")