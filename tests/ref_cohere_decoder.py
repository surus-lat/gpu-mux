#!/usr/bin/env python3
"""Cohere Transcribe 2.0 decoder reference (numpy f32) on GGUF Q8 weights.

Execs ref_cohere_encoder.py for the synthetic-signal encoder final output
[13,1280] (golden ENCrow0/F1/FC), bridges 1280->1024, then greedy-decodes
from prompt [13764,7,4,5,221,21] with full-recompute forward:
  emb(token) -> 8x{ self_norm -> causal GQA self-attn (qk-norm128, RoPE
  theta=10000, groups=2) -> cross_norm -> cross-attn (qk-norm128, no RoPE,
  K/V from bridged encoder frames) -> ffn_norm -> SwiGLU silu } ->
  final_norm -> tied-embedding logits.
Math per transformers modeling_cohere_asr_v2.py (CohereAsrV2DecoderLayer):
pre-norm residuals, no biases anywhere in decoder, scale=head_dim^-0.5.
Prints greedy token ids, top1/top2 margins per step, detokenized text.
"""
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ns = {"__file__": str(HERE / "tests/ref_cohere_encoder.py")}
exec(compile((HERE / "tests/ref_cohere_encoder.py").read_text(), "ref_cohere_encoder.py", "exec"), ns)
gf32, gq8 = ns["gf32"], ns["gq8"]
# encoder ref's gq8 comes from hw2 exec (unpadded GGUF in main tree); dec
# matrices in this GGUF are unpadded (K=1024/3072/1280 as stored).

def gq8s(name):
    return gq8(name)

def silu(v):
    return v * (1.0 / (1.0 + np.exp(-v.astype(np.float64)))).astype(np.float32)

def rmsnorm(v, w, eps=2.44140625e-10):
    ms = np.mean(v.astype(np.float64) ** 2, axis=-1, keepdims=True)
    return (v * (1.0 / np.sqrt(ms + eps)).astype(np.float32) * w)

def rope_tables(T, dim=128, theta=10000.0):
    inv = theta ** (-(np.arange(0, dim, 2, dtype=np.float64)) / dim)
    fr = np.outer(np.arange(T), inv)
    emb = np.concatenate([fr, fr], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)

def rotate_half(v):
    a, b = v[..., : v.shape[-1] // 2], v[..., v.shape[-1] // 2 :]
    return np.concatenate([-b, a], axis=-1)

def qknorm(t, w):
    ms = np.mean(t.astype(np.float64) ** 2, axis=-1, keepdims=True)
    return (t * (1.0 / np.sqrt(ms + 2.44140625e-10)).astype(np.float32) * w)

import os as _os
enc_final = np.load(_os.environ["COHERE_ENC_NPY"]) if _os.environ.get("COHERE_ENC_NPY") else ns["final"]
bridge = gq8s("dec.bridge.weight")           # [1024,1280]
enc_proj = enc_final @ bridge.T              # [13,1024]
emb = gq8s("token_embd.weight")              # [16384,1024]
print("enc_proj shape", enc_proj.shape)

H16, KV4, HD = 8, 4, 128
def dec_forward(seq):
    T = len(seq)
    x = emb[np.array(seq)].copy()            # [T,1024]
    cos, sin = rope_tables(T * 2)            # headroom not needed; slice below
    cos, sin = cos[:T], sin[:T]
    for j in range(8):
        g = lambda n: gf32(f"dec.{j}.{n}")
        q8 = lambda n: gq8s(f"dec.{j}.{n}")
        # self-attention (causal, GQA 8/4)
        r = rmsnorm(x, g("self_norm.weight"))
        q = qknorm((r @ q8("self_attn.q.weight").T).reshape(T, H16, HD), g("self_attn.q_norm.weight"))
        k = qknorm((r @ q8("self_attn.k.weight").T).reshape(T, KV4, HD), g("self_attn.k_norm.weight"))
        v = (r @ q8("self_attn.v.weight").T).reshape(T, KV4, HD)
        q = q * cos[:, None, :] + rotate_half(q) * sin[:, None, :]
        k = k * cos[:, None, :] + rotate_half(k) * sin[:, None, :]
        att = np.empty((T, H16, HD), dtype=np.float32)
        for h in range(H16):
            kh = k[:, h // 2]
            s = (q[:, h] @ kh.T) * (HD ** -0.5)
            s = np.where(np.triu(np.ones((T, T), dtype=bool), 1), -np.inf, s)
            s = s - s.max(axis=-1, keepdims=True)
            e = np.exp(s); e /= e.sum(axis=-1, keepdims=True)
            att[:, h] = e @ v[:, h // 2]
        x = x + att.reshape(T, 1024) @ q8("self_attn.o.weight").T
        # cross-attention (bidirectional over encoder frames, 8 kv heads)
        r = rmsnorm(x, g("cross_norm.weight"))
        S = enc_proj.shape[0]
        q = qknorm((r @ q8("cross_attn.q.weight").T).reshape(T, 8, HD), g("cross_attn.q_norm.weight"))
        k = qknorm((enc_proj @ q8("cross_attn.k.weight").T).reshape(S, 8, HD), g("cross_attn.k_norm.weight"))
        v = (enc_proj @ q8("cross_attn.v.weight").T).reshape(S, 8, HD)
        att = np.empty((T, 8, HD), dtype=np.float32)
        for h in range(8):
            s = (q[:, h] @ k[:, h].T) * (HD ** -0.5)
            s = s - s.max(axis=-1, keepdims=True)
            e = np.exp(s); e /= e.sum(axis=-1, keepdims=True)
            att[:, h] = e @ v[:, h]
        x = x + att.reshape(T, 1024) @ q8("cross_attn.o.weight").T
        # FFN SwiGLU silu, no biases
        r = rmsnorm(x, g("ffn_norm.weight"))
        ff = (silu(r @ q8("ffn.gate.weight").T) * (r @ q8("ffn.up.weight").T)) @ q8("ffn.down.weight").T
        x = x + ff
    h = rmsnorm(x, gf32("dec.final_norm.weight"))
    logits = h @ emb.T
    return logits[-1]

# tokenizer tokens for detok (from hw2 ns? parse GGUF kv directly)
import struct
gg = open(__import__("os").environ.get(
    "COHERE_GGUF",
    str(Path.home() / "gpu-mux/00-engine/baremetal/build/CohereTranscribe2-q8_0.gguf")), "rb")
magic, ver, nt, nkv = struct.unpack("<IIQQ", gg.read(24))
def rd_str(f):
    n, = struct.unpack("<Q", f.read(8)); return f.read(n).decode()
def rd_val(f, t):
    if t == 4: return struct.unpack("<I", f.read(4))[0]
    if t == 6: return struct.unpack("<f", f.read(4))[0]
    if t == 8: return rd_str(f)
    if t == 9:
        et, = struct.unpack("<I", f.read(4)); n, = struct.unpack("<Q", f.read(8)); return [rd_val(f, et) for _ in range(n)]
    sz = {0:1,1:1,2:2,3:2,5:4,7:1,10:8,11:8,12:8}[t]
    return struct.unpack("<Q", f.read(sz) + b"\x00" * (8 - sz))[0] if sz < 8 else struct.unpack("<Q", f.read(8))[0]
TOKS = None; TYPES = None
for _ in range(nkv):
    kk = rd_str(gg); t, = struct.unpack("<I", gg.read(4)); vv = rd_val(gg, t)
    if kk == "tokenizer.ggml.tokens": TOKS = vv
    if kk == "tokenizer.ggml.token_types": TYPES = vv

def detok(ids):
    out = bytearray()
    for i in ids:
        tok = TOKS[i]
        if tok.startswith("<0x") and tok.endswith(">"):
            out.append(int(tok[3:-1], 16))
        else:
            out += tok.replace("▁", " ").encode("utf-8", "ignore")
    return out.decode("utf-8", "ignore")

prompt = [13764, 7, 4, 5, 221, 21]
seq = list(prompt)
gen = []
for step in range(60):
    lg = dec_forward(seq)
    top2 = np.argpartition(lg, -2)[-2:]
    t1 = int(np.argmax(lg)); t2 = int(top2[0] if top2[1] == t1 else top2[1])
    margin = float(lg[t1] - lg[t2])
    print(f"step {step}: next={t1} ({TOKS[t1]!r}) margin={margin:.4f} logit={float(lg[t1]):.4f}")
    gen.append(t1); seq.append(t1)
    if t1 == 3:
        break
print("GENIDS", gen)
print("TEXT", repr(detok(gen)))
