#!/usr/bin/env python3
"""Chunked-window long-audio reference vs full-utterance reference (numpy f32).

Mirrors the Ring-0 engine windowing planned for D7 long audio:
  W = 40000 samples (2.5 s @16 kHz), overlap 6400 (0.4 s), stride 33600,
  last window snapped to end at ntotal. Per window: log-mel + per-window
  CMVN -> subsampler -> 48-layer conformer encoder -> bridge -> greedy
  decoder (prompt [13764,7,4,5,221,21], stop at token 3, cap 244) -> detok.
  Seam rule: for each window >=2, drop the longest prefix (<=8 words) of its
  transcript equal to the last j words of the accumulated transcript; if no
  match, keep all words. Join with single spaces.

Test utterance: google/mseb_raddict idx 773 FULL (16.5 s, 264000 samples),
or /tmp/opencode/mseb773.wav if present. Reference side: ONE pass over the
full utterance (same pipeline, Tv ~207) - the quality target the chunked
path must approximate. Prints both texts + word-level agreement.

Weights: GGUF Q8_0 (mmap). Encoder block code exec-imported from
tests/ref_cohere_encoder.py (which exec-imports ref_cohere_hw2.py for
gf32/gq8); frontend/subsample formulas copied verbatim from
ref_cohere_hw2.py, parameterized by waveform. Decoder primitives copied
verbatim from tests/ref_cohere_decoder.py.
"""
import struct, time, wave
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
GGUF = Path.home() / "gpu-mux/00-engine/baremetal/build/CohereTranscribe2-q8_0.gguf"
WAV = Path("/tmp/opencode/mseb773.wav")
W, S = 40000, 33600                     # window 2.5 s / stride 2.1 s (0.4 s overlap)
PROMPT = [13764, 7, 4, 5, 221, 21]
CAP_GEN = 244                           # engine: 250 positions - 6 prompt
SEAM_MAX = 8                            # max duplicated words trimmed

# ---- GGUF reader (mmap, same as ref_cohere_hw2.py) ----
g = open(GGUF, "rb")
magic, ver, nt, nkv = struct.unpack("<IIQQ", g.read(24))
def rd_str(f):
    n, = struct.unpack("<Q", f.read(8)); return f.read(n).decode()
def rd_val(f, t):
    if t == 4: return struct.unpack("<I", f.read(4))[0]
    if t == 6: return struct.unpack("<f", f.read(4))[0]
    if t == 8: return rd_str(f)
    if t == 9:
        et, = struct.unpack("<I", f.read(4)); n, = struct.unpack("<Q", f.read(8))
        return [rd_val(f, et) for _ in range(n)]
    sz = {0:1,1:1,2:2,3:2,5:4,7:1,10:8,11:8,12:8}[t]
    return struct.unpack("<Q", f.read(sz) + b"\x00"*(8-sz))[0] if sz < 8 else struct.unpack("<Q", f.read(8))[0]
# ---- tokenizer kv (GGUF order: kv entries precede tensor entries) ----
TOKS = None
for _ in range(nkv):
    kk = rd_str(g); t, = struct.unpack("<I", g.read(4))
    if kk == "tokenizer.ggml.tokens": TOKS = rd_val(g, t)
    else: rd_val(g, t)

gt = {}
for _ in range(nt):
    name = rd_str(g); nd, = struct.unpack("<I", g.read(4))
    dims = struct.unpack("<%dQ" % nd, g.read(8*nd))
    tt, off = struct.unpack("<IQ", g.read(12))
    gt[name] = (dims, tt, off)
data_start = (g.tell() + 31) & ~31
gm = mmap_g = None
import mmap
gm = mmap.mmap(g.fileno(), 0, access=mmap.ACCESS_READ)
def gf32(name):
    dims, tt, off = gt[name]
    n = int(np.prod(dims))
    return np.frombuffer(gm[data_start+off:data_start+off+n*4], dtype="<f4").copy()
def gq8(name):
    dims, tt, off = gt[name]
    raw = np.frombuffer(gm[data_start+off:data_start+off+(int(np.prod(dims))//32)*34], dtype=np.uint8).reshape(-1, 34)
    scales = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(dims[1], dims[0]//32)
    q = raw[:, 2:].view(np.int8).astype(np.float32).reshape(dims[1], dims[0]//32, 32)
    return (q * scales[:, :, None]).reshape(dims[1], dims[0])

def detok(ids):
    out = bytearray()
    for i in ids:
        if i == 3: continue                       # engine: skip EOS token
        tok = TOKS[i]
        if tok.startswith("<0x") and tok.endswith(">"):
            out.append(int(tok[3:-1], 16))
        elif tok.startswith("<|") and tok.endswith("|>"):
            continue                              # engine: skip <|...|> specials
        else:
            out += tok.replace("\u2581", " ").encode("utf-8", "ignore")
    return out.decode("utf-8", "ignore")

# ---- frontend (verbatim ref_cohere_hw2.py formulas, parameterized) ----
fb = gf32("mel_fb").reshape(128, 257)
win400 = gf32("mel_window")
def frontend(x):
    N = len(x)
    y = np.empty_like(x); y[0] = x[0]; y[1:] = x[1:] - np.float32(0.97) * x[:-1]
    valid = N // 160
    total = valid + 1
    padded = np.zeros(N + 512, dtype=np.float32); padded[256:256+N] = y
    frames = np.empty((total, 512), dtype=np.float32)
    for i in range(total): frames[i] = padded[i*160: i*160+512]
    frames[:, 56:456] *= win400[None, :]
    spec = np.fft.rfft(frames, n=512, axis=1)
    power = (spec.real**2 + spec.imag**2).astype(np.float32)
    mel = np.log(power @ fb.T + np.float32(2.0**-24))
    v = mel[:valid]
    mean = v.mean(axis=0, keepdims=True)
    var = ((v - mean)**2).sum(axis=0, keepdims=True) / (valid - 1)
    mel = (mel - mean) / (np.sqrt(var) + np.float32(1e-5))
    mel[valid:] = 0.0
    return mel.astype(np.float32), valid

def silu(v): return v * (0.5 * (1.0 + np.tanh(0.5 * v)))
def conv2d_s2(x, Wt, b, groups=1):
    Cin, H, Wd = x.shape
    xp = np.pad(x, ((0,0),(1,1),(1,1)))
    Ho = (H + 2 - 3)//2 + 1; Wo = (Wd + 2 - 3)//2 + 1
    out = np.zeros((Wt.shape[0], Ho, Wo), dtype=np.float32)
    if groups == 1:
        for kh in range(3):
            for kw in range(3):
                out += np.einsum('oc,chw->ohw', Wt[:, :, kh, kw], xp[:, kh:kh+2*Ho:2, kw:kw+2*Wo:2])
    else:
        for kh in range(3):
            for kw in range(3):
                out += Wt[:, 0, kh, kw][:, None, None] * xp[:, kh:kh+2*Ho:2, kw:kw+2*Wo:2]
    return out + b[:, None, None]
def stage_valid(L): return (L - 1)//2 + 1

def subsample(mel, valid):
    x = mel[None, :, :]
    vlen = valid
    x = conv2d_s2(x, gf32("subsample.conv0.weight").reshape(256,1,3,3), gf32("subsample.conv0.bias"))
    vlen = stage_valid(vlen); x[:, vlen:, :] = 0.0
    x = silu(x)
    for dw_n, pw_n in (("subsample.dw1", "subsample.pw1"), ("subsample.dw2", "subsample.pw2")):
        x = conv2d_s2(x, gf32(dw_n + ".weight").reshape(256,1,3,3), gf32(dw_n + ".bias"), groups=256)
        vlen = stage_valid(vlen); x[:, vlen:, :] = 0.0
        pw = gq8(pw_n + ".weight")[:, :256]
        C, T, F = x.shape
        xx = x.transpose(1,2,0).reshape(T*F, C)
        xx = xx @ pw.T + gf32(pw_n + ".bias")
        xx[vlen*F:, :] = 0.0
        xx = silu(xx)
        x = xx.reshape(T, F, C).transpose(2,0,1)
    x = x.transpose(1,0,2).reshape(x.shape[1], -1)
    return x @ gq8("subsample.out.weight").T + gf32("subsample.out.bias")

# ---- encoder blocks (exec-import ref_cohere_encoder.py; also runs its
#      synthetic-signal forward once - few seconds, validates primitives) ----
ns = {"__file__": str(HERE / "tests/ref_cohere_encoder.py")}
exec(compile((HERE / "tests/ref_cohere_encoder.py").read_text(), "ref_cohere_encoder.py", "exec"), ns)
enc_block = ns["enc_block"]
rmsnorm_e = ns["rmsnorm"]

# ---- decoder primitives (verbatim ref_cohere_decoder.py, enc_proj arg) ----
H16, KV4, HD = 8, 4, 128
def silu_d(v): return v * (1.0 / (1.0 + np.exp(-v.astype(np.float64)))).astype(np.float32)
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

def dec_forward(seq, enc_proj):
    T = len(seq)
    x = gq8("token_embd.weight")[np.array(seq)].copy()
    cos, sin = rope_tables(T)
    for j in range(8):
        r = rmsnorm(x, gf32(f"dec.{j}.self_norm.weight"))
        q = qknorm((r @ gq8(f"dec.{j}.self_attn.q.weight").T).reshape(T, H16, HD), gf32(f"dec.{j}.self_attn.q_norm.weight"))
        k = qknorm((r @ gq8(f"dec.{j}.self_attn.k.weight").T).reshape(T, KV4, HD), gf32(f"dec.{j}.self_attn.k_norm.weight"))
        v = (r @ gq8(f"dec.{j}.self_attn.v.weight").T).reshape(T, KV4, HD)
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
        x = x + att.reshape(T, 1024) @ gq8(f"dec.{j}.self_attn.o.weight").T
        r = rmsnorm(x, gf32(f"dec.{j}.cross_norm.weight"))
        S = enc_proj.shape[0]
        q = qknorm((r @ gq8(f"dec.{j}.cross_attn.q.weight").T).reshape(T, 8, HD), gf32(f"dec.{j}.cross_attn.q_norm.weight"))
        k = qknorm((enc_proj @ gq8(f"dec.{j}.cross_attn.k.weight").T).reshape(S, 8, HD), gf32(f"dec.{j}.cross_attn.k_norm.weight"))
        v = (enc_proj @ gq8(f"dec.{j}.cross_attn.v.weight").T).reshape(S, 8, HD)
        att = np.empty((T, 8, HD), dtype=np.float32)
        for h in range(8):
            s = (q[:, h] @ k[:, h].T) * (HD ** -0.5)
            s = s - s.max(axis=-1, keepdims=True)
            e = np.exp(s); e /= e.sum(axis=-1, keepdims=True)
            att[:, h] = e @ v[:, h]
        x = x + att.reshape(T, 1024) @ gq8(f"dec.{j}.cross_attn.o.weight").T
        r = rmsnorm(x, gf32(f"dec.{j}.ffn_norm.weight"))
        ff = (silu_d(r @ gq8(f"dec.{j}.ffn.gate.weight").T) * (r @ gq8(f"dec.{j}.ffn.up.weight").T)) @ gq8(f"dec.{j}.ffn.down.weight").T
        x = x + ff
    h = rmsnorm(x, gf32("dec.final_norm.weight"))
    return (h @ gq8("token_embd.weight").T)[-1]

# ---- memoize decoder/embedding dequant (bounded: dec.* + tied emb + bridge) ----
_gq8_base = gq8
def gq8(name):
    if name.startswith("dec.") or name in ("token_embd.weight",):
        m = _q8c.get(name)
        if m is None:
            m = _gq8_base(name); _q8c[name] = m
        return m
    return _gq8_base(name)
_q8c = {}

def greedy(enc_proj):
    seq = list(PROMPT)
    gen = []
    for step in range(CAP_GEN):
        lg = dec_forward(seq, enc_proj)
        t = int(np.argmax(lg))
        gen.append(t); seq.append(t)
        if t == 3: break
    return gen

def transcribe(x):
    mel, valid = frontend(x)
    enc_in = subsample(mel, valid)
    Tv = enc_in.shape[0]
    h = enc_in.copy()
    for i in range(48):
        h = enc_block(h, i, Tv)
    final = rmsnorm_e(h, gf32("enc.final_norm.weight"))
    enc_proj = final @ gq8("dec.bridge.weight").T
    return detok(greedy(enc_proj)), Tv

def window_starts(n):
    if n <= W: return [(0, n)]
    starts = list(range(0, n - W + 1, S))
    last = n - W
    if starts[-1] < last: starts.append(last)
    return [(s, min(s + W, n)) for s in starts]

def seam_merge(acc_words, cur_words):
    for j in range(min(SEAM_MAX, len(cur_words)), 0, -1):
        if cur_words[:j] == acc_words[-j:]:
            return acc_words + cur_words[j:]
    return acc_words + cur_words

def main():
    import difflib
    w = wave.open(str(WAV))
    raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    n = len(x)
    print(f"utterance: {n} samples = {n/16000:.2f}s; windows={window_starts(n)}", flush=True)
    t0 = time.time()
    words = []
    for (a, b) in window_starts(n):
        txt, Tv = transcribe(x[a:b])
        cw = txt.split()
        kept = len(seam_merge(words, cw)) - len(words)
        words = seam_merge(words, cw)
        print(f"WIN {a}-{b} ({(b-a)/16000:.2f}s) Tv={Tv} words={len(cw)} kept={kept} text={txt!r}", flush=True)
    chunked = " ".join(words)
    t1 = time.time()
    full, TvF = transcribe(x)
    t2 = time.time()
    fw = full.split()
    ratio = difflib.SequenceMatcher(None, words, fw).ratio()
    import re
    norm = lambda s: [w for w in re.findall(r"[a-z]+", s.lower())]
    ratio_n = difflib.SequenceMatcher(None, norm(" ".join(words)), norm(full)).ratio()
    print("CHUNKED", repr(chunked))
    print("FULL   ", repr(full))
    print(f"AGREEMENT ratio={ratio:.4f} normalized={ratio_n:.4f} chunked_words={len(words)} full_words={len(fw)} full_Tv={TvF}")
    print(f"TIMES chunked={t1-t0:.1f}s full={t2-t1:.1f}s")
    assert ratio_n >= 0.85, f"normalized agreement {ratio_n:.4f} < 0.85"
    print("TARGET_OK normalized >= 0.85")

main()
