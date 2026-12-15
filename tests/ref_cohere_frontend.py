#!/usr/bin/env python3
"""Numpy reference: Cohere frontend (log-mel) + subsampler + encoder layer0.

Runs the same math twice: (A) BF16 checkpoint weights (BN applied explicitly),
(B) converted GGUF weights (Q8_0 dequantized, BN folded by converter).
Compares dumps; agreement within Q8 noise validates converter semantics
(folds/layouts) before any SASS implementation exists.
Frontend mirrors CohereAsrFeatureExtractor._torch_extract_fbank_features
(torch.stft center-pad constant, hann400 periodic=False, slaney mel fb from
checkpoint preprocessor.featurizer.fb, log(x+2^-24), per-utterance norm),
without dither (1e-5 noise, deterministic seed in HF; excluded here).
"""
import json, mmap, struct, wave
from pathlib import Path
import numpy as np

SRC = Path.home() / "models/cohere-transcribe-2.0/model.safetensors"
WAV = Path.home() / "models/cohere-transcribe-2.0/en_test.wav"
GGUF = Path(__file__).resolve().parents[1] / "00-engine/baremetal/build/CohereTranscribe2-q8_0.gguf"

def bf16(raw):
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).copy()

sf = open(SRC, "rb")
hlen, = struct.unpack("<Q", sf.read(8))
header = json.loads(sf.read(hlen))
mm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
base = 8 + hlen
def src(name):
    info = header[name]
    s, e = info["data_offsets"]
    return bf16(mm[base+s:base+e]).reshape(info["shape"]).copy()

# ---- GGUF reader (subset) ----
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
    # skip widths for types we do not read
    sz = {0:1,1:1,2:2,3:2,5:4,7:1,10:8,11:8,12:8}[t]
    return struct.unpack("<Q", f.read(sz) + b"\x00"*(8-sz))[0] if sz < 8 else struct.unpack("<Q", f.read(8))[0]
for _ in range(nkv):
    k = rd_str(g); t, = struct.unpack("<I", g.read(4)); rd_val(g, t)
gt = {}
for _ in range(nt):
    name = rd_str(g); nd, = struct.unpack("<I", g.read(4))
    dims = struct.unpack("<%dQ" % nd, g.read(8*nd))
    tt, off = struct.unpack("<IQ", g.read(12))
    gt[name] = (dims, tt, off)
data_start = (g.tell() + 31) & ~31
gm = mmap.mmap(g.fileno(), 0, access=mmap.ACCESS_READ)
def gbytes(name):
    dims, tt, off = gt[name]
    n = int(np.prod(dims))
    nbytes = n*4 if tt == 0 else (n//32)*34
    return gm[data_start+off: data_start+off+nbytes]
def gf32(name):
    dims, tt, off = gt[name]
    assert tt == 0, name
    return np.frombuffer(gbytes(name), dtype="<f4").copy()
def gq8(name):
    dims, tt, off = gt[name]
    assert tt == 8, name
    raw = np.frombuffer(gbytes(name), dtype=np.uint8).reshape(-1, 34)
    scales = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(dims[1], dims[0]//32)
    q = raw[:, 2:].view(np.int8).astype(np.float32).reshape(dims[1], dims[0]//32, 32)
    return (q * scales[:, :, None]).reshape(dims[1], dims[0])

# ---- audio ----
w = wave.open(str(WAV))
raw = w.readframes(w.getnframes())
x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
N = len(x)
print(f"audio N={N} ({N/16000:.2f}s)")

# ---- frontend ----
fb = gf32("mel_fb").reshape(128, 257)
win400 = gf32("mel_window")
def logmel(x):
    y = np.empty_like(x)
    y[0] = x[0]
    y[1:] = x[1:] - 0.97 * x[:-1]
    valid = N // 160
    total = valid + 1  # torch.stft center frames
    padded = np.zeros(N + 512, dtype=np.float32)
    padded[256:256+N] = y
    frames = np.empty((total, 512), dtype=np.float32)
    for i in range(total):
        frames[i] = padded[i*160: i*160+512]
    frames[:, 56:456] *= win400[None, :]
    spec = np.fft.rfft(frames, n=512, axis=1)
    power = (spec.real**2 + spec.imag**2).astype(np.float32)  # [T,257]
    mel = np.log(power @ fb.T + 2.0**-24)  # [T,128]
    v = mel[:valid]
    mean = v.mean(axis=0, keepdims=True)
    var = ((v - mean)**2).sum(axis=0, keepdims=True) / (valid - 1)
    out = (mel - mean) / (np.sqrt(var) + 1e-5)
    out[valid:] = 0.0
    return out.astype(np.float32), valid

mel, valid_frames = logmel(x)
print(f"mel frames total={mel.shape[0]} valid={valid_frames}")

def silu(v):
    return v * (0.5 * (1.0 + np.tanh(0.5 * v)))
def rmsnorm(v, w, eps=2.44140625e-10):
    return (v * (1.0 / np.sqrt(np.mean(v.astype(np.float64)**2, axis=-1, keepdims=True) + eps)).astype(np.float32) * w)

def conv2d_s2(x, W, b, groups=1):
    # x [Cin,H,W], W [Cout,Cin/groups,3,3], stride2 pad1 -> [Cout, ceil(H/2), ceil(W/2)]
    Cin, H, Wd = x.shape
    Cout = W.shape[0]
    xp = np.pad(x, ((0,0),(1,1),(1,1)))
    Ho = (H + 2 - 3)//2 + 1
    Wo = (Wd + 2 - 3)//2 + 1
    out = np.zeros((Cout, Ho, Wo), dtype=np.float32)
    if groups == 1:
        for kh in range(3):
            for kw in range(3):
                sl = xp[:, kh:kh+2*Ho:2, kw:kw+2*Wo:2]
                out += np.einsum('oc,chw->ohw', W[:, :, kh, kw], sl)
    else:
        for kh in range(3):
            for kw in range(3):
                sl = xp[:, kh:kh+2*Ho:2, kw:kw+2*Wo:2]
                out += W[:, 0, kh, kw][:, None, None] * sl
    out += b[:, None, None]
    return out

def subsample(mel_in, get):
    # mel_in [T,128] (frames x freq) -> hidden [T/8, 1280]
    x = mel_in[None, :, :].copy()  # [1, T, F]: C=1, H=time, W=freq
    vlen = valid_frames
    def stage_valid(L): return (L - 1)//2 + 1
    # conv0: 1->256
    x = conv2d_s2(x, get("subsample.conv0.weight"), get("subsample.conv0.bias"))
    vlen = stage_valid(vlen)
    x[:, vlen:, :] = 0.0  # mask time beyond valid (H dim)
    x = silu(x)
    for dw_n, pw_n in (("subsample.dw1", "subsample.pw1"), ("subsample.dw2", "subsample.pw2")):
        x = conv2d_s2(x, get(f"{dw_n}.weight"), get(f"{dw_n}.bias"), groups=x.shape[0])
        vlen = stage_valid(vlen)
        x[:, vlen:, :] = 0.0
        pw = get(f"{pw_n}.weight")  # [256,256]
        x = np.einsum('oc,chw->ohw', pw, x) + get(f"{pw_n}.bias")[:, None, None]
        x = silu(x)
    # x [256, T8, 16] -> transpose to [T8, 256*16] channel-major
    x = x.transpose(1, 0, 2).reshape(x.shape[1], -1)  # [C,T8,F] -> [T8, C*F]
    out = x @ get("subsample.out.weight").T + get("subsample.out.bias")
    return out, vlen

def get_src(name):
    m = {
        "subsample.conv0.weight": "encoder.pre_encode.conv.0.weight",
        "subsample.conv0.bias": "encoder.pre_encode.conv.0.bias",
        "subsample.dw1.weight": "encoder.pre_encode.conv.2.weight",
        "subsample.dw1.bias": "encoder.pre_encode.conv.2.bias",
        "subsample.pw1.weight": "encoder.pre_encode.conv.3.weight",
        "subsample.pw1.bias": "encoder.pre_encode.conv.3.bias",
        "subsample.dw2.weight": "encoder.pre_encode.conv.5.weight",
        "subsample.dw2.bias": "encoder.pre_encode.conv.5.bias",
        "subsample.pw2.weight": "encoder.pre_encode.conv.6.weight",
        "subsample.pw2.bias": "encoder.pre_encode.conv.6.bias",
        "subsample.out.weight": "encoder.pre_encode.out.weight",
        "subsample.out.bias": "encoder.pre_encode.out.bias",
    }
    v = src(m[name])
    return v.reshape(v.shape[0], -1) if v.ndim > 2 and name.startswith("subsample.pw") else v

# GGUF Q8 tensors carry K padded up to a multiple of 1024; slice every gq8
# matmul weight back to the checkpoint's unpadded K (read from source shapes).
_SUB_SRC = {"subsample.pw1.weight": "encoder.pre_encode.conv.3.weight",
            "subsample.pw2.weight": "encoder.pre_encode.conv.6.weight",
            "subsample.out.weight": "encoder.pre_encode.out.weight"}
def gq8k(name):
    m = gq8(name)
    k = int(np.prod(header[_SUB_SRC[name]]["shape"][1:]))
    assert m.shape[1] >= k, (name, m.shape, k)
    return m[:, :k]

def get_gguf(name):
    if (name.startswith("subsample.pw") and name.endswith(".weight")) or name == "subsample.out.weight":
        return gq8k(name)
    if name in ("subsample.conv0.weight", "subsample.dw1.weight", "subsample.dw2.weight"):
        return gf32(name).reshape(256, 1, 3, 3)
    return gf32(name)

for label, get in (("SRC", get_src), ("GGUF", get_gguf)):
    h, vlen = subsample(mel, get)
    print(f"{label} subsample out shape={h.shape} valid={vlen} row0[:4]={h[0,:4]} row12[:4]={h[12,:4]}")

h_src, vlen = subsample(mel, get_src)
h_gg, _ = subsample(mel, get_gguf)
rel = np.max(np.abs(h_src-h_gg)) / (np.max(np.abs(h_src)) + 1e-12)
print(f"subsample SRC-vs-GGUF maxrel={rel:.5f}")

# ---- encoder block 0 ----
def rope_cos_sin(T, dim=160, theta=10000.0):
    inv = 1.0 / theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim)  # [80]
    pos = np.arange(T, dtype=np.float64)
    fr = np.outer(pos, inv)  # [T,80]
    emb = np.concatenate([fr, fr], axis=-1)  # [T,160]
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)

def rotate_half(v):
    a, b = v[..., :v.shape[-1]//2], v[..., v.shape[-1]//2:]
    return np.concatenate([-b, a], axis=-1)

def enc_block0(h, get, bn_fold):
    T, D = h.shape
    H, HD = 8, 160
    x = h
    # FF1 macaron
    r = rmsnorm(x, get("enc.0.norm_ff1.weight"))
    ff = (silu(r @ get("enc.0.ff1.gate.weight").T + get("enc.0.ff1.gate.bias")) * (r @ get("enc.0.ff1.up.weight").T + get("enc.0.ff1.up.bias"))) @ get("enc.0.ff1.down.weight").T + get("enc.0.ff1.down.bias")
    x = x + 0.5 * ff
    # attn
    r = rmsnorm(x, get("enc.0.norm_attn.weight"))
    q = (r @ get("enc.0.attn.q.weight").T).reshape(T, H, HD)
    k = (r @ get("enc.0.attn.k.weight").T).reshape(T, H, HD)
    v = (r @ get("enc.0.attn.v.weight").T).reshape(T, H, HD)
    def qknorm(t, w):
        ms = np.mean(t.astype(np.float64)**2, axis=-1, keepdims=True)
        return (t * (1.0/np.sqrt(ms + 2.44140625e-10)).astype(np.float32) * w)
    q, k = qknorm(q, get("enc.0.attn.q_norm.weight")), qknorm(k, get("enc.0.attn.k_norm.weight"))
    cos, sin = rope_cos_sin(T)
    q = q * cos[:, None, :] + rotate_half(q) * sin[:, None, :]
    k = k * cos[:, None, :] + rotate_half(k) * sin[:, None, :]
    # attention per head (valid frames only: crop)
    Tv = vlen
    qc, kc, vc = q[:Tv], k[:Tv], v[:Tv]
    att = np.empty((Tv, H, HD), dtype=np.float32)
    for hh in range(H):
        s = (qc[:, hh] @ kc[:, hh].T) * (HD ** -0.5)
        s = s - s.max(axis=-1, keepdims=True)
        e = np.exp(s); e /= e.sum(axis=-1, keepdims=True)
        att[:, hh] = e @ vc[:, hh]
    attn_out = att.reshape(Tv, D) @ get("enc.0.attn.o.weight").T + get("enc.0.attn.o.bias")
    x = x.copy(); x[:Tv] += attn_out
    # conv module
    r = rmsnorm(x, get("enc.0.norm_conv.weight"))
    pw1 = r.T @ get("enc.0.conv.pw1.weight").T + get("enc.0.conv.pw1.bias")[:, None]  # [2560,T]
    a_, b_ = pw1[:D], pw1[D:]
    glu = a_ * (1.0/(1.0+np.exp(-b_)))  # [1280,T]
    glu[:, Tv:] = 0.0  # conv mask
    if bn_fold:
        dw = get("enc.0.conv.dw.weight")  # [1280,9] folded (gguf) dims [9,1280] -> reshape
        dwb = get("enc.0.conv.dw.bias")
    else:
        dw = get("enc.0.conv.dw.weight"); dwb = get("enc.0.conv.dw.bias")
    # depthwise conv k9 pad4 over glu [1280,T]
    gp = np.pad(glu, ((0,0),(4,4)))
    conv = np.zeros_like(glu)
    for tap in range(9):
        conv += dw[:, tap][:, None] * gp[:, tap:tap+T]
    conv += dwb[:, None]
    if not bn_fold:
        # explicit BN (source path): dw here is raw; apply BN now -- handled by caller variant below
        pass
    conv = silu(conv)
    pw2 = conv.T @ get("enc.0.conv.pw2.weight").T + get("enc.0.conv.pw2.bias")  # [T,1280]
    x = x + pw2
    # FF2
    r = rmsnorm(x, get("enc.0.norm_ff2.weight"))
    ff = (silu(r @ get("enc.0.ff2.gate.weight").T + get("enc.0.ff2.gate.bias")) * (r @ get("enc.0.ff2.up.weight").T + get("enc.0.ff2.up.bias"))) @ get("enc.0.ff2.down.weight").T + get("enc.0.ff2.down.bias")
    x = x + 0.5 * ff
    return x

def get_src_enc(name):
    P = "encoder.layers.0"
    mp = {
        "enc.0.norm_ff1.weight": f"{P}.norm_feed_forward1.weight",
        "enc.0.ff1.gate.weight": f"{P}.feed_forward1.gate_proj.weight",
        "enc.0.ff1.gate.bias": f"{P}.feed_forward1.gate_proj.bias",
        "enc.0.ff1.up.weight": f"{P}.feed_forward1.up_proj.weight",
        "enc.0.ff1.up.bias": f"{P}.feed_forward1.up_proj.bias",
        "enc.0.ff1.down.weight": f"{P}.feed_forward1.down_proj.weight",
        "enc.0.ff1.down.bias": f"{P}.feed_forward1.down_proj.bias",
        "enc.0.norm_attn.weight": f"{P}.norm_self_att.weight",
        "enc.0.attn.q.weight": f"{P}.self_attn.linear_q.weight",
        "enc.0.attn.k.weight": f"{P}.self_attn.linear_k.weight",
        "enc.0.attn.v.weight": f"{P}.self_attn.linear_v.weight",
        "enc.0.attn.o.weight": f"{P}.self_attn.linear_out.weight",
        "enc.0.attn.o.bias": f"{P}.self_attn.linear_out.bias",
        "enc.0.attn.q_norm.weight": f"{P}.self_attn.q_norm.weight",
        "enc.0.attn.k_norm.weight": f"{P}.self_attn.k_norm.weight",
        "enc.0.norm_conv.weight": f"{P}.norm_conv.weight",
        "enc.0.conv.pw1.weight": f"{P}.conv.pointwise_conv1.weight",
        "enc.0.conv.pw1.bias": f"{P}.conv.pointwise_conv1.bias",
        "enc.0.conv.dw.weight": f"{P}.conv.depthwise_conv.weight",
        "enc.0.conv.dw.bias": f"{P}.conv.depthwise_conv.bias",
        "enc.0.conv.pw2.weight": f"{P}.conv.pointwise_conv2.weight",
        "enc.0.conv.pw2.bias": f"{P}.conv.pointwise_conv2.bias",
        "enc.0.norm_ff2.weight": f"{P}.norm_feed_forward2.weight",
        "enc.0.ff2.gate.weight": f"{P}.feed_forward2.gate_proj.weight",
        "enc.0.ff2.gate.bias": f"{P}.feed_forward2.gate_proj.bias",
        "enc.0.ff2.up.weight": f"{P}.feed_forward2.up_proj.weight",
        "enc.0.ff2.up.bias": f"{P}.feed_forward2.up_proj.bias",
        "enc.0.ff2.down.weight": f"{P}.feed_forward2.down_proj.weight",
        "enc.0.ff2.down.bias": f"{P}.feed_forward2.down_proj.bias",
    }
    v = src(mp[name])
    if name == "enc.0.conv.dw.weight":
        return v[:, 0, :].copy()  # [1280,9] raw (BN applied separately below -- see enc_block0_src)
    if v.ndim > 2:
        return v.reshape(v.shape[0], -1)
    return v

_Q8_SUFFIXES = ("ff1.gate.weight", "ff1.up.weight", "ff1.down.weight", "ff2.gate.weight", "ff2.up.weight", "ff2.down.weight", "attn.q.weight", "attn.k.weight", "attn.v.weight", "attn.o.weight", "conv.pw1.weight", "conv.pw2.weight")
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
    # "enc.{i}.{rest}.weight" -> checkpoint shape gives unpadded K; slice to it
    m = gq8(name)
    i, rest = name.split(".", 2)[1], name.split(".", 2)[2]
    sname = f"encoder.layers.{i}." + _ENC_Q8_RENAME[rest]
    k = header[sname]["shape"][1]
    assert m.shape[1] >= k, (name, m.shape, k)
    return m[:, :k]

def get_gg_enc(name):
    if name.endswith(_Q8_SUFFIXES):
        return gq8k_enc(name)
    v = gf32(name)
    if name == "enc.0.conv.dw.weight":
        return v.reshape(1280, 9)
    return v

# NOTE: source path needs BN after depthwise; encode via bn_fold=False wrapper:
_orig_enc = enc_block0
def enc_block0_src(h):
    # monkeypatch: reuse _orig but intercept dw+bias to apply BN after conv.
    # Simpler: temporary globals via closure redefinition is messy; do explicit copy:
    return _enc_block0_impl(h, get_src_enc, use_bn=True)
def enc_block0_gg(h):
    return _enc_block0_impl(h, get_gg_enc, use_bn=False)

def _enc_block0_impl(h, get, use_bn):
    T, D = h.shape
    H, HD = 8, 160
    Tv = vlen
    x = h
    r = rmsnorm(x, get("enc.0.norm_ff1.weight"))
    ff = (silu(r @ get("enc.0.ff1.gate.weight").T + get("enc.0.ff1.gate.bias")) * (r @ get("enc.0.ff1.up.weight").T + get("enc.0.ff1.up.bias"))) @ get("enc.0.ff1.down.weight").T + get("enc.0.ff1.down.bias")
    x = x + 0.5 * ff
    r = rmsnorm(x, get("enc.0.norm_attn.weight"))
    q = (r @ get("enc.0.attn.q.weight").T).reshape(T, H, HD)
    k = (r @ get("enc.0.attn.k.weight").T).reshape(T, H, HD)
    v = (r @ get("enc.0.attn.v.weight").T).reshape(T, H, HD)
    def qknorm(t, w):
        ms = np.mean(t.astype(np.float64)**2, axis=-1, keepdims=True)
        return (t * (1.0/np.sqrt(ms + 2.44140625e-10)).astype(np.float32) * w)
    q, k = qknorm(q, get("enc.0.attn.q_norm.weight")), qknorm(k, get("enc.0.attn.k_norm.weight"))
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
    x = x.copy(); x[:Tv] += att.reshape(Tv, D) @ get("enc.0.attn.o.weight").T + get("enc.0.attn.o.bias")
    r = rmsnorm(x, get("enc.0.norm_conv.weight"))
    pw1 = get("enc.0.conv.pw1.weight") @ r.T + get("enc.0.conv.pw1.bias")[:, None]
    glu = pw1[:D] * (1.0/(1.0+np.exp(-pw1[D:])))
    glu[:, Tv:] = 0.0
    dw = get("enc.0.conv.dw.weight"); dwb = get("enc.0.conv.dw.bias")
    gp = np.pad(glu, ((0,0),(4,4)))
    conv = np.zeros_like(glu)
    for tap in range(9):
        conv += dw[:, tap][:, None] * gp[:, tap:tap+T]
    conv += dwb[:, None]
    if use_bn:
        P = "encoder.layers.0.conv.batch_norm"
        gamma = src(f"{P}.weight"); beta = src(f"{P}.bias")
        mean = src(f"{P}.running_mean"); var = src(f"{P}.running_var")
        conv = (conv - mean[:, None]) / np.sqrt(var[:, None] + 1e-5) * gamma[:, None] + beta[:, None]
    conv = silu(conv)
    x = x + (conv.T @ get("enc.0.conv.pw2.weight").T + get("enc.0.conv.pw2.bias"))
    r = rmsnorm(x, get("enc.0.norm_ff2.weight"))
    ff = (silu(r @ get("enc.0.ff2.gate.weight").T + get("enc.0.ff2.gate.bias")) * (r @ get("enc.0.ff2.up.weight").T + get("enc.0.ff2.up.bias"))) @ get("enc.0.ff2.down.weight").T + get("enc.0.ff2.down.bias")
    x = x + 0.5 * ff
    return x

o_src = enc_block0_src(h_src)
o_gg = enc_block0_gg(h_gg)
for lbl, o in (("SRC", o_src), ("GGUF", o_gg)):
    print(f"{lbl} block0 row0[:4]={o[0,:4]} row12[:4]={o[12,:4]}")
rel = np.max(np.abs(o_src-o_gg)) / (np.max(np.abs(o_src)) + 1e-12)
print(f"block0 SRC-vs-GGUF maxrel={rel:.5f}")
print("mel[0,:4]=", mel[0,:4], "mel[100,:4]=", mel[100,:4])
print("DONE")
