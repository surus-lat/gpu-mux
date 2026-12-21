#!/usr/bin/env python3
"""Expected subsampler dumps for the Ring-0 test (1s synthetic signal, GGUF weights).
Mirrors tests/ref_cohere_hw.py frontend, then subsampler stages; prints hex32 dumps:
C0 = conv0 out plane0 row0 ow0..7 ; C9 = final out rows 0 and 12 first 8 each.
"""
import mmap, os, struct, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_k import dequantize_q4k_rows

GGUF = Path(os.environ.get("COHERE_GGUF",
            str(Path.home() / "gpu-mux/00-engine/baremetal/build/CohereTranscribe2-q8_0.gguf")))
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
def gf32(name):
    dims, tt, off = gt[name]
    n = int(np.prod(dims))
    return np.frombuffer(gm[data_start+off:data_start+off+n*4], dtype="<f4").copy()
def gq8(name):
    dims, tt, off = gt[name]
    N, K = int(dims[1]), int(dims[0])
    if tt == 8:
        raw = np.frombuffer(gm[data_start+off:data_start+off+(N*(K//32))*34], dtype=np.uint8).reshape(-1, 34)
        scales = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(N, K//32)
        q = raw[:, 2:].view(np.int8).astype(np.float32).reshape(N, K//32, 32)
        return (q * scales[:, :, None]).reshape(N, K)
    if tt == 12:
        raw = bytes(gm[data_start+off:data_start+off+N*(K//256)*144])
        return dequantize_q4k_rows(raw, N, K)
    raise TypeError(f"{name}: type {tt}")

# signal identical to ref_cohere_hw.py
N = 16000
w_ang = 2.0 * np.pi * 440.0 / 16000.0
c = np.float32(2.0 * np.cos(w_ang))
sine = np.zeros(N, dtype=np.float32)
sine[1] = np.float32(np.sin(w_ang))
for n in range(2, N):
    sine[n] = np.float32(c * sine[n-1] - sine[n-2])
state = np.uint32(0x12345678)
noise = np.empty(N, dtype=np.float32)
for n in range(N):
    state = np.uint32(state * np.uint32(1664525) + np.uint32(1013904223))
    u = int((int(state) >> 16) & 0x7fff)
    noise[n] = np.float32(u) / np.float32(16384.0) - np.float32(1.0)
x = sine * np.float32(0.3) + noise * np.float32(0.2)

fb = gf32("mel_fb").reshape(128, 257)
win400 = gf32("mel_window")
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
mel = mel.astype(np.float32)

def silu(v): return v * (0.5 * (1.0 + np.tanh(0.5 * v)))
def conv2d_s2(x, W, b, groups=1):
    Cin, H, Wd = x.shape
    xp = np.pad(x, ((0,0),(1,1),(1,1)))
    Ho = (H + 2 - 3)//2 + 1; Wo = (Wd + 2 - 3)//2 + 1
    out = np.zeros((W.shape[0], Ho, Wo), dtype=np.float32)
    if groups == 1:
        for kh in range(3):
            for kw in range(3):
                out += np.einsum('oc,chw->ohw', W[:, :, kh, kw], xp[:, kh:kh+2*Ho:2, kw:kw+2*Wo:2])
    else:
        for kh in range(3):
            for kw in range(3):
                out += W[:, 0, kh, kw][:, None, None] * xp[:, kh:kh+2*Ho:2, kw:kw+2*Wo:2]
    return out + b[:, None, None]

def stage_valid(L): return (L - 1)//2 + 1
x = mel[None, :, :]  # [1,T,F]
vlen = valid
x = conv2d_s2(x, gf32("subsample.conv0.weight").reshape(256,1,3,3), gf32("subsample.conv0.bias"))
vlen = stage_valid(vlen); x[:, vlen:, :] = 0.0
c0_raw = x[0,0,:8].copy()
x = silu(x)
c0_dump = x[0,0,:8].copy()
stage_dumps = {}
for dw_n, pw_n in (("subsample.dw1", "subsample.pw1"), ("subsample.dw2", "subsample.pw2")):
    x = conv2d_s2(x, gf32(f"{dw_n}.weight").reshape(256,1,3,3), gf32(f"{dw_n}.bias"), groups=256)
    vlen = stage_valid(vlen); x[:, vlen:, :] = 0.0
    stage_dumps[dw_n] = x[0,0,:8].copy()
    pw = gq8(f"{pw_n}.weight")[:, :256]
    C, T, F = x.shape
    xx = x.transpose(1,2,0).reshape(T*F, C)
    if dw_n == "subsample.dw1": stage_dumps["T1"] = xx[0,:8].copy()
    xx = xx @ pw.T + gf32(f"{pw_n}.bias")
    xx[vlen*F:, :] = 0.0
    xx = silu(xx)
    stage_dumps[pw_n] = xx[0,:8].copy()
    x = xx.reshape(T, F, C).transpose(2,0,1)
x = x.transpose(1,0,2).reshape(x.shape[1], -1)
out = x @ gq8("subsample.out.weight").T + gf32("subsample.out.bias")
def hx(vals): return "".join("%08x" % (int(np.float32(v).view(np.int32)) & 0xffffffff) for v in vals[:8])
print("Braw", hx(c0_raw))
print("D1", hx(stage_dumps["subsample.dw1"]))
print("T1", hx(stage_dumps["T1"]))
print("P1", hx(stage_dumps["subsample.pw1"]))
print("D2", hx(stage_dumps["subsample.dw2"]))
print("P2", hx(stage_dumps["subsample.pw2"]))
print("C0", hx(c0_dump))
print("C9", hx(out[0]))
print("C9r12", hx(out[12]))
print("C0dec", [float(v) for v in c0_dump[:4]])
print("C9dec", [float(v) for v in out[0,:4]], [float(v) for v in out[12,:4]])
print("shapes: mel", mel.shape, "final", out.shape)
