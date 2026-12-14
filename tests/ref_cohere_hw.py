#!/usr/bin/env python3
"""Expected dumps for the Ring-0 Cohere frontend hardware test.

Signal (must match ASM exactly): N=16000 samples,
  sine recurrence f32: y0=0, y1=sin(w), y[n]=2cos(w)*y[n-1]-y[n-2], w=2pi*440/16000
  LCG u32: s=s*1664525+1013904223; u=(s>>16)&0x7fff; noise=u/16384-1 (f32)
  x = sine*0.3 + noise*0.2 (f32 ops)
Then the standard frontend (preemphasis, centered STFT hann400, power, mel
fb from GGUF, log(+2^-24), per-bin norm over valid=100 frames).
Prints hex32 bits of mel[0,:8] and mel[50,:8] (engine dump format).
"""
import mmap, struct
from pathlib import Path
import numpy as np

GGUF = Path.home() / "gpu-mux/00-engine/baremetal/build/CohereTranscribe2-q8_0.gguf"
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

N = 16000
w_ang = 2.0 * np.pi * 440.0 / 16000.0
c = np.float32(2.0 * np.cos(w_ang))
sine = np.zeros(N, dtype=np.float32)
if N > 1:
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
y = np.empty_like(x)
y[0] = x[0]
y[1:] = x[1:] - np.float32(0.97) * x[:-1]
valid = N // 160
total = valid + 1
padded = np.zeros(N + 512, dtype=np.float32)
padded[256:256+N] = y
frames = np.empty((total, 512), dtype=np.float32)
for i in range(total):
    frames[i] = padded[i*160: i*160+512]
frames[:, 56:456] *= win400[None, :]
spec = np.fft.rfft(frames, n=512, axis=1)
power = (spec.real**2 + spec.imag**2).astype(np.float32)
mel = np.log(power @ fb.T + np.float32(2.0**-24))
v = mel[:valid]
mean = v.mean(axis=0, keepdims=True)
var = ((v - mean)**2).sum(axis=0, keepdims=True) / (valid - 1)
out = (mel - mean) / (np.sqrt(var) + np.float32(1e-5))
out[valid:] = 0.0
def hx(row):
    return "".join("%08x" % int(np.float32(v).view(np.int32)) for v in row[:8])
print("M0", hx(out[0]))
print("M50", hx(out[50]))
print("M0dec", [float(v) for v in out[0,:4]])
print("M50dec", [float(v) for v in out[50,:4]])
