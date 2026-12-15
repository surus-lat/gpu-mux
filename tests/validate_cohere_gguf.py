#!/usr/bin/env python3
"""Validate CohereTranscribe2-q8_0.gguf against the BF16 safetensors source."""
import json, mmap, struct, sys
from pathlib import Path
import numpy as np

SRC = Path.home() / "models/cohere-transcribe-2.0/model.safetensors"
GGUF = Path(__file__).resolve().parents[1] / "00-engine/baremetal/build/CohereTranscribe2-q8_0.gguf"

def bf16(raw):
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).copy()

sf = open(SRC, "rb")
hlen, = struct.unpack("<Q", sf.read(8))
header = json.loads(sf.read(hlen))
mm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
base = 8 + hlen
def src_f32(name):
    info = header[name]
    s, e = info["data_offsets"]
    return bf16(mm[base+s:base+e]).reshape(info["shape"])

g = open(GGUF, "rb")
magic, ver, nt, nkv = struct.unpack("<IIQQ", g.read(24))
assert magic == 0x46554747 and ver == 3, hex(magic)
def rd_str(f):
    n, = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8")
def rd_val(f, t):
    if t == 0: return struct.unpack("<b", f.read(1))[0]
    if t == 1: return struct.unpack("<B", f.read(1))[0]
    if t == 2: return struct.unpack("<H", f.read(2))[0]
    if t == 3: return struct.unpack("<H", f.read(2))[0]
    if t == 4: return struct.unpack("<I", f.read(4))[0]
    if t == 5: return struct.unpack("<I", f.read(4))[0]
    if t == 6: return struct.unpack("<f", f.read(4))[0]
    if t == 7: return bool(struct.unpack("<B", f.read(1))[0])
    if t == 8: return rd_str(f)
    if t == 9:
        et, = struct.unpack("<I", f.read(4))
        n, = struct.unpack("<Q", f.read(8))
        return [rd_val(f, et) for _ in range(n)]
    if t == 10: return struct.unpack("<q", f.read(8))[0]
    if t == 11: return struct.unpack("<Q", f.read(8))[0]
    if t == 12: return struct.unpack("<d", f.read(8))[0]
    raise ValueError(t)
kv = {}
for _ in range(nkv):
    k = rd_str(g); t, = struct.unpack("<I", g.read(4)); kv[k] = rd_val(g, t)
tensors = {}
for _ in range(nt):
    name = rd_str(g)
    nd, = struct.unpack("<I", g.read(4))
    dims = struct.unpack("<%dQ" % nd, g.read(8*nd))
    tt, off = struct.unpack("<IQ", g.read(12))
    tensors[name] = (dims, tt, off)
data_start = (g.tell() + 31) & ~31
fsize = GGUF.stat().st_size
print(f"tensors={nt} kv={nkv} data_start={data_start} size={fsize}")
assert kv["general.architecture"] == "cohere_asr_v2"
assert kv["tokenizer.ggml.eos_token_id"] == 3 and kv["tokenizer.ggml.bos_token_id"] == 4
assert kv["cohere.tok_verbatim"] == 221 and kv["cohere.dec_start_id"] == 13764
assert len(kv["tokenizer.ggml.tokens"]) == 16384
# offsets contiguous & within file
items = sorted(tensors.items(), key=lambda x: x[1][2])
prev_end = 0
def tbytes(dims, tt):
    n = int(np.prod(dims))
    return n*4 if tt == 0 else (n//32)*34
for name, (dims, tt, off) in items:
    assert off >= prev_end and off % 32 == 0, (name, off, prev_end)
    prev_end = off + tbytes(dims, tt)
assert data_start + prev_end <= fsize
print("offsets ok, last end", prev_end)

gm = mmap.mmap(g.fileno(), 0, access=mmap.ACCESS_READ)
def gbytes(name):
    dims, tt, off = tensors[name]
    return gm[data_start+off: data_start+off+tbytes(dims, tt)]
def deq_q8(name):
    dims, tt, off = tensors[name]
    raw = np.frombuffer(gbytes(name), dtype=np.uint8).reshape(-1, 34)
    scales = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(dims[1], dims[0]//32)
    q = raw[:, 2:].view(np.int8).astype(np.float32).reshape(dims[1], dims[0]//32, 32)
    return (q * scales[:, :, None]).reshape(dims[1], dims[0])
def gf32(name):
    return np.frombuffer(gbytes(name), dtype="<f4").copy()

def relerr(a, b):
    return float(np.max(np.abs(a-b)) / (np.max(np.abs(a)) + 1e-12)), float(np.mean(np.abs(a-b)) / (np.mean(np.abs(a)) + 1e-12))

checks = [
    ("token_embd.weight", "transf_decoder._decoder.embedding.token_embedding.weight"),
    ("enc.0.ff1.gate.weight", "encoder.layers.0.feed_forward1.gate_proj.weight"),
    ("enc.47.attn.q.weight", "encoder.layers.47.self_attn.linear_q.weight"),
    ("dec.7.ffn.down.weight", "transf_decoder._decoder.layers.7.ffn.down_proj.weight"),
    ("dec.bridge.weight", "transf_decoder._decoder.encoder_bridge.weight"),
    ("subsample.out.weight", "encoder.pre_encode.out.weight"),
]
for gname, sname in checks:
    a = src_f32(sname); b = deq_q8(gname)
    assert b.shape[0] == a.shape[0], (gname, b.shape, a.shape)
    korig = a.shape[1]
    kpad = b.shape[1]
    assert kpad >= korig and kpad % 1024 == 0, (gname, kpad, korig)
    if kpad > korig:  # K-padded tensor: compare only the first Korig columns
        padzero = float(np.max(np.abs(b[:, korig:])))
        assert padzero == 0.0, (gname, "pad not zero", padzero)
        b = b[:, :korig]
    mx, mn = relerr(a, b)
    print(f"{gname}: maxrel={mx:.4f} meanrel={mn:.5f} shape={b.shape} korig={korig} kpad={kpad}")
    assert mn < 0.02, gname

# BN fold spot check (exact vs manual fold)
p = "encoder.layers.0"
w = src_f32(f"{p}.conv.depthwise_conv.weight")[:, 0, :]
b = src_f32(f"{p}.conv.depthwise_conv.bias")
gamma = src_f32(f"{p}.conv.batch_norm.weight"); beta = src_f32(f"{p}.conv.batch_norm.bias")
mean = src_f32(f"{p}.conv.batch_norm.running_mean"); var = src_f32(f"{p}.conv.batch_norm.running_var")
scale = gamma / np.sqrt(var + 1e-5)
wf_ref = (w * scale[:, None]).astype("<f4")
wf_got = gf32("enc.0.conv.dw.weight").reshape(1280, 9)
bf_ref = ((b - mean) * scale + beta).astype("<f4")
bf_got = gf32("enc.0.conv.dw.bias")
print("BN fold w max abs diff:", float(np.max(np.abs(wf_ref - wf_got))), " b:", float(np.max(np.abs(bf_ref - bf_got))))
assert np.array_equal(wf_ref, wf_got) and np.array_equal(bf_ref, bf_got)

# mel_fb identity
fb_ref = src_f32("preprocessor.featurizer.fb")[0]
fb_got = gf32("mel_fb").reshape(128, 257)
print("mel_fb identical:", np.array_equal(fb_ref, fb_got))
assert np.array_equal(fb_ref, fb_got)
print("ALL OK")
