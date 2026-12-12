import mmap, struct
import numpy as np

GG = "/home/agent/gpu-mux/00-engine/baremetal/build/Granite-Docling-text-q8_0.gguf"
f = open(GG, "rb"); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
magic, ver, nten, nkv = struct.unpack_from("<IIQQ", mm, 0); pos = 24
def rdstr(p):
    n, = struct.unpack_from("<Q", mm, p); return mm[p+8:p+8+n].decode(), p+8+n
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
for _ in range(nkv):
    k, pos = rdstr(pos); t, = struct.unpack_from("<I", mm, pos); pos += 4
    if t == 8: v, pos = rdstr(pos)
    elif t == 9:
        et, cnt = struct.unpack_from("<IQ", mm, pos); pos += 12
        if et == 8:
            for _ in range(cnt): s_, pos = rdstr(pos)
        else: pos += SZ[et]*cnt
    else: pos += SZ[t]
T = {}
for _ in range(nten):
    name, pos = rdstr(pos); nd, = struct.unpack_from("<I", mm, pos); pos += 4
    dims = struct.unpack_from("<%dQ"%nd, mm, pos); pos += 8*nd
    typ, off = struct.unpack_from("<IQ", mm, pos); pos += 12
    T[name] = (dims, typ, off)
DS = pos + ((-pos) % 32)
ROWB = 34*64  # 2048/32 blocks * 34

def deq(name, rows=None):
    dims, typ, off = T[name]
    k = dims[0]; n = dims[1] if len(dims) > 1 else 1
    if rows is None: rows = n
    nb = rows * (k//32)
    raw = np.frombuffer(bytes(mm[DS+off: DS+off+nb*34]), dtype=np.uint8).reshape(-1, 34)
    sc = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
    q = raw[:, 2:].view(np.int8).astype(np.float32)
    return (q * sc[:, None]).reshape(rows, k)

def f32v(name):
    dims, typ, off = T[name]
    return np.frombuffer(bytes(mm[DS+off: DS+off+4*dims[0]]), dtype="<f4").copy()

def f32bits(hexstr):
    words = [int(hexstr[i:i+8], 16) for i in range(0, len(hexstr), 8)]
    return np.array(words, dtype=np.uint32).view(np.float32)

HD0 = f32bits("3c0200003ed750003ef7d000be430000")
HD1 = f32bits("bd864f744064b7c0c06dffb83fc792e8")
HD2 = f32bits("3decbcbc3f1344e63df74b18be27c461")

def rmsnorm(x, w, eps=1e-5):
    return x / np.sqrt(np.mean(x*x) + eps) * w

emb = deq("token_embd.weight")
for cand in (100256, 100257, 100258):
    row = emb[cand]
    err = np.max(np.abs(row[:4] - HD0))
    print(f"token {cand}: embed[0:4] err vs HD0 = {err:.6g}  vals={row[:4]}")
tok = min((100256,100257,100258), key=lambda c: np.max(np.abs(emb[c][:4]-HD0)))
print("identified token0 =", tok)
sx = emb[tok].astype(np.float64)
an = f32v("blk.0.attn_norm.weight").astype(np.float64)
n1 = rmsnorm(sx, an)
print("sx_norm err vs HD1:", float(np.max(np.abs(n1[:4]-HD1))), "ref vals", n1[:4].astype(np.float32), "eng", HD1)

wq = deq("blk.0.attn_q.weight", rows=2048).astype(np.float64)
wk = deq("blk.0.attn_k.weight").astype(np.float64)
wv = deq("blk.0.attn_v.weight").astype(np.float64)
wo = deq("blk.0.attn_output.weight").astype(np.float64)
# token0 pos0: rope identity; attn out per head = V of its kv head (single token)
V = n1 @ wv.T                      # (512,)
attn = np.concatenate([V[(h//4)*128:(h//4)*128+128] for h in range(16)])
sx1 = sx + attn @ wo.T
pn = f32v("blk.0.post_attention_norm.weight").astype(np.float64)
n2 = rmsnorm(sx1, pn)
dg = deq("blk.0.ffn_gate.weight").astype(np.float64)
du = deq("blk.0.ffn_up.weight").astype(np.float64)
dd = deq("blk.0.ffn_down.weight").astype(np.float64)
g = n2 @ dg.T; u = n2 @ du.T
silu = g / (1.0 + np.exp(-g))
sx2 = sx1 + (silu * u) @ dd.T
print("layer0 out[0:4] ref:", sx2[:4].astype(np.float32), "eng HD2:", HD2)
print("layer0 out err[0:4]:", float(np.max(np.abs(sx2[:4]-HD2))))
print("layer0 out err[full2048] vs HD2[0:4] only first4 comparable")
np.save("/tmp/ref_sx2_tok0.npy", sx2)
