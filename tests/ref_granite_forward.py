import mmap, struct, json
import numpy as np

GG = "/home/agent/gpu-mux/00-engine/baremetal/build/Granite-Docling-text-q8_0.gguf"
f = open(GG, "rb"); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
magic, ver, nten, nkv = struct.unpack_from("<IIQQ", mm, 0); pos = 24
def rdstr(p):
    n, = struct.unpack_from("<Q", mm, p); return mm[p+8:p+8+n].decode(), p+8+n
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
META = {}
for _ in range(nkv):
    k, pos = rdstr(pos); t, = struct.unpack_from("<I", mm, pos); pos += 4
    if t == 8: v, pos = rdstr(pos)
    elif t == 9:
        et, cnt = struct.unpack_from("<IQ", mm, pos); pos += 12
        if et == 8:
            v = []
            for _ in range(cnt):
                s_, pos = rdstr(pos); v.append(s_)
        else:
            v = None; pos += SZ[et]*cnt
    else:
        fmt = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}[t]
        v, = struct.unpack_from("<"+fmt, mm, pos); pos += SZ[t]
    META[k] = v
T = {}
for _ in range(nten):
    name, pos = rdstr(pos); nd, = struct.unpack_from("<I", mm, pos); pos += 4
    dims = struct.unpack_from("<%dQ"%nd, mm, pos); pos += 8*nd
    typ, off = struct.unpack_from("<IQ", mm, pos); pos += 12
    T[name] = (dims, typ, off)
DS = pos + ((-pos) % 32)

def deq(name):
    dims, typ, off = T[name]
    k = dims[0]; n = dims[1] if len(dims) > 1 else 1
    nb = n * (k//32)
    raw = np.frombuffer(bytes(mm[DS+off: DS+off+nb*34]), dtype=np.uint8).reshape(-1, 34)
    sc = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
    q = raw[:, 2:].view(np.int8).astype(np.float32)
    return (q * sc[:, None]).reshape(n, k).astype(np.float64)

def f32v(name):
    dims, typ, off = T[name]
    return np.frombuffer(bytes(mm[DS+off: DS+off+4*dims[0]]), dtype="<f4").astype(np.float64).copy()

DIM, NH, NKV, HD = 2048, 16, 4, 128
def rms(x, w, eps=1e-5):
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + eps) * w

def rope(x, pos):
    # x: (..., heads, hd) ; split-half rotate, theta=1e7, full rotary
    half = HD//2
    freqs = 1e7 ** (-np.arange(0, HD, 2, dtype=np.float64) / HD)  # (half,)
    ang = pos[:, None] * freqs[None, :]                            # (T, half)
    cos = np.cos(ang)[None, :, None, :] if x.ndim == 4 else np.cos(ang)
    sin = np.sin(ang)[None, :, None, :] if x.ndim == 4 else np.sin(ang)
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1*cos - x2*sin, x2*cos + x1*sin], axis=-1)

def forward(ids):
    T_ = len(ids)
    x = deq_emb(ids)
    pos = np.arange(T_)
    for li in range(24):
        g = f"blk.{li}"
        h = rms(x, f32v(f"{g}.attn_norm.weight"))
        wq_full = deq(f"{g}.attn_q.weight")                  # (4096,2048) interleaved [Q_h|0]
        wq = wq_full.reshape(NH, 2, HD, DIM)[:, 0].reshape(NH*HD, DIM)
        q = (h @ wq.T).reshape(T_, NH, HD)
        k = (h @ deq(f"{g}.attn_k.weight").T).reshape(T_, NKV, HD)
        v = (h @ deq(f"{g}.attn_v.weight").T).reshape(T_, NKV, HD)
        q = rope(q.transpose(1,0,2)[None], pos)[0].transpose(1,0,2) if False else rope4(q, pos)
        k = rope4(k, pos)
        out = np.zeros((T_, NH, HD))
        scale = 1.0/np.sqrt(HD)
        for hh in range(NH):
            kh = hh // 4
            s = np.einsum('td,sd->ts', q[:,hh], k[:,kh]) * scale
            m = np.tril(np.ones((T_,T_)))
            s = np.where(m>0, s, -1e30)
            s = s - s.max(axis=-1, keepdims=True)
            e = np.exp(s) * m
            e = e / e.sum(axis=-1, keepdims=True)
            out[:,hh] = e @ v[:,kh]
        x = x + out.reshape(T_, DIM) @ deq(f"{g}.attn_output.weight").T
        h2 = rms(x, f32v(f"{g}.post_attention_norm.weight"))
        gg = h2 @ deq(f"{g}.ffn_gate.weight").T
        uu = h2 @ deq(f"{g}.ffn_up.weight").T
        act = (gg / (1.0+np.exp(-gg))) * uu
        x = x + act @ deq(f"{g}.ffn_down.weight").T
    return x

def rope4(x, pos):
    # x: (T, heads, hd)
    half = HD//2
    freqs = 1e7 ** (-np.arange(0, HD, 2, dtype=np.float64) / HD)
    ang = pos[:, None] * freqs[None, :]
    cos = np.cos(ang)[:, None, :]; sin = np.sin(ang)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1*cos - x2*sin, x2*cos + x1*sin], axis=-1)

_emb_cache = {}
def deq_emb(ids):
    dims, typ, off = T["token_embd.weight"]
    rows = []
    for i in ids:
        if i not in _emb_cache:
            k = DIM; nb = k//32
            raw = np.frombuffer(bytes(mm[DS+off+i*nb*34: DS+off+(i+1)*nb*34]), dtype=np.uint8).reshape(-1,34)
            sc = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
            q = raw[:, 2:].view(np.int8).astype(np.float32)
            _emb_cache[i] = (q * sc[:, None]).reshape(k).astype(np.float64)
        rows.append(_emb_cache[i])
    return np.stack(rows)

def logits_last(x):
    h = rms(x[-1:], f32v("output_norm.weight"))[0]
    dims, typ, off = T["token_embd.weight"]
    best = []
    for r0 in range(0, 133800, 4096):
        rows = deq_rows("token_embd.weight", r0, min(4096, 133800-r0))
        best.append(rows @ h)
    return np.concatenate(best)

def deq_rows(name, r0, rows):
    dims, typ, off = T[name]; k = dims[0]; nb = rows*(k//32)
    raw = np.frombuffer(bytes(mm[DS+off+r0*(k//32)*34: DS+off+(r0+rows)*(k//32)*34]), dtype=np.uint8).reshape(-1,34)
    sc = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
    q = raw[:, 2:].view(np.int8).astype(np.float32)
    return (q * sc[:, None]).reshape(rows, k).astype(np.float64)

ids = [int(x, 16) for x in open("/tmp/our_ids.txt").read().split(",") if x.strip()]
print("prompt ids:", ids)
toks = META["tokenizer.ggml.tokens"]
def detok(idlist):
    # byte-level alphabet reverse
    bs = bytes(range(256))
    # build unicode->byte map (gpt2 alphabet)
    inv = {}
    n = 0
    for b in range(256):
        c = chr(b)
        if b in (33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,58,59,60,61,62,63,64,91,92,93,94,95,96,123,124,125,126) or b>32 and b<127 or b>160:
            pass
    # simpler: use known ranges from gpt2 bytes_to_unicode
    def b2u():
        bs_ = list(range(ord("!"), ord("~")+1)) + list(range(ord("¡"), ord("¬")+1)) + list(range(ord("®"), ord("ÿ")+1))
        cs = bs_[:]
        n = 0
        for b in range(256):
            if b not in bs_:
                bs_.append(b); cs.append(256+n); n += 1
        return {b: chr(c) for b, c in zip(bs_, cs)}
    m = b2u(); rev = {v:k for k,v in m.items()}
    out = b"<|sep|>"
    bts = b"".join(bytes([rev.get(c, ord(c)) if ord(c)<256 or c in rev else 63]) for t in [toks[i] for i in idlist] for c in t)
    return bts

gen = []
cur = list(ids)
for step in range(12):
    x = forward(cur)
    lg = logits_last(x)
    nxt = int(np.argmax(lg))
    gen.append(nxt); cur.append(nxt)
    print(f"step {step}: next={nxt} ({toks[nxt]!r}) top3={np.argsort(lg)[-3:][::-1].tolist()}")
print("GEN:", gen)
print("GEN_TEXT:", detok(gen))
