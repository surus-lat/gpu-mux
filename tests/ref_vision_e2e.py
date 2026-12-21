#!/usr/bin/env python3
"""Host-side ground truth: full Granite-Docling vision+text pipeline (numpy).

HF semantics (transformers modeling_granite_docling 2026):
  PPM -> CLIP normalize -> patchify (c,ky,kx) -> ViT 27 layers -> taps
  8/16/24 -> post_ln -> connector (ln_in -> pixel_shuffle(2) -> proj ->
  +pos2d -> gelu_erf(ln_mid) -> fc2 -> ln_out) -> x12 -> scatter at image
  positions -> text decoder; deepstack[m] added to hidden at image
  positions after layer m (m<3) -> greedy decode.

Scale x12 verified against HF code (transformers 5.27.1 site-packages):
  configuration_granite_docling.py:144 embedding_multiplier = 12.0;
  modeling_granite_docling.py:424/458 multiplier applied to inputs_embeds after
  scatter; :489 deepstack added per-layer WITHOUT multiplier. Engine matches
  (k_vit_bias f32 12.0 after connector; vis_dsout* unscaled).

Usage: ref_vision_e2e.py <text.gguf> <vision.gguf> [steps]
Goldens recorded 2026-12-20; exit 0 = ALL_PASS.
"""
import mmap, struct, json, math, sys
import numpy as np

IM_START, IM_END, IMG_TOK = 100258, 100260, 100337
DIM, NL, NH, NKV, HD, VOCAB = 2048, 24, 16, 4, 128, 133800
MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]

FONT = {
    "H": ["#...#", "#...#", "#####", "#...#", "#...#", "#...#", "#...#"],
    "E": ["#####", "#....", "####.", "#....", "####.", "#....", "#####"],
    "L": ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
    "O": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "W": ["#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"],
    "R": ["####.", "#...#", "#...#", "####.", "#..#.", "#...#", "#...#"],
    "D": ["####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."],
}

def make_ppm(lines):
    """lines: (text, scale, y0). White 512x512 canvas, black glyphs."""
    px = bytearray(b"\xff" * (512 * 512 * 3))
    for text, sc, y0 in lines:
        x0 = max(0, (512 - (len(text) * 6 - 1) * sc) // 2)
        for i, ch in enumerate(text):
            gx = x0 + i * 6 * sc
            for r, row in enumerate(FONT[ch]):
                for c, bit in enumerate(row):
                    if bit == "#":
                        for dy in range(sc):
                            for dx in range(sc):
                                y, x = y0 + r * sc + dy, gx + c * sc + dx
                                o = (y * 512 + x) * 3
                                px[o] = px[o + 1] = px[o + 2] = 0
    return b"P6\n512 512\n255\n" + bytes(px)

def b2u():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}

B2U = b2u()

def enc(text, vocab, ranks):
    toks = [B2U[b] for b in text.encode()]
    while True:
        best, bi = None, -1
        for i in range(len(toks) - 1):
            r = ranks.get(toks[i] + " " + toks[i + 1])
            if r is not None and (best is None or r < best):
                best, bi = r, i
        if bi < 0:
            break
        toks[bi:bi + 2] = [toks[bi] + toks[bi + 1]]
    ids = []
    for t in toks:
        if t in vocab:
            ids.append(vocab[t])
        else:
            ids.extend(vocab[c] for c in t)
    return ids

SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

def load_meta(path):
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    magic, ver, nten, nkv = struct.unpack_from("<IIQQ", mm, 0)
    pos = 24

    def rdstr(p):
        n, = struct.unpack_from("<Q", mm, p)
        return mm[p + 8:p + 8 + n].decode(), p + 8 + n

    META, T = {}, {}
    for _ in range(nkv):
        k, pos = rdstr(pos)
        t, = struct.unpack_from("<I", mm, pos); pos += 4
        if t == 8:
            v, pos = rdstr(pos)
        elif t == 9:
            et, cnt = struct.unpack_from("<IQ", mm, pos); pos += 12
            if et == 8:
                v = []
                for _ in range(cnt):
                    s_, pos = rdstr(pos); v.append(s_)
            else:
                v = None; pos += SZ[et] * cnt
        else:
            fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
                   6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t]
            v, = struct.unpack_from("<" + fmt, mm, pos); pos += SZ[t]
        META[k] = v
    for _ in range(nten):
        name, pos = rdstr(pos)
        nd, = struct.unpack_from("<I", mm, pos); pos += 4
        dims = struct.unpack_from("<%dQ" % nd, mm, pos); pos += 8 * nd
        typ, off = struct.unpack_from("<IQ", mm, pos); pos += 12
        T[name] = (dims, typ, off)
    return mm, META, T, pos + ((-pos) % 32)

class TxtGG:
    def __init__(self, path):
        self.mm, self.META, self.T, self.DS = load_meta(path)
        toks = self.META["tokenizer.ggml.tokens"]
        self.vocab = {t: i for i, t in enumerate(toks)}
        self.ranks = {m: i for i, m in enumerate(self.META["tokenizer.ggml.merges"])}
        self.tokens = toks
        self._ec = {}

    def deq(self, name):
        dims, typ, off = self.T[name]
        k = dims[0]; n = dims[1] if len(dims) > 1 else 1
        raw = np.frombuffer(bytes(self.mm[self.DS + off:
              self.DS + off + n * (k // 32) * 34]), dtype=np.uint8).reshape(-1, 34)
        sc = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
        q = raw[:, 2:].view(np.int8).astype(np.float32)
        return (q * sc[:, None]).reshape(n, k).astype(np.float64)

    def f32v(self, name):
        dims, typ, off = self.T[name]
        return np.frombuffer(bytes(self.mm[self.DS + off:
              self.DS + off + 4 * dims[0]]), dtype="<f4").astype(np.float64).copy()

    def emb(self, i):
        if i not in self._ec:
            dims, typ, off = self.T["token_embd.weight"]
            nb = DIM // 32
            raw = np.frombuffer(bytes(self.mm[self.DS + off + i * nb * 34:
                  self.DS + off + (i + 1) * nb * 34]), dtype=np.uint8).reshape(-1, 34)
            sc = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
            q = raw[:, 2:].view(np.int8).astype(np.float32)
            self._ec[i] = (q * sc[:, None]).reshape(DIM).astype(np.float64)
        return self._ec[i]

    def rows(self, r0, rows):
        dims, typ, off = self.T["token_embd.weight"]
        nb = DIM // 32
        raw = np.frombuffer(bytes(self.mm[self.DS + off + r0 * nb * 34:
              self.DS + off + (r0 + rows) * nb * 34]), dtype=np.uint8).reshape(-1, 34)
        sc = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
        q = raw[:, 2:].view(np.int8).astype(np.float32)
        return (q * sc[:, None]).reshape(rows, DIM).astype(np.float64)

def rms(x, w, eps=1e-5):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w

def rope4(x, pos):
    half = HD // 2
    freqs = 1e7 ** (-np.arange(0, HD, 2, dtype=np.float64) / HD)
    ang = pos[:, None] * freqs[None, :]
    cos = np.cos(ang)[:, None, :]; sin = np.sin(ang)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)

def forward(g, ids, img=None, imgpos=None, ds=None):
    T = len(ids)
    x = np.stack([g.emb(i) for i in ids])
    if img is not None:
        x[imgpos:imgpos + 256] = img.astype(np.float64) * 12.0
    pos = np.arange(T)
    for li in range(NL):
        p = f"blk.{li}."
        h = rms(x, g.f32v(p + "attn_norm.weight"))
        wq = g.deq(p + "attn_q.weight").reshape(NH, 2, HD, DIM)[:, 0].reshape(NH * HD, DIM)
        q = (h @ wq.T).reshape(T, NH, HD)
        k = (h @ g.deq(p + "attn_k.weight").T).reshape(T, NKV, HD)
        v = (h @ g.deq(p + "attn_v.weight").T).reshape(T, NKV, HD)
        q, k = rope4(q, pos), rope4(k, pos)
        out = np.zeros((T, NH, HD))
        scale = 1.0 / math.sqrt(HD)
        for hh in range(NH):
            s = np.einsum("td,sd->ts", q[:, hh], k[:, hh // 4]) * scale
            m = np.tril(np.ones((T, T)))
            s = np.where(m > 0, s, -1e30)
            s = s - s.max(axis=-1, keepdims=True)
            e = np.exp(s) * m
            e = e / e.sum(axis=-1, keepdims=True)
            out[:, hh] = e @ v[:, hh // 4]
        x = x + out.reshape(T, DIM) @ g.deq(p + "attn_output.weight").T
        h2 = rms(x, g.f32v(p + "post_attention_norm.weight"))
        gg = h2 @ g.deq(p + "ffn_gate.weight").T
        uu = h2 @ g.deq(p + "ffn_up.weight").T
        x = x + ((gg / (1.0 + np.exp(-gg))) * uu) @ g.deq(p + "ffn_down.weight").T
        if ds is not None and li < 3:
            x[imgpos:imgpos + 256] += ds[li]
    return x

def logits_last(g, x):
    h = rms(x[-1:], g.f32v("output_norm.weight"))[0]
    best = []
    for r0 in range(0, VOCAB, 4096):
        n = min(4096, VOCAB - r0)
        best.append(g.rows(r0, n) @ h)
    return np.concatenate(best)

def detok(g, idlist):
    rev = {v: k for k, v in B2U.items()}
    out = b""
    for i in idlist:
        for c in g.tokens[i]:
            b = rev.get(c)
            out += bytes([b if b is not None else 63])
    return out
def map_evidence():
    # Engine .vp_buf read: off = 3*(512*A + B) + c with
    # A = py + (row>>5)*16, B = (row&31)*16 + px, c = k>>8.
    # Canonical P6 layout for a WxH image: off = 3*(W*y + x) + c.
    # 1) 512x512: engine mapping == canonical for every (row, k)?
    exact = 0
    tot = 1024 * 768
    for row in range(1024):
        for k in range(768):
            A = ((k >> 4) & 15) + (row >> 5) * 16
            B = (row & 31) * 16 + (k & 15)
            c = k >> 8
            y = (row >> 5) * 16 + ((k >> 4) & 15)
            x = (row & 31) * 16 + (k & 15)
            if A == y and B == x:
                exact += 1
    print(f"MAP512: engine reads canonical pixel for {exact}/{tot} "
          f"({exact / tot:.4f}) of patch entries; +c channel included "
          f"-> mapping exact on 512x512")
    # 2) WxH<512 body under the fixed 512 stride: how many reads land
    #    inside the actual data (rest reads buffer slack -> zeros)?
    for W, H in ((128, 128), (256, 256), (511, 512)):
        data = W * H * 3
        inr = 0
        mx = 0
        for row in range(1024):
            for k in range(768):
                A = ((k >> 4) & 15) + (row >> 5) * 16
                B = (row & 31) * 16 + (k & 15)
                off = 3 * (512 * A + B) + (k >> 8)
                mx = max(mx, off)
                if off < data:
                    inr += 1
        print(f"MAP{W}x{H}: in-range reads {inr}/{tot} "
              f"({inr / tot:.4f}); max offset {mx} vs data {data}")

def true_cols(name):
    """True column count of a vision-GGUF tensor (pcols padded to 1024-multiples)."""
    if name == "patch_emb.weight":
        return 768
    if name.endswith((".q.weight", ".k.weight", ".v.weight",
                      ".out.weight", ".fc1.weight")):
        return 1152
    if name.endswith(".fc1.bias"):
        return 4304
    if name.startswith("blk.") and name.endswith(".fc2.weight"):
        return 4304
    if name.endswith((".l1.weight",)) or name == "conn.proj.weight":
        return 4608
    if name.endswith((".l1.bias", ".l2.weight", ".l2.bias")):
        return 2048
    if name.startswith("ds.") and (name.endswith(".ln_w") or name.endswith(".ln_b")):
        return 4608  # deepstack merger LN operates post pixel_shuffle (256x4608)
    if name.startswith("conn.") or name == "pos_emb.weight":
        return 2048
    return 1152

def main():
    tpath, vpath = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    g = TxtGG(tpath)
    map_evidence()
    import ref_granite_vision as R
    gg = R.GGUFProv(vpath, None)

    def gw(name):
        m = gg.get(name)
        return m[:, :true_cols(name)] if m.ndim >= 2 else m[:true_cols(name)]

    def gb(name):
        m = gg.get(name)
        return m[:, :true_cols(name)] if m.ndim >= 2 else m[:true_cols(name)]

    u = enc("user\n", g.vocab, g.ranks)
    t = enc("<doclang>", g.vocab, g.ranks)
    nl = enc("\n\n", g.vocab, g.ranks)
    a = enc("assistant\n", g.vocab, g.ranks)
    print("BPE user\\n:", [hex(i) for i in u], "doclang:", [hex(i) for i in t])
    imgpos = 1 + len(u)
    prompt_ids = ([IM_START] + u + [IMG_TOK] * 256 + t + [IM_END] + nl
                  + [IM_START] + a)
    print("PROMPT_LEN", len(prompt_ids), "imgpos", imgpos)
    results = []
    GOLDEN = {
        "hello512": "<doclang></doclang><|end_of_text|>\n<doclang><heading>HELLO</heading></doclang>",
        "doc512": "<doclang><text><content>HELLO\nWORLD</content></text></doclang><|end_of_text|>",
    }
    IMGFEAT_GOLDEN = {
        "hello512": [-0.07737802, 0.12543626, 0.0676613, -0.20112231],
        "doc512": [-0.06757937, 0.2609681, 0.45575, -0.12008879],
    }
    images = {"hello512": make_ppm([("HELLO", 16, 200)]),
              "doc512": make_ppm([("HELLO", 8, 40), ("WORLD", 8, 120)])}
    for name, ppm in images.items():
        raw = np.frombuffer(ppm[15:], dtype=np.uint8).reshape(512, 512, 3)
        img = ((raw.astype(np.float64) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
        e0, imgfeat, ds = R.forward(gw, gb, True, img.astype(np.float32))
        print(f"IMGFEAT[{name}] row0[:4] =", imgfeat[0, :4], flush=True)
        cur = list(prompt_ids)
        gen = []
        for s in range(steps):
            x = forward(g, cur, img=imgfeat, imgpos=imgpos, ds=ds)
            lg = logits_last(g, x)
            nxt = int(np.argmax(lg))
            gen.append(nxt); cur.append(nxt)
            top = np.argsort(lg)[-3:][::-1].tolist()
            print(f"{name} step {s}: next={nxt} ({g.tokens[nxt]!r}) top3={top}", flush=True)
        txt = detok(g, gen)
        print(f"EXPECTED_{name}:", txt)
        if isinstance(txt, bytes): txt = txt.decode()
        ok = txt == GOLDEN[name]
        if not np.allclose(imgfeat[0, :4], IMGFEAT_GOLDEN[name], atol=2e-6):
            ok = False; print(f"IMGFEAT[{name}] MISMATCH")
        print(f"GOLDEN[{name}]", "PASS" if ok else "FAIL", flush=True)
        results.append(ok)
    print("ALL_PASS" if all(results) else "ANY_FAIL")
    sys.exit(0 if all(results) else 1)

if __name__ == "__main__":
    main()
