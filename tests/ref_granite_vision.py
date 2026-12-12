#!/usr/bin/env python3
"""Numpy reference forward for the Granite-Docling vision tower.

Runs the IDENTICAL forward twice: once from the original BF16 safetensors
(mmap) and once from the converted Q8_0 GGUF (dequantized on the fly),
then compares final image features and the three DeepStack features.
Semantics replicate transformers modeling_granite_docling (2026):
patch conv16 + learned pos emb, pre-norm encoder (LN-eps1e-6, biased
MHSA scale 1/sqrt(72), GELU-tanh MLP), post LN, coarse connector
(ln_in -> pixel_shuffle(2) -> projection -> +2D sinusoidal pos ->
gelu(ln_mid) -> fc2 -> ln_out), DeepStack mergers tapped at vision
layers 8/16/24 (LN -> linear1 -> GELU-erf -> linear2 on shuffled taps).
"""
import json
import math
import mmap
import pathlib
import struct
import sys

import numpy as np

VM = "model.vision_model"
EPS = 1e-6


def bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32)


class SFDirect:
    def __init__(self, path):
        self.f = open(path, "rb")
        hlen, = struct.unpack("<Q", self.f.read(8))
        self.header = json.loads(self.f.read(hlen))
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.base = 8 + hlen
        self.map = {}
        self._build_map()

    def _build_map(self):
        self.map = dict(CANDIDATES)

    def get(self, engine_name):
        hf = self.map[engine_name]
        info = self.header[hf]
        s, e = info["data_offsets"]
        raw = self.mm[self.base + s:self.base + e]
        arr = bf16_bytes_to_f32(raw).reshape(info["shape"])
        return arr


# engine name -> hf name (mirrors convert_granite_vision plan)
def _build_candidates():
    c = {}

    def mat(name, hf):
        c[name] = hf

    def vec(name, hf):
        c[name] = hf

    mat("patch_emb.weight", f"{VM}.embeddings.patch_embedding.weight")
    vec("patch_emb.bias", f"{VM}.embeddings.patch_embedding.bias")
    vec("pos_emb.weight", f"{VM}.embeddings.position_embedding.weight")
    vec("post_ln_w", f"{VM}.post_layernorm.weight")
    vec("post_ln_b", f"{VM}.post_layernorm.bias")
    for i in range(27):
        b = f"{VM}.encoder.layers.{i}"
        vec(f"blk.{i}.ln1_w", f"{b}.layer_norm1.weight")
        vec(f"blk.{i}.ln1_b", f"{b}.layer_norm1.bias")
        for p in ("q", "k", "v", "out"):
            mat(f"blk.{i}.{p}.weight", f"{b}.self_attn.{p}_proj.weight")
            vec(f"blk.{i}.{p}.bias", f"{b}.self_attn.{p}_proj.bias")
        vec(f"blk.{i}.ln2_w", f"{b}.layer_norm2.weight")
        vec(f"blk.{i}.ln2_b", f"{b}.layer_norm2.bias")
        mat(f"blk.{i}.fc1.weight", f"{b}.mlp.fc1.weight")
        vec(f"blk.{i}.fc1.bias", f"{b}.mlp.fc1.bias")
        mat(f"blk.{i}.fc2.weight", f"{b}.mlp.fc2.weight")
        vec(f"blk.{i}.fc2.bias", f"{b}.mlp.fc2.bias")
    vec("conn.ln_in_w", f"{VM}.connector.ln_in.weight")
    vec("conn.ln_in_b", f"{VM}.connector.ln_in.bias")
    mat("conn.proj.weight", f"{VM}.connector.coarse.projection.weight")
    vec("conn.ln_mid_w", f"{VM}.connector.ln_mid.weight")
    vec("conn.ln_mid_b", f"{VM}.connector.ln_mid.bias")
    mat("conn.fc2.weight", f"{VM}.connector.mlp_fc2.weight")
    vec("conn.ln_out_w", f"{VM}.connector.ln_out.weight")
    vec("conn.ln_out_b", f"{VM}.connector.ln_out.bias")
    for mm in range(3):
        d = f"{VM}.connector.coarse.deepstack_mergers.{mm}"
        vec(f"ds.{mm}.ln_w", f"{d}.layer_norm.weight")
        vec(f"ds.{mm}.ln_b", f"{d}.layer_norm.bias")
        mat(f"ds.{mm}.l1.weight", f"{d}.linear_1.weight")
        vec(f"ds.{mm}.l1.bias", f"{d}.linear_1.bias")
        mat(f"ds.{mm}.l2.weight", f"{d}.linear_2.weight")
        vec(f"ds.{mm}.l2.bias", f"{d}.linear_2.bias")
    return c


CANDIDATES = _build_candidates()

# true (rows, cols) per engine matrix, for slicing GGUF Q8_0 padding
TRUE_SHAPE = {}
for _n, _hf in CANDIDATES.items():
    if _n.endswith(".weight") and _n not in ("pos_emb.weight",):
        TRUE_SHAPE[_n] = None  # filled from direct provider lazily


class GGUFProv:
    def __init__(self, path, direct):
        self.direct = direct
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        mv = memoryview(self.mm)
        magic, ver, nt, nkv = struct.unpack_from("<IIQQ", mv, 0)
        assert magic == 0x46554747 and ver == 3, (hex(magic), ver)
        pos = 24

        def rd_str(p):
            (ln,) = struct.unpack_from("<Q", mv, p)
            p += 8
            return mv[p:p + ln].tobytes().decode(), p + ln

        for _ in range(nkv):
            _, pos = rd_str(pos)
            (ty,) = struct.unpack_from("<I", mv, pos)
            pos += 4
            if ty == 4:
                pos += 4
            elif ty == 5:
                pos += 4
            elif ty == 6:
                pos += 4
            elif ty == 7:
                pos += 1
            elif ty == 8:
                _, pos = rd_str(pos)
            elif ty == 9:
                et, cnt = struct.unpack_from("<IQ", mv, pos)
                pos += 16
                if et == 8:
                    for _i in range(cnt):
                        _, pos = rd_str(pos)
                elif et == 5:
                    pos += 4 * cnt
                elif et == 4:
                    pos += 4 * cnt
                elif et == 6:
                    pos += 4 * cnt
                else:
                    raise ValueError(f"kv array etype {et}")
            else:
                raise ValueError(f"kv type {ty}")
        self.tensors = {}
        for _ in range(nt):
            name, pos = rd_str(pos)
            (nd,) = struct.unpack_from("<I", mv, pos)
            pos += 4
            dims = struct.unpack_from("<%dQ" % nd, mv, pos)
            pos += 8 * nd
            ty, off = struct.unpack_from("<IQ", mv, pos)
            pos += 12
            self.tensors[name] = (dims, ty, off)
        self.data_start = (pos + 31) & ~31

    def get(self, name):
        dims, ty, off = self.tensors[name]
        start = self.data_start + off
        if ty == 0:  # F32
            n = int(np.prod(dims))
            arr = np.frombuffer(self.mm, dtype="<f4", count=n, offset=start).copy()
            return arr.reshape(dims[::-1]) if len(dims) > 1 else arr.reshape(dims)
        assert ty == 8, (name, ty)  # Q8_0
        pcols, rows = dims[0], dims[1]
        nb = pcols // 32
        raw = np.frombuffer(self.mm, dtype=np.uint8,
                            count=rows * nb * 34, offset=start).reshape(rows, nb, 34)
        scale = np.frombuffer(raw[:, :, :2].copy().tobytes(), dtype="<f2").reshape(rows, nb)
        q = raw[:, :, 2:].copy().view(np.int8).astype(np.float32)
        m = (q * scale[:, :, None]).reshape(rows, pcols)
        return m


def build_2d_pos_embed(grid=16, embed_dim=2048, temperature=10000.0):
    pos_dim = embed_dim // 4
    omega = 1.0 / temperature ** (np.arange(pos_dim, dtype=np.float64) / pos_dim)
    gh, gw = np.meshgrid(np.arange(grid, dtype=np.float64),
                         np.arange(grid, dtype=np.float64), indexing="ij")
    eh = gh.flatten()[:, None] * omega[None, :]
    ew = gw.flatten()[:, None] * omega[None, :]
    emb = np.concatenate([np.sin(eh), np.cos(eh), np.sin(ew), np.cos(ew)], axis=1)
    return np.roll(emb, embed_dim // 2, axis=-1).astype(np.float32)


def layernorm(x, w, b):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + EPS) * w + b


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def gelu_erf(x):
    from math import erf as _erf
    v_erf = np.vectorize(_erf, otypes=[np.float32])
    return (0.5 * x * (1.0 + v_erf(x / math.sqrt(2.0)))).astype(np.float32)


def pixel_shuffle(x):
    # x: (1024, 1152) -> (256, 4608); replicates transformers ops exactly
    b, seq, d = 1, x.shape[0], x.shape[1]
    h = w = int(seq ** 0.5)
    sf = 2
    x = x.reshape(b, h, w, d)
    x = x.reshape(b, h, int(w / sf), d * sf)
    x = x.transpose(0, 2, 1, 3)
    x = x.reshape(b, int(w / sf), int(h / sf), d * (sf ** 2))
    x = x.transpose(0, 2, 1, 3)
    return x.reshape(int(seq / (sf ** 2)), d * (sf ** 2))


def forward(prov_w, prov_b, is_gguf, image):
    # patchify: (3,512,512) -> (1024, 768) with (c, ky, kx) C-order
    img = image.reshape(3, 32, 16, 32, 16).transpose(1, 3, 0, 2, 4).reshape(1024, 768)
    W = prov_w("patch_emb.weight")
    if W.ndim == 4:
        W = W.reshape(W.shape[0], -1)
    x = img @ W.T + prov_b("patch_emb.bias")
    x = x + prov_b("pos_emb.weight")
    embed0 = x.copy()
    taps = []
    for i in range(27):
        hn = layernorm(x, prov_b(f"blk.{i}.ln1_w"), prov_b(f"blk.{i}.ln1_b"))
        q = (hn @ prov_w(f"blk.{i}.q.weight").T + prov_b(f"blk.{i}.q.bias")).reshape(1024, 16, 72).transpose(1, 0, 2)
        k = (hn @ prov_w(f"blk.{i}.k.weight").T + prov_b(f"blk.{i}.k.bias")).reshape(1024, 16, 72).transpose(1, 0, 2)
        v = (hn @ prov_w(f"blk.{i}.v.weight").T + prov_b(f"blk.{i}.v.bias")).reshape(1024, 16, 72).transpose(1, 0, 2)
        sc = (q @ k.transpose(0, 2, 1)) * (72 ** -0.5)
        sc = sc - sc.max(axis=-1, keepdims=True)
        e = np.exp(sc)
        attn = e / e.sum(axis=-1, keepdims=True)
        o = (attn @ v).transpose(1, 0, 2).reshape(1024, 1152)
        x = x + o @ prov_w(f"blk.{i}.out.weight").T + prov_b(f"blk.{i}.out.bias")
        hn2 = layernorm(x, prov_b(f"blk.{i}.ln2_w"), prov_b(f"blk.{i}.ln2_b"))
        h = gelu_tanh(hn2 @ prov_w(f"blk.{i}.fc1.weight").T + prov_b(f"blk.{i}.fc1.bias"))
        x = x + h @ prov_w(f"blk.{i}.fc2.weight").T + prov_b(f"blk.{i}.fc2.bias")
        if i in (8, 16, 24):
            taps.append(x.copy())
    final = layernorm(x, prov_b("post_ln_w"), prov_b("post_ln_b"))
    # connector main path
    hs = layernorm(final, prov_b("conn.ln_in_w"), prov_b("conn.ln_in_b"))
    hs = pixel_shuffle(hs)
    hs = hs @ prov_w("conn.proj.weight").T
    if is_gguf:
        hs = hs + prov_b("conn.pos2d")
    else:
        hs = hs + build_2d_pos_embed()
    hs = gelu_erf(layernorm(hs, prov_b("conn.ln_mid_w"), prov_b("conn.ln_mid_b")))
    hs = hs @ prov_w("conn.fc2.weight").T
    image_features = layernorm(hs, prov_b("conn.ln_out_w"), prov_b("conn.ln_out_b"))
    # deepstack mergers
    ds = []
    for m in range(3):
        t = pixel_shuffle(taps[m])
        t = layernorm(t, prov_b(f"ds.{m}.ln_w"), prov_b(f"ds.{m}.ln_b"))
        t = gelu_erf(t @ prov_w(f"ds.{m}.l1.weight").T + prov_b(f"ds.{m}.l1.bias"))
        t = t @ prov_w(f"ds.{m}.l2.weight").T + prov_b(f"ds.{m}.l2.bias")
        ds.append(t)
    return embed0, image_features, ds


def report(tag, a, b):
    err = np.abs(a - b)
    rel = err.max() / (np.abs(a).max() + 1e-9)
    print(f"{tag}: maxabs={err.max():.6f} meanabs={err.mean():.6f} rel_to_max={rel:.6f} "
          f"direct_max={np.abs(a).max():.4f}", flush=True)


def main():
    sf_path = sys.argv[1]
    gguf_path = sys.argv[2]
    rng = np.random.default_rng(0)
    image = (rng.standard_normal((3, 512, 512)) * 0.5).astype(np.float32)

    direct = SFDirect(sf_path)

    def dw(name):
        return direct.get(name)

    def db(name):
        return direct.get(name)

    print("forward direct (safetensors BF16)...", flush=True)
    e0, img0, ds0 = forward(dw, db, False, image)
    print("direct done; image_features[0,:4]=", img0[0, :4], flush=True)

    gg = GGUFProv(gguf_path, direct)

    def gw(name):
        m = gg.get(name)
        # slice Q8_0 padding to true cols from direct shape
        dm = direct.get(name)
        if dm.ndim == 4:
            dm = dm.reshape(dm.shape[0], -1)
        if m.shape != dm.shape:
            m = m[:, :dm.shape[1]]
        return m

    def gb(name):
        return gg.get(name)

    print("forward gguf (Q8_0 dequant)...", flush=True)
    e1, img1, ds1 = forward(gw, gb, True, image)
    print("gguf done; image_features[0,:4]=", img1[0, :4], flush=True)

    print("=== direct(BF16) vs converted(Q8_0) ===")
    report("patch_embed_out", e0, e1)
    report("image_features", img0, img1)
    for m in range(3):
        report(f"deepstack[{m}]", ds0[m], ds1[m])
    print("DONE")


if __name__ == "__main__":
    main()
