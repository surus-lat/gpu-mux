#!/usr/bin/env python3
"""Convert Granite-Docling v2 vision tower (BF16 safetensors) to GGUF Q8_0.

Streaming per-tensor conversion (bounded RAM): safetensors mmap via header
offsets, BF16 rows dequantized to F32, quantized Q8_0 with the shared
gguf_compat quantizer, written with the shared GGUFWriter. Q8_0 rows are
zero-padded to a multiple of 32 columns (e.g. fc2 k=4304 -> 4352); the true
widths come from the granite_vision.* metadata.

Engine tensor names (arch granite_vision):
  patch_emb.weight/bias, pos_emb.weight, post_ln_w/b,
  blk.<i>.ln1_w/ln1_b, blk.<i>.q/k/v/out .weight/.bias, blk.<i>.ln2_w/ln2_b,
  blk.<i>.fc1/fc2 .weight/.bias,
  conn.ln_in_w/b, conn.proj.weight, conn.pos2d (computed 2D sinusoidal),
  conn.ln_mid_w/b, conn.fc2.weight, conn.ln_out_w/b,
  ds.<m>.ln_w/b, ds.<m>.l1.weight/.bias, ds.<m>.l2.weight/.bias

Matrix weights are stored Q8_0 with GGUF dims [in_padded, out]; norms,
biases and position embeddings are F32. The 2D sinusoidal connector
position embedding is a computed buffer in the original model (absent
from safetensors) and is baked here as an F32 tensor.
"""
import argparse
import json
import mmap
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from gguf_compat.converter import quantize_q8_0_rows  # noqa: E402
from gguf_compat.writer import GGUFWriter, GGUF_F32, GGUF_Q8_0, ALIGN  # noqa: E402

ARCH = "granite_vision"
VM = "model.vision_model"


def bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32)


class SF:
    """Minimal safetensors mmap reader (BF16 -> F32), header-offset based."""

    def __init__(self, path):
        self.f = open(path, "rb")
        hlen, = struct.unpack("<Q", self.f.read(8))
        self.header = json.loads(self.f.read(hlen))
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.base = 8 + hlen

    def shape(self, name):
        return tuple(self.header[name]["shape"])

    def get(self, name):
        info = self.header[name]
        s, e = info["data_offsets"]
        raw = self.mm[self.base + s:self.base + e]
        dt = info["dtype"]
        if dt == "BF16":
            arr = bf16_bytes_to_f32(raw)
        elif dt == "F32":
            arr = np.frombuffer(raw, dtype="<f4").copy()
        else:
            raise ValueError(f"unsupported dtype {dt} for {name}")
        return arr.reshape(info["shape"])


def build_2d_pos_embed(grid=16, embed_dim=2048, temperature=10000.0):
    """Replicates transformers GraniteDoclingPositionEmbedding.build."""
    pos_dim = embed_dim // 4
    omega = 1.0 / temperature ** (np.arange(pos_dim, dtype=np.float64) / pos_dim)
    gh, gw = np.meshgrid(np.arange(grid, dtype=np.float64),
                         np.arange(grid, dtype=np.float64), indexing="ij")
    eh = gh.flatten()[:, None] * omega[None, :]
    ew = gw.flatten()[:, None] * omega[None, :]
    emb = np.concatenate([np.sin(eh), np.cos(eh), np.sin(ew), np.cos(ew)], axis=1)
    emb = np.roll(emb, embed_dim // 2, axis=-1)
    return emb.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="model.safetensors path")
    ap.add_argument("dst", help="output .gguf path")
    args = ap.parse_args()
    sf = SF(args.src)

    plan = []  # (engine_name, kind, hf_name) kind: q8_mat|f32_vec

    def mat(name, hf):
        plan.append((name, "q8_mat", hf))

    def vec(name, hf):
        plan.append((name, "f32_vec", hf))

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
    vec("conn.pos2d", None)  # computed
    vec("conn.ln_mid_w", f"{VM}.connector.ln_mid.weight")
    vec("conn.ln_mid_b", f"{VM}.connector.ln_mid.bias")
    mat("conn.fc2.weight", f"{VM}.connector.mlp_fc2.weight")
    vec("conn.ln_out_w", f"{VM}.connector.ln_out.weight")
    vec("conn.ln_out_b", f"{VM}.connector.ln_out.bias")
    for m in range(3):
        d = f"{VM}.connector.coarse.deepstack_mergers.{m}"
        vec(f"ds.{m}.ln_w", f"{d}.layer_norm.weight")
        vec(f"ds.{m}.ln_b", f"{d}.layer_norm.bias")
        mat(f"ds.{m}.l1.weight", f"{d}.linear_1.weight")
        vec(f"ds.{m}.l1.bias", f"{d}.linear_1.bias")
        mat(f"ds.{m}.l2.weight", f"{d}.linear_2.weight")
        vec(f"ds.{m}.l2.bias", f"{d}.linear_2.bias")

    def rows_cols(kind, hf):
        if hf is None:
            return (256, 2048)
        s = sf.shape(hf)
        if kind == "q8_mat":
            if len(s) == 4:  # conv [out,3,16,16] -> [out, 768]
                return (s[0], s[1] * s[2] * s[3])
            return tuple(s)
        return tuple(s)

    sizes = []
    for name, kind, hf in plan:
        shp = rows_cols(kind, hf)
        if kind == "q8_mat":
            pcols = ((shp[1] + 1023) // 1024) * 1024
            nbytes = shp[0] * (pcols // 32) * 34
        else:
            nbytes = int(np.prod(shp)) * 4
        sizes.append((shp, nbytes))

    offsets = []
    off = 0
    for shp, nbytes in sizes:
        offsets.append(off)
        off += nbytes + ((-nbytes) % ALIGN)

    meta = {
        f"{ARCH}.block_count": (4, 27),
        f"{ARCH}.embedding_length": (4, 1152),
        f"{ARCH}.attention.head_count": (4, 16),
        f"{ARCH}.attention.head_count_kv": (4, 16),
        f"{ARCH}.attention.key_length": (4, 72),
        f"{ARCH}.feed_forward_length": (4, 4304),
        f"{ARCH}.layer_norm_eps": (6, 1e-6),
        f"{ARCH}.image_size": (4, 512),
        f"{ARCH}.patch_size": (4, 16),
        f"{ARCH}.scale_factor": (4, 2),
        f"{ARCH}.out_hidden_size": (4, 2048),
        f"{ARCH}.deepstack_idx_0": (4, 8),
        f"{ARCH}.deepstack_idx_1": (4, 16),
        f"{ARCH}.deepstack_idx_2": (4, 24),
        "general.architecture": (8, ARCH),
        "general.quantization_version": (4, 2),
    }

    out = pathlib.Path(args.dst)
    out.parent.mkdir(parents=True, exist_ok=True)
    with GGUFWriter(out) as w:
        w.write_header(len(plan), meta)
        for (name, kind, hf), (shp, nbytes), o in zip(plan, sizes, offsets):
            if kind == "q8_mat":
                pcols = ((shp[1] + 1023) // 1024) * 1024
                w.tensor_info(name, [pcols, shp[0]], GGUF_Q8_0, o)
            else:
                w.tensor_info(name, list(shp)[::-1], GGUF_F32, o)
        w.align()
        for (name, kind, hf), (shp, nbytes) in zip(plan, sizes):
            if hf is None:
                data = build_2d_pos_embed().astype(np.float32).tobytes()
            elif kind == "q8_mat":
                m = sf.get(hf)
                if m.ndim == 4:
                    m = m.reshape(m.shape[0], -1)
                m = np.ascontiguousarray(m, dtype=np.float32)
                pcols = ((m.shape[1] + 1023) // 1024) * 1024
                if pcols != m.shape[1]:  # Q8_0 block pad (e.g. 4304 -> 4352)
                    m = np.pad(m, ((0, 0), (0, pcols - m.shape[1])))
                data = quantize_q8_0_rows(m)
            else:
                data = sf.get(hf).astype(np.float32).tobytes()
            assert len(data) == nbytes, (name, len(data), nbytes)
            w.write_tensor_data(data)
    print(f"WROTE {out} tensors={len(plan)} bytes={out.stat().st_size}")


if __name__ == "__main__":
    main()
