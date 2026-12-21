#!/usr/bin/env python3
"""Convert Granite-Docling v2 2B text decoder (safetensors BF16) to GGUF Q8_0
in the tensor naming/layout the bare-metal engine expects (qwen-style names).

Folds Granite multipliers into weights at conversion time:
- embedding_multiplier (12)      -> token_embd rows
- residual_multiplier (0.22)     -> o_proj and down_proj rows
- attention_multiplier (1/128)   -> q_proj rows scaled by 1/sqrt(128)
  (engine computes scale=1/sqrt(hdim) itself, so q' = q * (1/128)*sqrt(128))
WQ tensor is zero-padded to 2*qwidth rows (engine attn_q.weight layout is
Q+gate fused; the gate half stays zero and the plain-attention engine path
ignores it). lm_head omitted: tied embeddings, engine falls back to embed.

Streaming: safetensors mmap via header offsets, per-tensor / per-row-chunk
quantization. Peak RAM well under 1 GB.
"""
import json
import os
import mmap
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_k import quantize_q4k_rows

QUANT = sys.argv[1] if len(sys.argv) > 1 else "q8"
assert QUANT in ("q8", "q4k"), QUANT

SRC_DIR = Path.home() / "models/granite-docling"
OUT = Path(os.environ.get("GPUMUX_BUILD", str(Path.home() / "gpu-mux/00-engine/baremetal/build")))
OUT = OUT / ("Granite-Docling-text-" + ("q4_k" if QUANT == "q4k" else "q8_0") + ".gguf")

DIM, FF, NL, NH, NKV, HDIM, VOCAB = 2048, 8192, 24, 16, 4, 128, 133800
EMB_MUL = 12.0
RES_MUL = 0.22
Q_FOLD = 1.0 / 128.0 * (128.0 ** 0.5)  # attention_multiplier * sqrt(hdim)

GGUF_F32, QTYPE, GGUF_Q4K = 0, 8, 12
QTYPE = GGUF_Q4K if QUANT == "q4k" else GGUF_Q8
FILE_TYPE = 14 if QUANT == "q4k" else 7
ALIGN = 32


def quantize_rows(mat_f32: np.ndarray) -> bytes:
    if QUANT == "q4k":
        return quantize_q4k_rows(np.ascontiguousarray(mat_f32))
    return quantize_q8_0_rows(mat_f32)


def bf16_to_f32(raw: bytes) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32)


def quantize_q8_0_rows(mat_f32: np.ndarray) -> bytes:
    """mat_f32: (rows, k) with k % 32 == 0 -> GGUF Q8_0 bytes (block=32)."""
    rows, k = mat_f32.shape
    blocks = mat_f32.reshape(-1, 32)
    scale = np.max(np.abs(blocks), axis=1) / 127.0
    scale = np.where(scale == 0, 1.0, scale)
    q = np.round(blocks / scale[:, None]).clip(-127, 127).astype(np.int8)
    scale_f16 = scale.astype(np.float16)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scale_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


class GGUFWriter:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.tensors = []  # (name, dims_ne, type, offset)
        self.data_off = 0
        self.kv = []

    def put_str(self, s: str):
        b = s.encode("utf-8")
        self.f.write(struct.pack("<Q", len(b)) + b)

    def write_header(self, n_tensors, n_kv, kv_writer):
        self.f.write(struct.pack("<IIQQ", 0x46554747, 3, n_tensors, n_kv))
        kv_writer(self)

    def tensor_info(self, name, dims, ttype, offset):
        self.put_str(name)
        self.f.write(struct.pack("<I", len(dims)))
        for d in dims:
            self.f.write(struct.pack("<Q", d))
        self.f.write(struct.pack("<IQ", ttype, offset))

    def align(self):
        pad = (-self.f.tell()) % ALIGN
        if pad:
            self.f.write(b"\x00" * pad)


def main():
    # ---- tokenizer metadata ----
    tok = json.loads((SRC_DIR / "tokenizer.json").read_text())
    vocab = tok["model"]["vocab"]
    tokens = [None] * VOCAB
    for t, i in vocab.items():
        tokens[i] = t
    types = [1] * VOCAB
    for a in tok.get("added_tokens", []):
        tokens[a["id"]] = a["content"]
        types[a["id"]] = 3 if a.get("special") else 4
    # Engine chat template specials: alias unused FIM tokens (embeddings kept).
    tokens[100258] = "<|im_start|>"
    tokens[100260] = "<|im_end|>"
    types[100258] = types[100260] = 3
    assert all(t is not None for t in tokens), "vocab holes"
    merges = [" ".join(pair) for pair in tok["model"]["merges"]]
    print(f"tokens={len(tokens)} merges={len(merges)}")

    # ---- safetensors mmap ----
    sf = open(SRC_DIR / "model.safetensors", "rb")
    hlen, = struct.unpack("<Q", sf.read(8))
    header = json.loads(sf.read(hlen))
    mm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
    base = 8 + hlen

    def tensor_bytes(name, rows=None):
        info = header[name]
        s, e = info["data_offsets"]
        raw = mm[base + s: base + e]
        if rows is not None:
            # first `rows` rows of a 2D tensor (row = last-dim elems)
            n = info["shape"][-1]
            row_bytes = n * 2
            return raw[: rows * row_bytes]
        return raw

    def f32_tensor(name):
        return bf16_to_f32(tensor_bytes(name))

    # ---- tensor plan: (gguf_name, ne_dims, type, producer) ----
    plan = []
    plan.append(("output_norm.weight", [DIM], GGUF_F32,
                 lambda: f32_tensor("model.text_model.norm.weight").tobytes()))
    plan.append(("token_embd.weight", [DIM, VOCAB], QTYPE, "embed"))

    def add(name, dims, ttype, spec):
        plan.append((name, dims, ttype, spec))

    for i in range(NL):
        p = f"model.text_model.layers.{i}"
        g = f"blk.{i}"
        add(f"{g}.attn_norm.weight", [DIM], GGUF_F32,
            (lambda p=p: f32_tensor(p + ".input_layernorm.weight").tobytes()))
        add(f"{g}.attn_q.weight", [DIM, 2 * DIM], QTYPE,
            (lambda p=p: ("q", p + ".self_attn.q_proj.weight")))
        add(f"{g}.attn_k.weight", [DIM, NKV * HDIM], QTYPE,
            (lambda p=p: ("plain", p + ".self_attn.k_proj.weight")))
        add(f"{g}.attn_v.weight", [DIM, NKV * HDIM], QTYPE,
            (lambda p=p: ("plain", p + ".self_attn.v_proj.weight")))
        add(f"{g}.attn_output.weight", [DIM, DIM], QTYPE,
            (lambda p=p: ("res", p + ".self_attn.o_proj.weight")))
        add(f"{g}.post_attention_norm.weight", [DIM], GGUF_F32,
            (lambda p=p: f32_tensor(p + ".post_attention_layernorm.weight").tobytes()))
        add(f"{g}.ffn_gate.weight", [DIM, FF], QTYPE,
            (lambda p=p: ("plain", p + ".mlp.gate_proj.weight")))
        add(f"{g}.ffn_up.weight", [DIM, FF], QTYPE,
            (lambda p=p: ("plain", p + ".mlp.up_proj.weight")))
        add(f"{g}.ffn_down.weight", [FF, DIM], QTYPE,
            (lambda p=p: ("res", p + ".mlp.down_proj.weight")))

    def produce(spec):
        if spec == "embed":
            out = bytearray()
            info = header["model.text_model.embed_tokens.weight"]
            s0, _ = info["data_offsets"]
            for r0 in range(0, VOCAB, 8192):
                rows = min(8192, VOCAB - r0)
                off = base + s0 + r0 * DIM * 2
                raw = bytes(mm[off: off + rows * DIM * 2])
                mat = bf16_to_f32(raw).reshape(rows, DIM) * EMB_MUL
                out += quantize_rows(mat)
            return bytes(out)
        result = spec()  # lambda -> bytes (norms) or (kind, hf_name) tuple
        if isinstance(result, bytes):
            return result
        kind, name = result
        mat = bf16_to_f32(tensor_bytes(name))
        _, k = header[name]["shape"]
        mat = mat.reshape(-1, k)
        if kind == "q":
            mat = mat * Q_FOLD
            # Engine sqkv layout is per-head interleaved [Q_h | gate_h]:
            # pad each head block with zero rows instead of one tail block.
            heads = NH
            hd = mat.shape[0] // heads
            blocks = mat.reshape(heads, 1, hd, mat.shape[1])
            zeros = np.zeros((heads, 1, hd, mat.shape[1]), dtype=np.float32)
            mat = np.concatenate([blocks, zeros], axis=1).reshape(heads * 2 * hd, mat.shape[1])
        elif kind == "res":
            mat = mat * RES_MUL
        return quantize_rows(mat)

    # ---- write GGUF ----
    def kv(w: GGUFWriter):
        def u32(v): w.f.write(struct.pack("<I", v))
        def u64(v): w.f.write(struct.pack("<Q", v))
        def f32(v): w.f.write(struct.pack("<f", v))
        def boolean(v): w.f.write(struct.pack("<?", v))
        def string(v): w.put_str(v)
        def key(k, t): w.put_str(k); u32(t)
        S, U, F, B, A = 8, 4, 6, 7, 9
        key("general.architecture", S); string("granite")
        key("general.name", S); string("Granite-Docling-v2-2B-text-" + ("q4_k" if QUANT == "q4k" else "q8_0"))
        key("general.alignment", U); u32(ALIGN)
        key("general.file_type", U); u32(FILE_TYPE)
        key("granite.block_count", U); u32(NL)
        key("granite.embedding_length", U); u32(DIM)
        key("granite.feed_forward_length", U); u32(FF)
        key("granite.attention.head_count", U); u32(NH)
        key("granite.attention.head_count_kv", U); u32(NKV)
        key("granite.attention.key_length", U); u32(HDIM)
        key("granite.rope.dimension_count", U); u32(HDIM)
        key("granite.rope.freq_base", F); f32(1e7)
        key("granite.attention.layer_norm_rms_epsilon", F); f32(1e-5)
        key("granite.full_attention_interval", U); u32(1)
        key("granite.ssm.state_size", U); u32(128)
        key("granite.ssm.conv_kernel", U); u32(4)
        key("granite.ssm.group_count", U); u32(16)
        key("granite.ssm.time_step_rank", U); u32(32)
        key("granite.expert_count", U); u32(0)
        key("granite.expert_used_count", U); u32(0)
        key("granite.expert_weights_scale", F); f32(1.0)
        key("tokenizer.ggml.model", S); string("gpt2")
        key("tokenizer.ggml.bos_token_id", U); u32(100257)
        key("tokenizer.ggml.eos_token_id", U); u32(100257)
        key("tokenizer.ggml.padding_token_id", U); u32(100256)
        key("tokenizer.ggml.add_bos_token", B); boolean(False)
        key("tokenizer.ggml.add_eos_token", B); boolean(False)
        key("tokenizer.ggml.tokens", A); u32(S); u64(len(tokens))
        for t in tokens: w.put_str(t)
        key("tokenizer.ggml.merges", A); u32(S); u64(len(merges))
        for m in merges: w.put_str(m)
        key("tokenizer.ggml.token_type", A); u32(5); u64(len(types))
        w.f.write(np.array(types, dtype="<i4").tobytes())

    n_kv = 30
    OUT.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(OUT)
    w.write_header(len(plan), n_kv, kv)
    # tensor infos (offsets known only after sizes; stream blobs to temp first)
    tmp_path = Path("/tmp/granite_blobs.bin")
    sizes = []
    with open(tmp_path, "wb") as tmp:
        for name, dims, ttype, spec in plan:
            data = produce(spec)
            sizes.append(len(data))
            tmp.write(data)
            del data
            print(f"  {name}: {sizes[-1]} bytes")
    info_bytes = 0
    for name, dims, ttype, spec in plan:
        info_bytes += 8 + len(name.encode()) + 4 + 8 * len(dims) + 4 + 8
    off = 0
    for (name, dims, ttype, spec), size in zip(plan, sizes):
        w.tensor_info(name, dims, ttype, off)
        off += size + (-size) % ALIGN
    w.align()
    with open(tmp_path, "rb") as tmp:
        for size in sizes:
            remaining = size
            while remaining:
                chunk = tmp.read(min(1 << 22, remaining))
                w.f.write(chunk)
                remaining -= len(chunk)
            pad = (-size) % ALIGN
            if pad:
                w.f.write(b"\x00" * pad)
    w.f.close()
    tmp_path.unlink(missing_ok=True)
    print("WROTE", OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
