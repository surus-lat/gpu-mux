#!/usr/bin/env python3
"""Convert Cohere Transcribe 2.0 (cohere_asr_v2, safetensors BF16) to GGUF Q8_0
for the bare-metal engine. Streaming per-tensor (mmap), peak RAM < 1 GB.

Conversions/folds:
- Conv depthwise layers: BatchNorm1d folded into depthwise weight+bias
  (scale = gamma/sqrt(var+1e-5), bias' = (b-mean)*scale + beta).
- preprocessor.featurizer.fb/window embedded as mel_fb / mel_window (F32).
- aux_ctc alignment head skipped (timestamps are a later slice).
- Tokenizer: full vocab + merges + types (BPE, byte_fallback).

GGUF layout conventions (engine): 2D weights Q8_0 rows [out][in];
depthwise conv stored F32 dims [9,1280] (tap fastest, channel-major rows);
subsampler convs F32 dims [3,3,1,256]; norms/biases F32.
"""
import json
import os
import mmap
import struct
import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path.home() / "models/cohere-transcribe-2.0"
OUT = Path(os.environ.get("GPUMUX_BUILD", str(Path.home() / "gpu-mux/00-engine/baremetal/build")))
OUT = OUT / ("CohereTranscribe2-" + ("q4_k" if QUANT == "q4k" else "q8_0") + ".gguf")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_k import quantize_q4k_rows

QUANT = sys.argv[3] if len(sys.argv) > 3 else "q8"
assert QUANT in ("q8", "q4k"), QUANT

GGUF_F32, GGUF_Q8, GGUF_Q4K = 0, 8, 12
QTYPE = GGUF_Q4K if QUANT == "q4k" else GGUF_Q8
ALIGN = 32
BN_EPS = 1e-5


def quantize_rows(mat_f32):
    if QUANT == "q4k":
        return quantize_q4k_rows(np.ascontiguousarray(mat_f32))
    return quantize_q8_0_rows(mat_f32)


def bf16_to_f32(raw: bytes) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).copy()


def quantize_q8_0_rows(mat_f32: np.ndarray) -> bytes:
    rows, k = mat_f32.shape
    assert k % 32 == 0, mat_f32.shape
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
        self.tensors = []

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
    src_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC_DIR
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT

    # ---- tokenizer ----
    tok = json.loads((src_dir / "tokenizer.json").read_text())
    vocab = tok["model"]["vocab"]
    VOCAB = len(vocab)
    tokens = [None] * VOCAB
    for t, i in vocab.items():
        tokens[i] = t
    types = [1] * VOCAB
    for a in tok.get("added_tokens", []):
        tokens[a["id"]] = a["content"]
        types[a["id"]] = 3 if a.get("special") else 4
    assert all(t is not None for t in tokens), "vocab holes"
    merges = [" ".join(pair) for pair in tok["model"].get("merges", [])]
    special = {a["content"]: a["id"] for a in tok.get("added_tokens", [])}
    print(f"vocab={VOCAB} merges={len(merges)}")

    # ---- safetensors mmap ----
    sf = open(src_dir / "model.safetensors", "rb")
    hlen, = struct.unpack("<Q", sf.read(8))
    header = json.loads(sf.read(hlen))
    mm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
    base = 8 + hlen

    def f32(name):
        info = header[name]
        s, e = info["data_offsets"]
        return bf16_to_f32(mm[base + s: base + e]).reshape(info["shape"])

    def raw(name):
        info = header[name]
        s, e = info["data_offsets"]
        return mm[base + s: base + e]

    # ---- plan: ordered list of (gguf_name, dims, type, producer) ----
    # producer(w) writes payload bytes for that tensor.
    plan = []

    def add_q8(name, src):
        plan.append((name, ("q8", src)))

    def add_f32(name, src, dims=None, transform=None):
        plan.append((name, ("f32", src, dims, transform)))

    # mel frontend (precomputed in checkpoint)
    add_f32("mel_fb", "preprocessor.featurizer.fb", dims=[257, 128])
    plan.append(("fft_tw", ("twiddles", None)))
    add_f32("mel_window", "preprocessor.featurizer.window", dims=[400])

    # subsampler (pre_encode)
    add_f32("subsample.conv0.weight", "encoder.pre_encode.conv.0.weight", dims=[3, 3, 256])
    add_f32("subsample.conv0.bias", "encoder.pre_encode.conv.0.bias")
    add_f32("subsample.dw1.weight", "encoder.pre_encode.conv.2.weight", dims=[3, 3, 256])
    add_f32("subsample.dw1.bias", "encoder.pre_encode.conv.2.bias")
    add_q8("subsample.pw1.weight", "encoder.pre_encode.conv.3.weight")
    add_f32("subsample.pw1.bias", "encoder.pre_encode.conv.3.bias")
    add_f32("subsample.dw2.weight", "encoder.pre_encode.conv.5.weight", dims=[3, 3, 256])
    add_f32("subsample.dw2.bias", "encoder.pre_encode.conv.5.bias")
    add_q8("subsample.pw2.weight", "encoder.pre_encode.conv.6.weight")
    add_f32("subsample.pw2.bias", "encoder.pre_encode.conv.6.bias")
    add_q8("subsample.out.weight", "encoder.pre_encode.out.weight")
    add_f32("subsample.out.bias", "encoder.pre_encode.out.bias")

    # embeddings (tied lm_head)
    add_q8("token_embd.weight", "transf_decoder._decoder.embedding.token_embedding.weight")
    add_q8("dec.bridge.weight", "transf_decoder._decoder.encoder_bridge.weight")

    NL_ENC, NL_DEC = 48, 8
    for i in range(NL_ENC):
        p = f"encoder.layers.{i}"
        g = f"enc.{i}"
        add_f32(f"{g}.norm_ff1.weight", f"{p}.norm_feed_forward1.weight")
        add_q8(f"{g}.ff1.gate.weight", f"{p}.feed_forward1.gate_proj.weight")
        add_f32(f"{g}.ff1.gate.bias", f"{p}.feed_forward1.gate_proj.bias")
        add_q8(f"{g}.ff1.up.weight", f"{p}.feed_forward1.up_proj.weight")
        add_f32(f"{g}.ff1.up.bias", f"{p}.feed_forward1.up_proj.bias")
        add_q8(f"{g}.ff1.down.weight", f"{p}.feed_forward1.down_proj.weight")
        add_f32(f"{g}.ff1.down.bias", f"{p}.feed_forward1.down_proj.bias")
        add_f32(f"{g}.norm_attn.weight", f"{p}.norm_self_att.weight")
        add_q8(f"{g}.attn.q.weight", f"{p}.self_attn.linear_q.weight")
        add_q8(f"{g}.attn.k.weight", f"{p}.self_attn.linear_k.weight")
        add_q8(f"{g}.attn.v.weight", f"{p}.self_attn.linear_v.weight")
        add_q8(f"{g}.attn.o.weight", f"{p}.self_attn.linear_out.weight")
        add_f32(f"{g}.attn.o.bias", f"{p}.self_attn.linear_out.bias")
        add_f32(f"{g}.attn.q_norm.weight", f"{p}.self_attn.q_norm.weight")
        add_f32(f"{g}.attn.k_norm.weight", f"{p}.self_attn.k_norm.weight")
        add_f32(f"{g}.norm_conv.weight", f"{p}.norm_conv.weight")
        add_q8(f"{g}.conv.pw1.weight", f"{p}.conv.pointwise_conv1.weight")
        add_f32(f"{g}.conv.pw1.bias", f"{p}.conv.pointwise_conv1.bias")
        plan.append((f"{g}.conv.dw.weight", ("dwfold", p)))
        plan.append((f"{g}.conv.dw.bias", ("dwfold_b", p)))
        add_q8(f"{g}.conv.pw2.weight", f"{p}.conv.pointwise_conv2.weight")
        add_f32(f"{g}.conv.pw2.bias", f"{p}.conv.pointwise_conv2.bias")
        add_f32(f"{g}.norm_ff2.weight", f"{p}.norm_feed_forward2.weight")
        add_q8(f"{g}.ff2.gate.weight", f"{p}.feed_forward2.gate_proj.weight")
        add_f32(f"{g}.ff2.gate.bias", f"{p}.feed_forward2.gate_proj.bias")
        add_q8(f"{g}.ff2.up.weight", f"{p}.feed_forward2.up_proj.weight")
        add_f32(f"{g}.ff2.up.bias", f"{p}.feed_forward2.up_proj.bias")
        add_q8(f"{g}.ff2.down.weight", f"{p}.feed_forward2.down_proj.weight")
        add_f32(f"{g}.ff2.down.bias", f"{p}.feed_forward2.down_proj.bias")
    add_f32("enc.final_norm.weight", "encoder.final_norm.weight")

    for j in range(NL_DEC):
        p = f"transf_decoder._decoder.layers.{j}"
        g = f"dec.{j}"
        add_f32(f"{g}.self_norm.weight", f"{p}.self_norm.weight")
        add_q8(f"{g}.self_attn.q.weight", f"{p}.self_attention.q_proj.weight")
        add_q8(f"{g}.self_attn.k.weight", f"{p}.self_attention.k_proj.weight")
        add_q8(f"{g}.self_attn.v.weight", f"{p}.self_attention.v_proj.weight")
        add_q8(f"{g}.self_attn.o.weight", f"{p}.self_attention.o_proj.weight")
        add_f32(f"{g}.self_attn.q_norm.weight", f"{p}.self_attention.q_norm.weight")
        add_f32(f"{g}.self_attn.k_norm.weight", f"{p}.self_attention.k_norm.weight")
        add_f32(f"{g}.cross_norm.weight", f"{p}.cross_norm.weight")
        add_q8(f"{g}.cross_attn.q.weight", f"{p}.cross_attention.q_proj.weight")
        add_q8(f"{g}.cross_attn.k.weight", f"{p}.cross_attention.k_proj.weight")
        add_q8(f"{g}.cross_attn.v.weight", f"{p}.cross_attention.v_proj.weight")
        add_q8(f"{g}.cross_attn.o.weight", f"{p}.cross_attention.o_proj.weight")
        add_f32(f"{g}.cross_attn.q_norm.weight", f"{p}.cross_attention.q_norm.weight")
        add_f32(f"{g}.cross_attn.k_norm.weight", f"{p}.cross_attention.k_norm.weight")
        add_f32(f"{g}.ffn_norm.weight", f"{p}.ffn_norm.weight")
        add_q8(f"{g}.ffn.gate.weight", f"{p}.ffn.gate_proj.weight")
        add_q8(f"{g}.ffn.up.weight", f"{p}.ffn.up_proj.weight")
        add_q8(f"{g}.ffn.down.weight", f"{p}.ffn.down_proj.weight")
    add_f32("dec.final_norm.weight", "transf_decoder._decoder.final_norm.weight")

    # ---- resolve dims/types/sizes in GGUF (ne reversed) order ----
    entries = []  # (name, dims_ne, ttype, payload_bytes_or_None, src, kind)
    for name, spec in plan:
        kind = spec[0]
        if kind == "q8":
            src = spec[1]
            shape = header[src]["shape"]
            flat = [shape[0], int(np.prod(shape[1:]))]
            assert len(shape) == 2 or all(d == 1 for d in shape[2:]), (name, shape)
            if name in ("subsample.pw1.weight", "subsample.pw2.weight"):
                flat[1] = 1024  # GEMV kernel processes K in 1024 blocks; zero-pad
            dims = [flat[1], flat[0]]
            if QUANT == "q4k":
                assert flat[1] % 256 == 0, (name, flat)
                nbytes = flat[0] * (flat[1] // 256) * 144
            else:
                nbytes = flat[0] * (flat[1] // 32) * 34
            entries.append([name, dims, QTYPE, nbytes, spec])
        elif kind == "f32":
            _, src, dims, _tr = spec
            shape = header[src]["shape"]
            if dims is None:
                dims = list(reversed(shape))
            nbytes = int(np.prod(shape)) * 4
            entries.append([name, dims, GGUF_F32, nbytes, spec])
        elif kind == "twiddles":
            entries.append([name, [512], GGUF_F32, 512 * 4, spec])
        elif kind in ("dwfold", "dwfold_b"):
            p = spec[1]
            if kind == "dwfold":
                entries.append([name, [9, 1280], GGUF_F32, 1280 * 9 * 4, spec])
            else:
                entries.append([name, [1280], GGUF_F32, 1280 * 4, spec])
        else:
            raise AssertionError(kind)

    def payload_for(spec):
        kind = spec[0]
        if kind == "q8":
            mm = f32(spec[1]).reshape(f32(spec[1]).shape[0], -1)
            if mm.shape[1] < 1024 and (spec[1].endswith("conv.3.weight") or spec[1].endswith("conv.6.weight")):
                mm = np.pad(mm, ((0, 0), (0, 1024 - mm.shape[1])))
            return quantize_rows(mm)
        if kind == "f32":
            return f32(spec[1]).astype("<f4").tobytes()
        if kind == "twiddles":
            import math
            tw = np.empty(512, dtype=np.float32)
            for k in range(256):
                a = -2.0 * math.pi * k / 512.0
                tw[k*2] = math.cos(a); tw[k*2+1] = math.sin(a)
            return tw.astype("<f4").tobytes()
        if kind in ("dwfold", "dwfold_b"):
            p = spec[1]
            w = f32(f"{p}.conv.depthwise_conv.weight")[:, 0, :]  # [1280,9]
            b = f32(f"{p}.conv.depthwise_conv.bias")
            gamma = f32(f"{p}.conv.batch_norm.weight")
            beta = f32(f"{p}.conv.batch_norm.bias")
            mean = f32(f"{p}.conv.batch_norm.running_mean")
            var = f32(f"{p}.conv.batch_norm.running_var")
            scale = gamma / np.sqrt(var + BN_EPS)
            if kind == "dwfold":
                wf = w * scale[:, None]
                return wf.astype("<f4").tobytes()  # dims [9,1280]: tap fastest
            bf = (b - mean) * scale + beta
            return bf.astype("<f4").tobytes()
        raise AssertionError(kind)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(out_path)
    # First pass: payload sizes -> offsets need header size; do two-pass like granite (offsets relative to data start).
    offset = 0
    for e in entries:
        e.append(offset)
        offset += e[3]
        offset = (offset + ALIGN - 1) & ~(ALIGN - 1)

    # Write data section after header+infos: compute header size by writing kv+infos to a probe.
    # Simpler: write placeholder header, remember ftell at data start, then seek back? GGUF needs exact kv count.
    # We count kv entries by construction below (list them explicitly).
    kv_list = []
    def K_u32(k, v): kv_list.append(("u32", k, v))
    def K_f32(k, v): kv_list.append(("f32", k, v))
    def K_str(k, v): kv_list.append(("str", k, v))
    K_str("general.architecture", "cohere_asr_v2")
    K_str("general.name", "CohereTranscribe2-" + ("q4_k" if QUANT == "q4k" else "q8_0"))
    K_u32("general.alignment", ALIGN)
    K_u32("cohere.vocab", VOCAB)
    K_u32("cohere.enc_hidden", 1280); K_u32("cohere.enc_layers", NL_ENC)
    K_u32("cohere.enc_heads", 8); K_u32("cohere.enc_head_dim", 160); K_u32("cohere.enc_inter", 3840)
    K_u32("cohere.dec_hidden", 1024); K_u32("cohere.dec_layers", NL_DEC)
    K_u32("cohere.dec_heads", 8); K_u32("cohere.dec_kv_heads", 4); K_u32("cohere.dec_head_dim", 128)
    K_u32("cohere.dec_inter", 3072)
    K_u32("cohere.mel_bins", 128); K_u32("cohere.subsamp_factor", 8)
    K_f32("cohere.rope_theta", 10000.0); K_f32("cohere.rms_eps", 2.44140625e-10)
    K_u32("tokenizer.ggml.eos_token_id", 3); K_u32("tokenizer.ggml.bos_token_id", 4)
    K_u32("cohere.pad_id", 2); K_u32("cohere.dec_start_id", 13764)
    K_u32("cohere.tok_startofcontext", special["<|startofcontext|>"])
    K_u32("cohere.tok_startoftranscript", special["<|startoftranscript|>"])
    K_u32("cohere.tok_pnc", special["<|pnc|>"])
    K_u32("cohere.tok_verbatim", special["<|verbatim|>"])
    K_u32("cohere.tok_clean", special["<|clean|>"])
    K_u32("cohere.tok_unklang", special["<|unklang|>"])
    n_kv = len(kv_list) + 3  # + tokens/types/merges arrays

    def kv_writer(w2):
        for kind, k, v in kv_list:
            w2.put_str(k)
            if kind == "u32":
                w2.f.write(struct.pack("<I", 4)); w2.f.write(struct.pack("<I", v))
            elif kind == "f32":
                w2.f.write(struct.pack("<I", 6)); w2.f.write(struct.pack("<f", v))
            else:
                w2.f.write(struct.pack("<I", 8)); w2.put_str(v)
        def arr_str(k, vals):
            w2.put_str(k); w2.f.write(struct.pack("<I", 9)); w2.f.write(struct.pack("<I", 8))
            w2.f.write(struct.pack("<Q", len(vals)))
            for s in vals: w2.put_str(s)
        def arr_u32(k, vals):
            w2.put_str(k); w2.f.write(struct.pack("<I", 9)); w2.f.write(struct.pack("<I", 4))
            w2.f.write(struct.pack("<Q", len(vals)))
            for v in vals: w2.f.write(struct.pack("<I", v))
        arr_str("tokenizer.ggml.tokens", tokens)
        arr_u32("tokenizer.ggml.token_types", types)
        arr_str("tokenizer.ggml.merges", merges)

    w.write_header(len(entries), n_kv, kv_writer)
    for name, dims, ttype, nbytes, spec, off in entries:
        w.tensor_info(name, dims, ttype, off)
    w.align()
    data_start = w.f.tell()
    for name, dims, ttype, nbytes, spec, off in entries:
        assert w.f.tell() - data_start == off, name
        payload = payload_for(spec)
        assert len(payload) == nbytes, (name, len(payload), nbytes)
        w.f.write(payload)
        pad = (-w.f.tell()) % ALIGN
        if pad:
            w.f.write(b"\x00" * pad)
    w.f.close()
    print(f"wrote {out_path} tensors={len(entries)} size={out_path.stat().st_size}")


if __name__ == "__main__":
    main()
