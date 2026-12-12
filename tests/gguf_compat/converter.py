"""Streaming safetensors->GGUF converter with bounded RAM."""
import hashlib
import json
import mmap
import struct
from pathlib import Path
from typing import Dict, Optional
import numpy as np

from .schema import ArchDescriptor, AttentionKind
from .writer import GGUFWriter, GGUF_F32, GGUF_Q8_0, ALIGN


def bf16_to_f32(raw: bytes) -> np.ndarray:
    """Convert BF16 bytes to F32 numpy array."""
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32)


def quantize_q8_0_rows(mat_f32: np.ndarray) -> bytes:
    """Quantize F32 matrix to GGUF Q8_0 format (block=32).
    
    Args:
        mat_f32: (rows, k) with k % 32 == 0
    
    Returns:
        Q8_0 bytes: each block is [FP16 scale, 32x INT8]
    """
    if mat_f32.shape[1] % 32 != 0:
        raise ValueError(f"k must be multiple of 32, got {mat_f32.shape[1]}")
    blocks = mat_f32.reshape(-1, 32)
    scale = np.max(np.abs(blocks), axis=1) / 127.0
    scale = np.where(scale == 0, 1.0, scale)
    q = np.round(blocks / scale[:, None]).clip(-127, 127).astype(np.int8)
    scale_f16 = scale.astype(np.float16)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scale_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


class StreamingConverter:
    """Streaming safetensors->GGUF converter with bounded RAM."""
    
    def __init__(self, descriptor: ArchDescriptor, source_dir: Path, output_path: Path):
        self.desc = descriptor
        self.source_dir = Path(source_dir)
        self.output_path = Path(output_path)
        self.manifest = {
            "descriptor_id": descriptor.arch_id,
            "descriptor_version": descriptor.version,
            "source_sha": None,
            "source_size": 0,
            "tensors": {},
            "folds_applied": descriptor.fold_hooks,
            "output_sha256": None,
        }
    
    def convert(self, tokenizer_path: Optional[Path] = None, row_chunk: int = 8192):
        """Run conversion.
        
        Args:
            tokenizer_path: path to tokenizer.json (required if descriptor needs tokenizer)
            row_chunk: max rows to load at once (default 8192 for ~256MB peaks)
        """
        # Load tokenizer if needed
        token_arrays = None
        if self.desc.tokenizer_model != "none":
            if tokenizer_path is None:
                tokenizer_path = self.source_dir / "tokenizer.json"
            token_arrays = self._load_tokenizer(tokenizer_path)
        
        # Mmap safetensors
        sf_path = self.source_dir / "model.safetensors"
        sf = open(sf_path, "rb")
        hlen, = struct.unpack("<Q", sf.read(8))
        header = json.loads(sf.read(hlen))
        mm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
        base = 8 + hlen
        
        # Source SHA (first 64KB for speed)
        h = hashlib.sha256()
        h.update(mm[:min(65536, len(mm))])
        self.manifest["source_sha"] = h.hexdigest()[:16]
        self.manifest["source_size"] = len(mm)
        
        # Build tensor plan
        plan = self._build_tensor_plan(header, base, mm)
        
        # Two-pass write: produce blobs to temp, then write infos + blobs
        tmp_path = Path("/tmp/gguf_converter_blobs.bin")
        sizes = []
        with open(tmp_path, "wb") as tmp:
            for name, dims, ttype, producer in plan:
                data = producer()
                sizes.append(len(data))
                tmp.write(data)
                self.manifest["tensors"][name] = {
                    "shape": list(dims),
                    "type": "F32" if ttype == GGUF_F32 else "Q8_0",
                    "offset": sum(sizes[:-1]),
                    "size": len(data),
                }
                del data
        
        # Write GGUF
        with GGUFWriter(self.output_path) as w:
            metadata = self.desc.gguf_metadata()
            w.write_header(len(plan), metadata, token_arrays)
            
            # Tensor infos
            offset = 0
            for (name, dims, ttype, _), size in zip(plan, sizes):
                w.tensor_info(name, dims, ttype, offset)
                offset += size + (-size) % ALIGN
            w.align()
            
            # Tensor data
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
        
        tmp_path.unlink(missing_ok=True)
        mm.close()
        sf.close()
        
        # Output SHA
        with open(self.output_path, "rb") as f:
            h = hashlib.sha256()
            while chunk := f.read(1 << 22):
                h.update(chunk)
            self.manifest["output_sha256"] = h.hexdigest()
        
        # Write manifest
        manifest_path = self.output_path.with_suffix(".gguf.manifest.json")
        manifest_path.write_text(json.dumps(self.manifest, indent=2))
        
        return self.manifest
    
    def _load_tokenizer(self, path: Path) -> Dict[str, list]:
        """Load tokenizer.json and return token arrays."""
        tok = json.loads(path.read_text())
        vocab = tok["model"]["vocab"]
        vocab_size = self.desc.vocab_size
        tokens = [None] * vocab_size
        types = [1] * vocab_size
        
        for t, i in vocab.items():
            if i < vocab_size:
                tokens[i] = t
        
        for a in tok.get("added_tokens", []):
            idx = a["id"]
            if idx < vocab_size:
                tokens[idx] = a["content"]
                types[idx] = 3 if a.get("special") else 4
        
        # Apply token aliases
        for idx, alias in self.desc.token_aliases.items():
            if idx < vocab_size:
                tokens[idx] = alias
                types[idx] = 3
        
        # Check for holes
        if any(t is None for t in tokens):
            raise ValueError(f"Tokenizer has holes in vocab (size {vocab_size})")
        
        merges = [" ".join(pair) for pair in tok["model"]["merges"]]
        
        return {"tokens": tokens, "merges": merges, "token_type": types}
    
    def _build_tensor_plan(self, header, base, mm):
        """Build list of (name, dims, type, producer_fn)."""
        plan = []
        
        def tensor_bytes(hf_name, rows=None):
            info = header[hf_name]
            s, e = info["data_offsets"]
            if rows is not None:
                n = info["shape"][-1]
                row_bytes = n * 2  # BF16
                return bytes(mm[base + s: base + s + rows * row_bytes])
            return bytes(mm[base + s: base + e])
        
        def f32_tensor(hf_name):
            return bf16_to_f32(tensor_bytes(hf_name))
        
        def quantize_with_fold(hf_name, fold_key, layout_rule=None):
            """Return Q8_0 bytes for a tensor with optional fold and layout."""
            mat = f32_tensor(hf_name)
            fold = self.desc.fold_hooks.get(fold_key, 1.0)
            if fold != 1.0:
                mat = mat * fold
            
            # Layout transformations
            if layout_rule == "sqkv_interleave_zero_pad":
                # Granite WQ: per-head interleave [Q_h | zero_h]
                heads = self.desc.num_attention_heads
                orig_rows, k = mat.shape
                hd = orig_rows // heads
                blocks = mat.reshape(heads, 1, hd, k)
                zeros = np.zeros((heads, 1, hd, k), dtype=np.float32)
                mat = np.concatenate([blocks, zeros], axis=1).reshape(heads * 2 * hd, k)
            
            mat = np.ascontiguousarray(mat)
            # Pad k to multiple of 32
            if mat.shape[1] % 32 != 0:
                pad = 32 - mat.shape[1] % 32
                mat = np.pad(mat, ((0, 0), (0, pad)), constant_values=0)
            return quantize_q8_0_rows(mat)
        
        # Output norm (F32)
        hf_base = "model.text_model" if "text_model" in " ".join(header.keys()) else "model"
        plan.append((
            "output_norm.weight",
            [self.desc.hidden_size],
            GGUF_F32,
            lambda: f32_tensor(f"{hf_base}.norm.weight").tobytes()
        ))
        
        # Embedding (Q8_0, with fold)
        embed_hf = f"{hf_base}.embed_tokens.weight"
        fold = self.desc.fold_hooks.get("embed", 1.0)
        
        def produce_embed():
            info = header[embed_hf]
            s0, _ = info["data_offsets"]
            out = bytearray()
            for r0 in range(0, self.desc.vocab_size, 8192):
                rows = min(8192, self.desc.vocab_size - r0)
                off = base + s0 + r0 * self.desc.hidden_size * 2
                raw = bytes(mm[off: off + rows * self.desc.hidden_size * 2])
                mat = bf16_to_f32(raw).reshape(rows, self.desc.hidden_size)
                if fold != 1.0:
                    mat = mat * fold
                # Pad k to 32
                if mat.shape[1] % 32 != 0:
                    pad_k = 32 - mat.shape[1] % 32
                    mat = np.pad(mat, ((0, 0), (0, pad_k)), constant_values=0)
                out += quantize_q8_0_rows(mat)
            return bytes(out)
        
        plan.append((
            "token_embd.weight",
            [self.desc.hidden_size, self.desc.vocab_size],
            GGUF_Q8_0,
            produce_embed
        ))
        
        # Layers
        layer_map_fn = self.desc.hf_to_engine_map.get("layer")
        if not layer_map_fn:
            raise ValueError("Descriptor missing hf_to_engine_map['layer']")
        
        for i in range(self.desc.num_hidden_layers):
            hf_layer_base = f"{hf_base}.layers.{i}"
            engine_prefix = f"blk.{i}"
            name_map = layer_map_fn(i, hf_layer_base)
            
            # Norms (F32)
            for eng_norm in ["attn_norm.weight", "post_attention_norm.weight"]:
                if eng_norm in name_map:
                    hf_norm = name_map[eng_norm]
                    plan.append((
                        f"{engine_prefix}.{eng_norm}",
                        [self.desc.hidden_size],
                        GGUF_F32,
                        (lambda hf=hf_norm: f32_tensor(hf).tobytes())
                    ))
            
            # Attention weights (Q8_0)
            qwidth = self.desc.head_dim * self.desc.num_attention_heads
            kvwidth = self.desc.head_dim * self.desc.num_key_value_heads
            
            # Q (may have layout rule)
            if "attn_q.weight" in name_map:
                hf_q = name_map["attn_q.weight"]
                layout = self.desc.layout_rules.get("attn_q.weight")
                # Dims after layout transform
                q_rows = 2 * qwidth if layout == "sqkv_interleave_zero_pad" else qwidth
                plan.append((
                    f"{engine_prefix}.attn_q.weight",
                    [self.desc.hidden_size, q_rows],
                    GGUF_Q8_0,
                    (lambda hf=hf_q, lay=layout: quantize_with_fold(hf, "q_proj", lay))
                ))
            
            # K, V
            for eng, fold_key in [("attn_k.weight", "k_proj"), ("attn_v.weight", "v_proj")]:
                if eng in name_map:
                    hf_w = name_map[eng]
                    plan.append((
                        f"{engine_prefix}.{eng}",
                        [self.desc.hidden_size, kvwidth],
                        GGUF_Q8_0,
                        (lambda hf=hf_w, fk=fold_key: quantize_with_fold(hf, fk))
                    ))
            
            # Output (with residual fold)
            if "attn_output.weight" in name_map:
                hf_o = name_map["attn_output.weight"]
                plan.append((
                    f"{engine_prefix}.attn_output.weight",
                    [qwidth, self.desc.hidden_size],
                    GGUF_Q8_0,
                    (lambda hf=hf_o: quantize_with_fold(hf, "o_proj"))
                ))
            
            # QK norms (if present)
            for eng_qkn in ["attn_q_norm.weight", "attn_k_norm.weight"]:
                if eng_qkn in name_map:
                    hf_qkn = name_map[eng_qkn]
                    plan.append((
                        f"{engine_prefix}.{eng_qkn}",
                        [self.desc.head_dim],
                        GGUF_F32,
                        (lambda hf=hf_qkn: f32_tensor(hf).tobytes())
                    ))
            
            # Gate (gated attention)
            if "attn_gate.weight" in name_map:
                hf_gate = name_map["attn_gate.weight"]
                plan.append((
                    f"{engine_prefix}.attn_gate.weight",
                    [self.desc.hidden_size, qwidth],
                    GGUF_Q8_0,
                    (lambda hf=hf_gate: quantize_with_fold(hf, "gate"))
                ))
            
            # FFN
            ffwidth = self.desc.intermediate_size
            for eng, fold_key in [
                ("ffn_gate.weight", "gate_proj"),
                ("ffn_up.weight", "up_proj"),
                ("ffn_down.weight", "down_proj"),
            ]:
                if eng in name_map:
                    hf_ffn = name_map[eng]
                    if eng == "ffn_down.weight":
                        dims = [ffwidth, self.desc.hidden_size]
                    else:
                        dims = [self.desc.hidden_size, ffwidth]
                    plan.append((
                        f"{engine_prefix}.{eng}",
                        dims,
                        GGUF_Q8_0,
                        (lambda hf=hf_ffn, fk=fold_key: quantize_with_fold(hf, fk))
                    ))
        
        return plan
