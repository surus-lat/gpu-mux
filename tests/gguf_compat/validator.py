"""GGUF validator driven by ArchDescriptor."""
import struct
from pathlib import Path
from typing import List, Dict, Tuple

from .schema import ArchDescriptor, LayerKind


class Validator:
    """Validates a GGUF file against engine expectations via ArchDescriptor."""
    
    def __init__(self, descriptor: ArchDescriptor):
        self.desc = descriptor
        self.fails = []
    
    def validate(self, gguf_path: Path) -> Tuple[bool, List[str]]:
        """Validate GGUF file.
        
        Returns:
            (passed, error_list)
        """
        self.fails = []
        
        with open(gguf_path, "rb") as f:
            data = f.read(64 << 20)  # header+meta should be <64MB
        
        # Parse header
        pos = 0
        magic, ver, nten, nkv = struct.unpack_from("<IIQQ", data, pos)
        pos += 24
        
        if magic != 0x46554747:
            self.fails.append(f"bad magic: {hex(magic)}")
            return False, self.fails
        if ver != 3:
            self.fails.append(f"unsupported version: {ver}")
            return False, self.fails
        
        # Parse metadata
        meta = {}
        for _ in range(nkv):
            k, pos = self._rdstr(data, pos)
            t, = struct.unpack_from("<I", data, pos)
            pos += 4
            if t == 8:  # STR
                v, pos = self._rdstr(data, pos)
            elif t == 9:  # ARRAY
                et, cnt = struct.unpack_from("<IQ", data, pos)
                pos += 12
                if et == 8:
                    v = []
                    for _ in range(cnt):
                        s, pos = self._rdstr(data, pos)
                        v.append(s)
                else:
                    sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[et]
                    v = f"<array[{cnt}]>"
                    pos += sz * cnt
            else:
                sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[t]
                fmt = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}[t]
                v, = struct.unpack_from("<"+fmt, data, pos)
                pos += sz
            meta[k] = v
        
        # Parse tensors
        tensors = {}
        for _ in range(nten):
            name, pos = self._rdstr(data, pos)
            nd, = struct.unpack_from("<I", data, pos)
            pos += 4
            dims = struct.unpack_from("<%dQ" % nd, data, pos)
            pos += 8 * nd
            typ, off = struct.unpack_from("<IQ", data, pos)
            pos += 12
            tensors[name] = (dims, typ, off)
        
        # Validate arch ID
        arch = meta.get("general.architecture", "")
        if arch != self.desc.arch_id:
            self.fails.append(f"arch mismatch: file={arch}, descriptor={self.desc.arch_id}")
        
        # Validate PARAM keys
        self._check_param(meta, "block_count", self.desc.num_hidden_layers)
        self._check_param(meta, "embedding_length", self.desc.hidden_size)
        self._check_param(meta, "feed_forward_length", self.desc.intermediate_size)
        self._check_param(meta, "attention.head_count", self.desc.num_attention_heads)
        self._check_param(meta, "attention.head_count_kv", self.desc.num_key_value_heads)
        self._check_param(meta, "attention.key_length", self.desc.head_dim)
        self._check_param(meta, "rope.dimension_count", self.desc.head_dim)
        
        # Validate alignment
        align = meta.get("general.alignment", 0)
        if align != 32:
            self.fails.append(f"alignment={align}, want 32")
        
        # Validate RANGE checks
        dim = self.desc.hidden_size
        ffwidth = self.desc.intermediate_size
        self._check_range(32, dim, 4096, f"dim={dim}")
        self._check_range(32, ffwidth, 32768, f"ffwidth={ffwidth}")
        if dim % 32 != 0:
            self.fails.append(f"dim={dim} not multiple of 32")
        if ffwidth % 32 != 0:
            self.fails.append(f"ffwidth={ffwidth} not multiple of 32")
        
        # Validate REQUIRED tensors
        self._check_tensor(tensors, "token_embd.weight")
        self._check_tensor(tensors, "output_norm.weight")
        
        # Validate tokenizer arrays
        vocab_from_emb = tensors.get("token_embd.weight", ((0, 0),))[0][1]
        if self.desc.tokenizer_model != "none":
            tokens = meta.get("tokenizer.ggml.tokens", [])
            if isinstance(tokens, list):
                if len(tokens) != vocab_from_emb:
                    self.fails.append(f"tokenizer.ggml.tokens count={len(tokens)}, embed vocab={vocab_from_emb}")
            merges = meta.get("tokenizer.ggml.merges", [])
            if not isinstance(merges, list) or len(merges) == 0:
                self.fails.append("tokenizer.ggml.merges missing or empty")
            token_type = meta.get("tokenizer.ggml.token_type", "")
            if not token_type.startswith("<array"):
                self.fails.append("tokenizer.ggml.token_type missing")
        
        # Validate layer structure
        qwidth = self.desc.head_dim * self.desc.num_attention_heads
        kvwidth = self.desc.head_dim * self.desc.num_key_value_heads
        layer_kinds = self.desc.layer_kinds()
        
        for i, kind in enumerate(layer_kinds):
            prefix = f"blk.{i}"
            self._check_tensor_shape(tensors, f"{prefix}.attn_norm.weight", dim, 1, f32only=True)
            self._check_tensor_shape(tensors, f"{prefix}.post_attention_norm.weight", dim, 1, f32only=True)
            
            if kind == LayerKind.DENSE:
                # Full attention layer
                # Q may be padded (sqkv layout)
                q_name = f"{prefix}.attn_q.weight"
                if q_name in tensors:
                    dims, typ, _ = tensors[q_name]
                    k, n = dims[0], dims[1] if len(dims) > 1 else 1
                    # Accept 2*qwidth (interleaved) or qwidth
                    if n not in (qwidth, 2 * qwidth):
                        self.fails.append(f"{q_name}: n={n}, want {qwidth} or {2*qwidth}")
                
                self._check_tensor_shape(tensors, f"{prefix}.attn_k.weight", dim, kvwidth)
                self._check_tensor_shape(tensors, f"{prefix}.attn_v.weight", dim, kvwidth)
                self._check_tensor_shape(tensors, f"{prefix}.attn_output.weight", qwidth, dim)
                
                if self.desc.has_qk_norm:
                    self._check_tensor_shape(tensors, f"{prefix}.attn_q_norm.weight", self.desc.head_dim, 1, f32only=True)
                    self._check_tensor_shape(tensors, f"{prefix}.attn_k_norm.weight", self.desc.head_dim, 1, f32only=True)
            
            # FFN (always present)
            self._check_tensor_shape(tensors, f"{prefix}.ffn_gate.weight", dim, ffwidth)
            self._check_tensor_shape(tensors, f"{prefix}.ffn_up.weight", dim, ffwidth)
            self._check_tensor_shape(tensors, f"{prefix}.ffn_down.weight", ffwidth, dim)
        
        return len(self.fails) == 0, self.fails
    
    def _rdstr(self, buf, pos):
        n, = struct.unpack_from("<Q", buf, pos)
        return buf[pos + 8: pos + 8 + n].decode(), pos + 8 + n
    
    def _check_param(self, meta, key_suffix, expected):
        full_key = f"{self.desc.arch_id}.{key_suffix}"
        val = meta.get(full_key)
        if val != expected:
            self.fails.append(f"{full_key}={val}, want {expected}")
    
    def _check_range(self, lo, val, hi, label):
        if not (lo <= val <= hi):
            self.fails.append(f"{label} out of range [{lo}, {hi}]")
    
    def _check_tensor(self, tensors, name):
        if name not in tensors:
            self.fails.append(f"missing tensor: {name}")
    
    def _check_tensor_shape(self, tensors, name, k, n, f32only=False):
        if name not in tensors:
            self.fails.append(f"missing tensor: {name}")
            return
        dims, typ, off = tensors[name]
        kk = dims[0]
        nn = dims[1] if len(dims) > 1 else 1
        if kk != k or nn != n:
            self.fails.append(f"{name}: dims k={kk} n={nn}, want k={k} n={n}")
        if f32only and typ != 0:
            self.fails.append(f"{name}: type {typ}, want F32 (0)")
