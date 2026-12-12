"""ArchDescriptor schema for GGUF conversion pipeline."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Callable, Optional, Tuple


class LayerKind(Enum):
    """Engine layer kind."""
    DENSE = "dense"              # full attention
    RECURRENT = "recurrent"      # GDN (gated recurrent)


class AttentionKind(Enum):
    """Attention variant."""
    PLAIN = "plain"              # standard MHA/GQA
    GATED = "gated"              # Qwen3.5-style gated attention


@dataclass
class ArchDescriptor:
    """Architecture descriptor for GGUF conversion.
    
    Defines everything needed to convert a safetensors model to engine-compatible
    GGUF: arch ID, metadata keys, tensor name mapping, layout rules, fold hooks.
    """
    # Identity
    arch_id: str                           # e.g. 'qwen35', 'granite'
    version: str = "1.0"                   # descriptor version
    loadable: bool = True                  # engine can load it
    
    # Architecture metadata (HF config -> GGUF PARAM keys)
    hidden_size: int = 0
    intermediate_size: int = 0
    num_hidden_layers: int = 0
    num_attention_heads: int = 0
    num_key_value_heads: int = 0
    head_dim: int = 128
    rope_theta: float = 1e6
    rms_norm_eps: float = 1e-5
    vocab_size: int = 0
    
    # Layer structure
    layer_kind_rule: str = "dense"         # 'dense' | 'recurrent' | 'interval:N'
    attention_kind: AttentionKind = AttentionKind.PLAIN
    has_qk_norm: bool = False
    
    # Recurrent/MoE params (optional)
    ssm_state_size: int = 128
    ssm_conv_kernel: int = 4
    ssm_groups: int = 16
    ssm_time_step_rank: int = 32
    num_experts: int = 0
    num_experts_per_tok: int = 0
    expert_weights_scale: float = 1.0
    
    # Tokenizer requirements
    tokenizer_model: str = "gpt2"          # 'gpt2' (byte-level BPE) | 'bpe' | 'sentencepiece'
    bos_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None
    pad_token_id: Optional[int] = None
    add_bos_token: bool = False
    add_eos_token: bool = False
    
    # Weight transformation hooks (per-tensor scale factors)
    fold_hooks: Dict[str, float] = field(default_factory=dict)
    # e.g. {'embed': 12.0, 'q_proj': 0.088, 'o_proj': 0.22, 'down_proj': 0.22}
    
    # Layout/padding rules
    layout_rules: Dict[str, str] = field(default_factory=dict)
    # e.g. {'attn_q.weight': 'sqkv_interleave_zero_pad'}
    
    # Tied embeddings
    tie_word_embeddings: bool = False
    
    # HF safetensors name mapping to engine GGUF names
    # Callables receive (layer_idx: int, hf_base: str) -> Dict[engine_name, hf_name]
    hf_to_engine_map: Dict[str, Callable] = field(default_factory=dict)
    
    # Special token aliases (for chat templates)
    token_aliases: Dict[int, str] = field(default_factory=dict)
    # e.g. {100258: '<|im_start|>', 100260: '<|im_end|>'}
    
    def layer_kinds(self) -> List[LayerKind]:
        """Return sequence of layer kinds for each layer."""
        if self.layer_kind_rule == "dense":
            return [LayerKind.DENSE] * self.num_hidden_layers
        elif self.layer_kind_rule == "recurrent":
            return [LayerKind.RECURRENT] * self.num_hidden_layers
        elif self.layer_kind_rule.startswith("interval:"):
            interval = int(self.layer_kind_rule.split(":")[1])
            kinds = []
            for i in range(self.num_hidden_layers):
                # (i+1) % interval == 0 -> dense, else recurrent
                kinds.append(LayerKind.DENSE if (i + 1) % interval == 0 else LayerKind.RECURRENT)
            return kinds
        raise ValueError(f"Unknown layer_kind_rule: {self.layer_kind_rule}")
    
    def gguf_metadata(self) -> Dict[str, Tuple[int, any]]:
        """Return GGUF key-value pairs as (type_id, value).
        
        Type IDs: 4=U32, 6=F32, 7=BOOL, 8=STR, 9=ARRAY
        """
        kv = {}
        def u32(k, v): kv[k] = (4, v)
        def f32(k, v): kv[k] = (6, v)
        def boolean(k, v): kv[k] = (7, v)
        def string(k, v): kv[k] = (8, v)
        
        string("general.architecture", self.arch_id)
        u32("general.alignment", 32)
        u32("general.file_type", 7)  # mostly Q8_0
        
        u32(f"{self.arch_id}.block_count", self.num_hidden_layers)
        u32(f"{self.arch_id}.embedding_length", self.hidden_size)
        u32(f"{self.arch_id}.feed_forward_length", self.intermediate_size)
        u32(f"{self.arch_id}.attention.head_count", self.num_attention_heads)
        u32(f"{self.arch_id}.attention.head_count_kv", self.num_key_value_heads)
        u32(f"{self.arch_id}.attention.key_length", self.head_dim)
        u32(f"{self.arch_id}.rope.dimension_count", self.head_dim)
        f32(f"{self.arch_id}.rope.freq_base", self.rope_theta)
        f32(f"{self.arch_id}.attention.layer_norm_rms_epsilon", self.rms_norm_eps)
        
        if self.layer_kind_rule.startswith("interval:"):
            interval = int(self.layer_kind_rule.split(":")[1])
            u32(f"{self.arch_id}.full_attention_interval", interval)
        else:
            u32(f"{self.arch_id}.full_attention_interval", 1 if self.layer_kind_rule == "dense" else 0)
        
        # Recurrent params (required by engine even if unused)
        u32(f"{self.arch_id}.ssm.state_size", self.ssm_state_size)
        u32(f"{self.arch_id}.ssm.conv_kernel", self.ssm_conv_kernel)
        u32(f"{self.arch_id}.ssm.group_count", self.ssm_groups)
        u32(f"{self.arch_id}.ssm.time_step_rank", self.ssm_time_step_rank)
        
        # MoE params
        u32(f"{self.arch_id}.expert_count", self.num_experts)
        u32(f"{self.arch_id}.expert_used_count", self.num_experts_per_tok)
        f32(f"{self.arch_id}.expert_weights_scale", self.expert_weights_scale)
        
        # Tokenizer
        string("tokenizer.ggml.model", self.tokenizer_model)
        if self.bos_token_id is not None:
            u32("tokenizer.ggml.bos_token_id", self.bos_token_id)
        if self.eos_token_id is not None:
            u32("tokenizer.ggml.eos_token_id", self.eos_token_id)
        if self.pad_token_id is not None:
            u32("tokenizer.ggml.padding_token_id", self.pad_token_id)
        boolean("tokenizer.ggml.add_bos_token", self.add_bos_token)
        boolean("tokenizer.ggml.add_eos_token", self.add_eos_token)
        
        return kv
