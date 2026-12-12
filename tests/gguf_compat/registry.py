"""Architecture descriptor registry."""
import numpy as np
from .schema import ArchDescriptor, LayerKind, AttentionKind


def _granite_text_map(layer_idx: int, hf_base: str):
    """Granite-Docling text decoder HF->engine name mapping."""
    return {
        "attn_norm.weight": f"{hf_base}.input_layernorm.weight",
        "post_attention_norm.weight": f"{hf_base}.post_attention_layernorm.weight",
        "attn_q.weight": f"{hf_base}.self_attn.q_proj.weight",
        "attn_k.weight": f"{hf_base}.self_attn.k_proj.weight",
        "attn_v.weight": f"{hf_base}.self_attn.v_proj.weight",
        "attn_output.weight": f"{hf_base}.self_attn.o_proj.weight",
        "ffn_gate.weight": f"{hf_base}.mlp.gate_proj.weight",
        "ffn_up.weight": f"{hf_base}.mlp.up_proj.weight",
        "ffn_down.weight": f"{hf_base}.mlp.down_proj.weight",
    }


def _qwen35_map(layer_idx: int, hf_base: str):
    """Qwen3.5 HF->engine name mapping (after unfuse)."""
    return {
        "attn_norm.weight": f"{hf_base}.input_layernorm.weight",
        "post_attention_norm.weight": f"{hf_base}.post_attention_layernorm.weight",
        "attn_q.weight": f"{hf_base}.self_attn.q_proj.weight",
        "attn_k.weight": f"{hf_base}.self_attn.k_proj.weight",
        "attn_v.weight": f"{hf_base}.self_attn.v_proj.weight",
        "attn_gate.weight": f"{hf_base}.self_attn.gate.weight",
        "attn_output.weight": f"{hf_base}.self_attn.o_proj.weight",
        "attn_q_norm.weight": f"{hf_base}.self_attn.q_norm.weight",
        "attn_k_norm.weight": f"{hf_base}.self_attn.k_norm.weight",
        "ffn_gate.weight": f"{hf_base}.mlp.gate_proj.weight",
        "ffn_up.weight": f"{hf_base}.mlp.up_proj.weight",
        "ffn_down.weight": f"{hf_base}.mlp.down_proj.weight",
    }


GRANITE_TEXT = ArchDescriptor(
    arch_id="granite",
    version="1.0",
    loadable=True,
    hidden_size=2048,
    intermediate_size=8192,
    num_hidden_layers=24,
    num_attention_heads=16,
    num_key_value_heads=4,
    head_dim=128,
    rope_theta=1e7,
    rms_norm_eps=1e-5,
    vocab_size=133800,
    layer_kind_rule="dense",
    attention_kind=AttentionKind.PLAIN,
    has_qk_norm=False,
    tokenizer_model="gpt2",
    bos_token_id=100257,
    eos_token_id=100257,
    pad_token_id=100256,
    add_bos_token=False,
    add_eos_token=False,
    fold_hooks={
        "embed": 12.0,
        "q_proj": 1.0 / 128.0 * (128.0 ** 0.5),  # attn_scale * sqrt(hdim)
        "o_proj": 0.22,
        "down_proj": 0.22,
    },
    layout_rules={
        "attn_q.weight": "sqkv_interleave_zero_pad",
    },
    tie_word_embeddings=True,
    hf_to_engine_map={"layer": _granite_text_map},
    token_aliases={100258: "<|im_start|>", 100260: "<|im_end|>"},
)

QWEN35 = ArchDescriptor(
    arch_id="qwen35",
    version="1.0",
    loadable=True,
    hidden_size=896,  # example for 0.8B
    intermediate_size=4864,
    num_hidden_layers=24,
    num_attention_heads=14,
    num_key_value_heads=2,
    head_dim=64,
    rope_theta=1e6,
    rms_norm_eps=1e-6,
    vocab_size=151936,
    layer_kind_rule="dense",
    attention_kind=AttentionKind.GATED,
    has_qk_norm=True,
    tokenizer_model="gpt2",
    bos_token_id=151643,
    eos_token_id=151645,
    pad_token_id=151643,
    add_bos_token=False,
    add_eos_token=False,
    fold_hooks={},
    layout_rules={},
    tie_word_embeddings=False,
    hf_to_engine_map={"layer": _qwen35_map},
)

# STUBs for future archs (schema-complete but not loadable)
COHERE_ASR_V2 = ArchDescriptor(
    arch_id="cohere_asr_v2",
    version="1.0",
    loadable=False,  # descriptor stub only
    hidden_size=1280,  # encoder
    intermediate_size=5120,
    num_hidden_layers=48,  # encoder conformer
    num_attention_heads=20,
    num_key_value_heads=20,
    head_dim=64,
    rope_theta=1e6,
    rms_norm_eps=1e-5,
    vocab_size=51200,  # decoder vocab
    layer_kind_rule="dense",
    attention_kind=AttentionKind.PLAIN,
    has_qk_norm=False,
    tokenizer_model="sentencepiece",
    bos_token_id=0,
    eos_token_id=1,
    tie_word_embeddings=False,
    hf_to_engine_map={},
)

GRANITE_VISION = ArchDescriptor(
    arch_id="granite_vision",
    version="1.0",
    loadable=False,  # descriptor stub only
    hidden_size=1152,
    intermediate_size=4304,
    num_hidden_layers=27,
    num_attention_heads=16,
    num_key_value_heads=16,
    head_dim=72,
    rope_theta=1e6,
    rms_norm_eps=1e-6,
    vocab_size=0,  # vision encoder, no vocab
    layer_kind_rule="dense",
    attention_kind=AttentionKind.PLAIN,
    has_qk_norm=False,
    tokenizer_model="none",
    tie_word_embeddings=False,
    hf_to_engine_map={},
)

REGISTRY = {
    "granite_text": GRANITE_TEXT,
    "qwen35": QWEN35,
    "cohere_asr_v2": COHERE_ASR_V2,
    "granite_vision": GRANITE_VISION,
}


def get_descriptor(name: str) -> ArchDescriptor:
    """Get descriptor by registry name."""
    if name not in REGISTRY:
        raise ValueError(f"Unknown arch descriptor: {name}. Available: {list(REGISTRY.keys())}")
    return REGISTRY[name]
