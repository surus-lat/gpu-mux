# GGUF Compatibility Layer: `gpumux-gguf-compat v1`

**Profile spec for interoperable GGUF files loadable by the gpu-mux bare-metal engine.**

Defines the architecture-agnostic contract for GGUF files that multiple architectures can share during loading and inference, enabling one RAM/VRAM slot to host different models with hot-swap capability.

---

## 1. File Format

- **GGUF version**: 3 (magic `0x46554747`, version `3`)
- **Alignment**: 32 bytes (all tensor data_offsets align to 32)
- **Quantization**: Q8_0 for weights (block=32: [FP16 scale, 32×INT8]), F32 for norms
- **Arch-prefixed keys**: all PARAM metadata keys prefixed with `<general.architecture>.<key>`, e.g. `granite.block_count`
- **Deterministic output**: same source → same SHA256 (stable tensor order, no timestamps)

---

## 2. Architecture Descriptors

Each architecture provides an `ArchDescriptor` defining:
- **arch_id** (GGUF `general.architecture`)
- **Layer structure**: dense (full attention every layer) | recurrent (GDN) | interval:N (dense every N layers)
- **Attention kind**: plain (standard MHA/GQA) | gated (Qwen3.5-style)
- **Fold hooks**: per-tensor scale factors applied at conversion time (e.g. Granite `embedding_multiplier`, `residual_multiplier`)
- **Layout rules**: tensor-specific padding/interleave (e.g. `sqkv_interleave_zero_pad` for Granite WQ)
- **Tokenizer requirements**: model (gpt2/bpe/sentencepiece), token arrays (tokens/merges/token_type)
- **HF→engine name mapping**: safetensors tensor names → engine GGUF names

### Registered Descriptors (v1)

| arch_id           | loadable | layers | attn_kind | qk_norm | notes                                      |
|-------------------|----------|--------|-----------|---------|---------------------------------------------|
| `granite`         | ✅       | 24     | plain     | no      | Granite-Docling v2 2B text decoder          |
| `qwen35`          | ✅       | 24     | gated     | yes     | Qwen3.5 (0.8B example; dims vary by size)   |
| `cohere_asr_v2`   | 🚧 stub  | 48     | plain     | no      | Cohere Transcribe 2.0 conformer+decoder     |
| `granite_vision`  | 🚧 stub  | 27     | plain     | no      | Granite vision ViT patch16@512              |

---

## 3. REQUIRED Metadata (arch-prefixed)

All keys prefixed `<arch_id>.`:

```
block_count                           U32   number of layers
embedding_length                      U32   hidden_size (must be multiple of 32)
feed_forward_length                   U32   intermediate_size (multiple of 32, ≤32768)
attention.head_count                  U32   num_attention_heads (1..64)
attention.head_count_kv               U32   num_key_value_heads (1..64)
attention.key_length                  U32   head_dim (128 or 256)
rope.dimension_count                  U32   RoPE dim (≤ head_dim, multiple of 2)
rope.freq_base                        F32   RoPE theta (e.g. 1e6, 1e7)
attention.layer_norm_rms_epsilon      F32   RMS norm eps (e.g. 1e-5, 1e-6)
full_attention_interval               U32   0=all recurrent, 1=all dense, N=dense every N
ssm.state_size                        U32   recurrent state size (default 128)
ssm.conv_kernel                       U32   conv kernel (default 4)
ssm.group_count                       U32   recurrent groups (default 16)
ssm.time_step_rank                    U32   time step rank (default 32)
expert_count                          U32   MoE expert count (0 if dense)
expert_used_count                     U32   experts per token (0 if dense)
expert_weights_scale                  F32   MoE routing scale (default 1.0)
```

Tokenizer keys (not arch-prefixed):

```
tokenizer.ggml.model                  STR   'gpt2' | 'bpe' | 'sentencepiece'
tokenizer.ggml.tokens                 ARRAY[STR]  vocab strings (count == embed rows)
tokenizer.ggml.merges                 ARRAY[STR]  BPE merge rules ("A B")
tokenizer.ggml.token_type             ARRAY[INT32] token types (1=normal, 3=control, 4=user, etc.)
tokenizer.ggml.bos_token_id           U32   (optional)
tokenizer.ggml.eos_token_id           U32   (optional)
tokenizer.ggml.padding_token_id       U32   (optional)
tokenizer.ggml.add_bos_token          BOOL  (optional)
tokenizer.ggml.add_eos_token          BOOL  (optional)
```

---

## 4. REQUIRED Tensors

Engine tensor naming (arch-agnostic):

```
token_embd.weight              [embedding_length, vocab_size]  Q8_0
output_norm.weight             [embedding_length]              F32

Per-layer (blk.{i}.):
  attn_norm.weight             [embedding_length]              F32
  post_attention_norm.weight   [embedding_length]              F32
  
  # Dense (full attention) layers:
  attn_q.weight                [embedding_length, qwidth]      Q8_0  (may be 2*qwidth if padded)
  attn_k.weight                [embedding_length, kvwidth]     Q8_0
  attn_v.weight                [embedding_length, kvwidth]     Q8_0
  attn_output.weight           [qwidth, embedding_length]      Q8_0
  attn_q_norm.weight           [head_dim]                      F32   (if qk_norm)
  attn_k_norm.weight           [head_dim]                      F32   (if qk_norm)
  attn_gate.weight             [embedding_length, qwidth]      Q8_0  (if gated attn)
  
  # Recurrent (GDN) layers:
  attn_gate.weight             [embedding_length, qwidth]      Q8_0
  ssm_alpha.weight             [embedding_length, hvalue]      Q8_0
  ssm_beta.weight              [embedding_length, hvalue]      Q8_0
  ssm_conv1d.weight            [embedding_length, 4]           Q8_0
  ssm_a                        [embedding_length]              F32
  ssm_dt.bias                  [embedding_length]              F32
  ssm_norm.weight              [embedding_length]              F32
  ssm_out.weight               [embedding_length, embedding_length] Q8_0
  
  # FFN (always present):
  ffn_gate.weight              [embedding_length, feed_forward_length]  Q8_0
  ffn_up.weight                [embedding_length, feed_forward_length]  Q8_0
  ffn_down.weight              [feed_forward_length, embedding_length]  Q8_0
```

Where `qwidth = head_dim * head_count`, `kvwidth = head_dim * head_count_kv`, `hvalue = ssm.time_step_rank`.

Tied embeddings: if `lm_head` missing, engine uses `token_embd.weight` transposed.

---

## 5. LOADING Sharing Contract

**Superblock slots**: engine boots with 3 file slots (env offsets +224, +232, +240 for fd + +248 for size). Each slot can hold a different architecture's GGUF. Loader streams from offset `data_base` (skips header+metadata+infos).

**Weights region sizing**: allocate `max(arch1_size, arch2_size, ...)` VRAM for weights. Reparse GGUF header on arch switch (file swap) to update tensor pointers.

**Reparse-on-switch**: on file swap, re-run `gguf_parse` + `graph_init` + `tokenizer_init` for the new arch. KV cache format may differ → flush on switch.

**RAM streaming**: loader copies from `data_base` (header already skipped). Converter must write tensors at predictable `data_base = align_up(infos_end, 32)`.

---

## 6. INFERENCE Sharing Contract

**Arch binding per slot/ctx**: each context binds to one arch; multi-arch batch requires separate contexts or sequential processing.

**Shared activation arena**: size arena for `max(arch1_acts, arch2_acts)`. Arch-specific graph kernel may require different scratch layouts.

**KV format per arch**: dense vs recurrent store different shapes. Flush KV on arch switch unless format matches (future: explicit KV compat matrix).

**Tokenizer swap**: on arch switch, reload tokenizer arrays from new GGUF. BOS/EOS/template differ per arch.

**EOS/template per arch**: chat wrapper reads `tokenizer.ggml.eos_token_id` + optional `tokenizer.chat_template` (future).

---

## 7. Conversion Manifest

Each GGUF emitted by `StreamingConverter` writes `<output>.manifest.json`:

```json
{
  "descriptor_id": "granite",
  "descriptor_version": "1.0",
  "source_sha": "a3f8c2...",
  "source_size": 4294967296,
  "tensors": {
    "token_embd.weight": {"shape": [2048, 133800], "type": "Q8_0", "offset": 0, "size": 561432000},
    ...
  },
  "folds_applied": {"embed": 12.0, "q_proj": 0.088, "o_proj": 0.22, "down_proj": 0.22},
  "output_sha256": "b7e9f1..."
}
```

Deterministic output: same source → same manifest SHA.

---

## 8. Open Issues

1. **Cross-arch KV compat**: define explicit compat matrix (e.g. plain attn 128-hdim archs can share KV if heads match).
2. **MoE tensor layout**: expert weights not yet tested (zero expert_count in both shipped archs).
3. **Vision encoder integration**: granite_vision stub exists but no kernels yet (ViT patch embed, deepstack attn).
4. **ASR cross-attention**: cohere_asr_v2 stub exists but no conformer+decoder kernels yet.
5. **Tokenizer template**: `tokenizer.chat_template` not yet wired into engine prompt builder.
6. **Multi-slot parallel load**: engine loads one slot at boot; dynamic swap tested but not parallel streaming.
7. **Partial fold opt**: Granite folds multipliers at conversion; runtime-tunable folds would allow one GGUF to serve multiple quantized variants (future).

---

## 9. Validation

Use `Validator(descriptor).validate(gguf_path)` to check a GGUF against engine expectations:
- PARAM keys present and in-range
- REQUIRED tensors exist with correct shapes
- Tokenizer arrays match vocab size
- Alignment correct
- Layer structure matches descriptor layer_kind_rule

Returns `(passed: bool, errors: List[str])`.

---

## 10. References

- Engine parser: `00-engine/kernels/sm86/qwen35-moe/gguf_qwen35.asm`
- Graph init: `00-engine/kernels/sm86/qwen35-moe/host_graph.asm`
- Tokenizer init: `00-engine/kernels/sm86/qwen35-moe/host_tokenizer.asm`
- Loader: `00-engine/baremetal/drivers/nvidia_ga10x/ga10x_qwen35.inc`
- Example converters: `tests/convert_granite_docling.py`, `tests/gguf_compat/`

---

**Version**: 1.0  
**Date**: 2026-12-12  
**Status**: SHIPPED (granite + qwen35 loadable; cohere/vision stubs only)
