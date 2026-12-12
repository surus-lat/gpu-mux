# tests/gguf_compat — GGUF Compatibility Layer

**Shareable conversion pipeline for gpu-mux bare-metal engine GGUF files.**

## Purpose

Generalizes safetensors→GGUF conversion into ONE reusable pipeline designed for:
1. **Interoperability**: multiple architectures (Qwen3.5, Granite, future Cohere/Vision) share the same conversion logic
2. **Shareability**: GGUF files produced can be loaded into the same RAM/VRAM slot and hot-swapped at inference time

Extracted from `convert_granite_docling.py` and `unfuse_gguf.py` ad-hoc flows.

## Architecture

```
gguf_compat/
├── __init__.py          entry point, exports
├── schema.py            ArchDescriptor dataclass, LayerKind/AttentionKind enums
├── registry.py          REGISTRY of granite_text, qwen35, cohere_asr_v2, granite_vision
├── writer.py            GGUFWriter (GGUF v3, arch-prefixed metadata, tokenizer arrays)
├── converter.py         StreamingConverter (safetensors mmap → Q8_0, bounded RAM)
├── validator.py         Validator (checks GGUF against descriptor expectations)
├── test_compat.py       unit tests (synthetic + real Granite validation)
└── convert_cli_example.py  example CLI wrapper
```

## Usage

### As a library

```python
from gguf_compat import get_descriptor, StreamingConverter, Validator

# Get arch descriptor
desc = get_descriptor("granite_text")

# Convert safetensors→GGUF
converter = StreamingConverter(desc, source_dir, output_path)
manifest = converter.convert(tokenizer_path=tok_json)

# Validate result
validator = Validator(desc)
passed, errors = validator.validate(output_path)
```

### CLI example

```bash
cd tests
python3 gguf_compat/convert_cli_example.py --help
```

(Requires models in `~/models/granite-docling/`; see `convert_granite_docling.py` for original flow.)

### Tests

```bash
cd tests
python3 gguf_compat/test_compat.py
```

Tests:
- Registry completeness
- Layer-kind logic
- BF16 conversion
- Q8_0 quantization determinism
- Synthetic tiny GGUF write+validate
- Real Granite GGUF validation (if present)

## Registered Architectures

| Name              | arch_id           | Loadable | Notes                                |
|-------------------|-------------------|----------|--------------------------------------|
| `granite_text`    | `granite`         | ✅       | Granite-Docling v2 2B text decoder    |
| `qwen35`          | `qwen35`          | ✅       | Qwen3.5 (gated attn, qk-norm)         |
| `cohere_asr_v2`   | `cohere_asr_v2`   | 🚧       | Stub only (conformer+decoder)         |
| `granite_vision`  | `granite_vision`  | 🚧       | Stub only (ViT patch16@512)           |

Stubs are schema-complete but not yet backed by engine kernels.

## Manifest

Each conversion writes `<output>.manifest.json`:

```json
{
  "descriptor_id": "granite",
  "descriptor_version": "1.0",
  "source_sha": "...",
  "tensors": {"token_embd.weight": {"shape": [2048, 133800], ...}, ...},
  "folds_applied": {"embed": 12.0, ...},
  "output_sha256": "..."
}
```

Deterministic: same input → same SHA256.

## See Also

- `docs/GGUF_COMPAT.md`: full profile spec (gpumux-gguf-compat v1)
- `tests/convert_granite_docling.py`: original ad-hoc Granite converter (still works standalone)
- Engine parser: `00-engine/kernels/sm86/qwen35-moe/gguf_qwen35.asm`
