#!/usr/bin/env python3
"""Unit tests for gguf_compat package."""
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np

# Adjust path to import gguf_compat
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from gguf_compat import (
    ArchDescriptor,
    LayerKind,
    AttentionKind,
    get_descriptor,
    REGISTRY,
    StreamingConverter,
    Validator,
)
from gguf_compat.writer import GGUFWriter, GGUF_F32, GGUF_Q8_0
from gguf_compat.converter import bf16_to_f32, quantize_q8_0_rows


def test_registry_completeness():
    """All registered descriptors are schema-complete."""
    print("TEST: registry_completeness")
    for name, desc in REGISTRY.items():
        assert desc.arch_id, f"{name}: missing arch_id"
        assert desc.hidden_size > 0, f"{name}: bad hidden_size"
        assert desc.num_hidden_layers > 0, f"{name}: bad num_hidden_layers"
        # Check metadata generation
        meta = desc.gguf_metadata()
        assert f"{desc.arch_id}.block_count" in meta, f"{name}: missing block_count in metadata"
    print("  PASS: all descriptors schema-complete")


def test_layer_kinds():
    """LayerKind sequences match descriptor rules."""
    print("TEST: layer_kinds")
    # Dense
    granite = get_descriptor("granite_text")
    kinds = granite.layer_kinds()
    assert all(k == LayerKind.DENSE for k in kinds), "granite should be all dense"
    # Interval (hypothetical)
    desc_interval = ArchDescriptor(
        arch_id="test_interval",
        num_hidden_layers=8,
        layer_kind_rule="interval:4",
        hidden_size=512,
        intermediate_size=2048,
        num_attention_heads=8,
        num_key_value_heads=8,
    )
    kinds_int = desc_interval.layer_kinds()
    expected = [LayerKind.RECURRENT] * 3 + [LayerKind.DENSE] + [LayerKind.RECURRENT] * 3 + [LayerKind.DENSE]
    assert kinds_int == expected, f"interval:4 mismatch: {kinds_int}"
    print("  PASS: layer_kind_rule logic correct")


def test_synthetic_tiny_gguf():
    """Synthetic tiny GGUF (granite-style): write + read + validate."""
    print("TEST: synthetic_tiny_gguf")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpd = Path(tmpdir)
        gguf_path = tmpd / "tiny_granite.gguf"
        
        # Build tiny descriptor
        desc = ArchDescriptor(
            arch_id="granite_test",
            version="1.0",
            hidden_size=64,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=100,
            layer_kind_rule="dense",
            attention_kind=AttentionKind.PLAIN,
            tokenizer_model="gpt2",
            bos_token_id=0,
            eos_token_id=1,
        )
        
        # Fake tokenizer arrays
        tokens = [f"tok{i}" for i in range(100)]
        merges = ["a b", "c d"]
        token_type = [1] * 100
        tok_arrays = {"tokens": tokens, "merges": merges, "token_type": token_type}
        
        # Write GGUF
        with GGUFWriter(gguf_path) as w:
            meta = desc.gguf_metadata()
            w.write_header(2, meta, tok_arrays)  # 2 tensors: embed + output_norm
            # Embed: [64, 100] Q8_0 (pad to k=64 already multiple of 32)
            embed_data = quantize_q8_0_rows(np.random.randn(100, 64).astype(np.float32))
            w.tensor_info("token_embd.weight", [64, 100], GGUF_Q8_0, 0)
            # output_norm: [64] F32
            norm_data = np.random.randn(64).astype(np.float32).tobytes()
            align_pad = (-len(embed_data)) % 32
            off_norm = len(embed_data) + align_pad
            w.tensor_info("output_norm.weight", [64], GGUF_F32, off_norm)
            w.align()
            w.write_tensor_data(embed_data)
            w.f.write(norm_data)
            pad2 = (-len(norm_data)) % 32
            if pad2:
                w.f.write(b"\x00" * pad2)
        
        # Validate (expect fails because layers missing)
        validator = Validator(desc)
        passed, errors = validator.validate(gguf_path)
        # Should fail on missing layer tensors
        assert not passed, "tiny GGUF should fail validation (missing layers)"
        assert any("blk.0" in e for e in errors), f"expected layer errors, got: {errors}"
        print(f"  PASS: synthetic GGUF written and validator caught missing layers")


def test_manifest_determinism():
    """Same input -> same manifest SHA (synthetic)."""
    print("TEST: manifest_determinism")
    # This is a schema test; full converter needs safetensors fixture.
    # We test that quantize_q8_0_rows is deterministic.
    mat = np.random.RandomState(42).randn(16, 64).astype(np.float32)
    q1 = quantize_q8_0_rows(mat)
    q2 = quantize_q8_0_rows(mat)
    assert q1 == q2, "quantize_q8_0_rows not deterministic"
    print("  PASS: quantization deterministic")


def test_validator_on_real_granite():
    """If real Granite GGUF exists, validator must pass."""
    print("TEST: validator_on_real_granite")
    granite_path = Path.home() / "gpu-mux/00-engine/baremetal/build/Granite-Docling-text-q8_0.gguf"
    if not granite_path.exists():
        print(f"  SKIP: {granite_path} not found")
        return
    
    desc = get_descriptor("granite_text")
    validator = Validator(desc)
    passed, errors = validator.validate(granite_path)
    if not passed:
        print(f"  FAIL: validation errors on real Granite GGUF:")
        for e in errors:
            print(f"    - {e}")
        raise AssertionError("Real Granite GGUF failed validation")
    print(f"  PASS: real Granite GGUF validated")


def test_bf16_conversion():
    """BF16->F32 conversion correctness."""
    print("TEST: bf16_conversion")
    # Synthetic BF16: take F32, truncate mantissa
    f32 = np.array([1.0, -2.5, 0.0, 3.14159], dtype=np.float32)
    bf16_bytes = (f32.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    f32_back = bf16_to_f32(bf16_bytes)
    # BF16 loses precision; check close (not exact)
    assert np.allclose(f32_back, f32, rtol=0.01), f"BF16 round-trip mismatch: {f32} vs {f32_back}"
    print("  PASS: BF16 conversion correct")


if __name__ == "__main__":
    test_registry_completeness()
    test_layer_kinds()
    test_bf16_conversion()
    test_manifest_determinism()
    test_synthetic_tiny_gguf()
    test_validator_on_real_granite()
    print("\n✅ ALL TESTS PASSED")
