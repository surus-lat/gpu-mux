"""GGUF compatibility layer for gpu-mux bare-metal engine.

Generalizes safetensors->GGUF conversion into ONE shareable pipeline designed
for interoperability (between archs) and shareability (loading+inference).
"""
__version__ = "1.0.0"

from .schema import ArchDescriptor, LayerKind, AttentionKind
from .registry import REGISTRY, get_descriptor
from .writer import GGUFWriter
from .converter import StreamingConverter
from .validator import Validator

__all__ = [
    "ArchDescriptor",
    "LayerKind",
    "AttentionKind",
    "REGISTRY",
    "get_descriptor",
    "GGUFWriter",
    "StreamingConverter",
    "Validator",
]
