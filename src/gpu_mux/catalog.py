"""dl-catalog modality resolver and built-in bare-metal EngineRegistry."""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Iterable, Optional

from .contracts import (
    AcceleratorLike,
    CapabilityTier,
    DOMAIN_TO_PIPELINE_TAG,
    ModelLike,
    align_2mb,
    normalize_pipeline_tag,
)
from .probe import PhysicalGpuInfo, check_nvrm_abi_compatible

DL_CATALOG_DOMAINS: tuple[str, ...] = tuple(DOMAIN_TO_PIPELINE_TAG.keys())
ALL_PIPELINES: tuple[str, ...] = (
    "text-generation",
    "image-text-to-text",
    "image-to-text",
    "feature-extraction",
    "automatic-speech-recognition",
    "text-to-image",
    "text-to-speech",
)

SIZE_TIER_DEFAULTS_MB: dict[str, tuple[int, int]] = {
    "0-3B": (1536, 1),
    "3-12B": (6144, 1),
    "12-32B": (16384, 1),
    "32-70B": (22528, 2),
    "70B+": (45056, 4),
}


@dataclass(frozen=True)
class ModelSpec:
    """Concrete `ModelLike` descriptor covering all 8 `dl-catalog` domains."""

    model_id: str
    family: str = "generic"
    source: str = "local"
    artifact_format: str = "safetensors"
    quantization: str = "bf16"
    artifact_url: str = ""
    mmproj_uri: str = ""
    sha256: str = ""
    size_bytes: int = 0
    estimated_vram_mb: int = 2048
    context_length: int = 8192
    pipeline_tag: str = "text-generation"
    requires_mmproj: bool = False
    min_gpus: int = 1
    explicit_vram_quota_mb: int = 0


def _dir_or_file_size(path: str) -> int:
    if not path or not os.path.exists(path):
        return 0
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            if fn.endswith((".safetensors", ".bin", ".gguf", ".onnx", ".pt")):
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
    return total


def infer_pipeline_from_name(name: str, fallback: str = "text-generation") -> str:
    low = name.lower()
    if any(k in low for k in ("embed", "bge-", "e5-", "gte-", "nomic-embed")):
        return "feature-extraction"
    if any(k in low for k in ("whisper", "wav2vec", "transcribe", "voxtral", "asr", "parakeet")):
        return "automatic-speech-recognition"
    if any(k in low for k in ("tts", "kokoro", "bark", "vits", "speecht5", "orpheus", "f5-tts")):
        return "text-to-speech"
    if any(k in low for k in ("flux", "sdxl", "stable-diffusion", "hunyuanimage", "z-image")):
        return "text-to-image"
    if any(k in low for k in ("ocr", "docling", "got-ocr", "trocr", "nougat", "paddleocr")):
        return "image-to-text"
    if any(k in low for k in ("-vl", "vl-", "llava", "pixtral", "qwen2.5-vl", "qwen3-vl", "internvl")):
        return "image-text-to-text"
    return normalize_pipeline_tag(fallback)


def infer_artifact_format(uri: str, pipeline_tag: str, explicit: str = "") -> str:
    if explicit:
        return explicit.lower()
    low = uri.lower()
    if low.endswith(".gguf"):
        return "gguf"
    if low.endswith((".asmbin", ".elf")):
        return "asmbin"
    if low.endswith(".onnx") or (os.path.isdir(uri) and any(f.endswith(".onnx") for f in os.listdir(uri))):
        return "onnx"
    if pipeline_tag == "text-to-image":
        return "diffusers"
    return "safetensors"


def infer_size_tier_vram(name: str) -> tuple[int, int]:
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", name)
    if not m:
        return (2048, 1)
    b = float(m.group(1))
    if b <= 3.2:
        return SIZE_TIER_DEFAULTS_MB["0-3B"]
    if b <= 12.5:
        return SIZE_TIER_DEFAULTS_MB["3-12B"]
    if b <= 32.5:
        return SIZE_TIER_DEFAULTS_MB["12-32B"]
    if b <= 72.0:
        return SIZE_TIER_DEFAULTS_MB["32-70B"]
    return SIZE_TIER_DEFAULTS_MB["70B+"]


def build_model_spec(
    model_id: str,
    *,
    source_uri: str = "",
    source_type: str = "local",
    pipeline_tag: str = "",
    artifact_format: str = "",
    family: str = "",
    vram_quota_bytes: int = 0,
    ctx_max: int = 8192,
    mmproj_uri: str = "",
    min_gpus: int = 0,
) -> ModelSpec:
    """Resolve a `ModelSpec` from user/API inputs or local/HF conventions."""
    uri = source_uri or model_id
    pipe = normalize_pipeline_tag(pipeline_tag) if pipeline_tag else infer_pipeline_from_name(model_id)
    fmt = infer_artifact_format(uri, pipe, artifact_format)
    disk_bytes = _dir_or_file_size(uri) + _dir_or_file_size(mmproj_uri)
    tier_vram, tier_gpus = infer_size_tier_vram(model_id)
    if vram_quota_bytes > 0:
        est_mb = align_2mb(vram_quota_bytes / (1024 * 1024))
    elif disk_bytes > 0:
        mult = 1.12 if fmt == "gguf" else 1.25
        est_mb = align_2mb(max(512.0, (disk_bytes / (1024 * 1024)) * mult + 256.0))
    else:
        est_mb = tier_vram
    fam = family or (model_id.split("/")[-1].split("-")[0].lower() or "generic")
    return ModelSpec(
        model_id=model_id,
        family=fam,
        source=source_type,
        artifact_format=fmt,
        artifact_url=uri,
        mmproj_uri=mmproj_uri,
        size_bytes=disk_bytes,
        estimated_vram_mb=est_mb,
        context_length=ctx_max,
        pipeline_tag=pipe,
        requires_mmproj=bool(mmproj_uri),
        min_gpus=min_gpus if min_gpus > 0 else (tier_gpus if vram_quota_bytes == 0 and disk_bytes == 0 else 1),
        explicit_vram_quota_mb=align_2mb(vram_quota_bytes / (1024 * 1024)) if vram_quota_bytes > 0 else 0,
    )


@dataclass(frozen=True)
class BaremetalEngine:
    """Concrete `EngineLike` entry for bare-metal multi-endpoint serving."""

    engine_id: str
    boot_mode: str = "baremetal-process"
    vendor: str = "nvidia"
    supported_formats: tuple[str, ...] = ("gguf", "safetensors", "onnx", "diffusers", "asmbin")
    supported_pipelines: tuple[str, ...] = ALL_PIPELINES
    overhead_cpu: int = 1
    overhead_ram_mb: int = 512
    overhead_os_disk_gb: int = 0
    nic_model: str = "host"
    firmware: str = "host"
    machine_type: str = "baremetal"
    pci_rombar: Optional[int] = None
    efi_image_ref: str = ""
    api_port: int = 18080
    probe: object = None
    preferred_delivery: str = "local"
    priority: int = 90
    max_gpus: int = 8
    nvrm_abi_exact: str = ""

    def supports_model(self, model: ModelLike) -> tuple[bool, str]:
        fmt = getattr(model, "artifact_format", "safetensors").lower()
        pipe = normalize_pipeline_tag(getattr(model, "pipeline_tag", "text-generation"))
        if fmt not in self.supported_formats:
            return False, f"{self.engine_id}: format {fmt} not in {self.supported_formats}"
        if pipe not in self.supported_pipelines:
            return False, f"{self.engine_id}: pipeline {pipe} not in {self.supported_pipelines}"
        if self.nvrm_abi_exact:
            ok, msg = check_nvrm_abi_compatible(self.nvrm_abi_exact)
            if not ok:
                return False, f"{self.engine_id}: {msg}"
        return True, "ok"

    def compatible_accelerator(
        self,
        accelerators: Iterable[AcceleratorLike],
        required_vram_mb: int,
        required_tier: CapabilityTier = "T1",
        min_gpus: int = 1,
    ) -> Optional[tuple[AcceleratorLike, CapabilityTier, str]]:
        matched = [a for a in accelerators if a.vendor == self.vendor]
        if min_gpus <= 1:
            for a in matched:
                if self.vendor == "cpu" or a.vram_mb >= required_vram_mb:
                    return a, "T1", "ok"
            return None
        if len(matched) >= min_gpus and sum(a.vram_mb for a in matched) >= required_vram_mb:
            return matched[0], "T1", "multi-gpu"
        return None


class BaremetalEngineRegistry:
    """Built-in `EngineRegistryLike` covering all bare-metal worker engines."""

    def __init__(self, engines: Optional[list[BaremetalEngine]] = None):
        default_engines = engines or [
            BaremetalEngine(
                engine_id="baremetal-mux",
                priority=100,
                supported_formats=("gguf", "safetensors", "onnx", "diffusers"),
                supported_pipelines=ALL_PIPELINES,
            ),
            BaremetalEngine(
                engine_id="llamacpp",
                priority=85,
                supported_formats=("gguf",),
                supported_pipelines=("text-generation", "image-text-to-text", "feature-extraction"),
            ),
            BaremetalEngine(
                engine_id="vllm",
                priority=80,
                supported_formats=("safetensors", "gguf"),
                supported_pipelines=("text-generation", "image-text-to-text", "image-to-text", "feature-extraction"),
            ),
            BaremetalEngine(
                engine_id="transformers",
                priority=75,
                supported_formats=("safetensors",),
                supported_pipelines=ALL_PIPELINES,
            ),
            BaremetalEngine(
                engine_id="diffusers",
                priority=72,
                supported_formats=("diffusers", "safetensors"),
                supported_pipelines=("text-to-image",),
            ),
            BaremetalEngine(
                engine_id="onnx",
                priority=70,
                supported_formats=("onnx",),
                supported_pipelines=(
                    "feature-extraction",
                    "automatic-speech-recognition",
                    "text-to-speech",
                    "image-to-text",
                    "text-generation",
                ),
            ),
            BaremetalEngine(
                engine_id="llm-asm-linux-nvrm",
                priority=60,
                supported_formats=("asmbin",),
                supported_pipelines=("text-generation",),
                max_gpus=1,
                nvrm_abi_exact="570.124.06",
            ),
            BaremetalEngine(
                engine_id="llm-asm-cpu-os",
                vendor="cpu",
                boot_mode="multiboot-baremetal",
                priority=50,
                supported_formats=("asmbin",),
                supported_pipelines=("text-generation",),
                max_gpus=1,
            ),
        ]
        self._map = {e.engine_id: e for e in default_engines}

    def get(self, engine_id: str) -> Optional[BaremetalEngine]:
        return self._map.get(engine_id)

    def ordered(self, preferred_engine_id: str = "auto") -> list[BaremetalEngine]:
        if preferred_engine_id and preferred_engine_id != "auto":
            eng = self._map.get(preferred_engine_id)
            return [eng] if eng is not None else []
        return sorted(self._map.values(), key=lambda e: -e.priority)


@dataclass(frozen=True)
class HostNodeView:
    """Concrete `NodeLike` snapshot built from local bare-metal hardware discovery."""

    node_id: str
    accelerators: tuple[PhysicalGpuInfo, ...]
    online: bool = True
    free_cpu: int = 16
    free_ram_mb: int = 32768
    free_disk_gb: int = 50
    supported_boot_modes: frozenset[str] = frozenset({"baremetal-process", "multiboot-baremetal"})
    supported_deliveries: frozenset[str] = frozenset({"local", "hf", "http-put"})
    owner_active: bool = False
    is_local: bool = True
