"""Backend command builders for bare-metal multi-slot GPU worker processes."""
from __future__ import annotations

from dataclasses import dataclass
import os
import shutil
import sys
from typing import Optional

from ..contracts import normalize_pipeline_tag
from ..probe import check_nvrm_abi_compatible


@dataclass(frozen=True)
class WorkerLaunchSpec:
    """Subprocess launch specification for a single `EndpointSlot` worker."""

    backend_kind: str
    argv: tuple[str, ...]
    env: dict[str, str]
    health_url: str
    port: int


def _find_llama_server() -> str:
    env_bin = os.environ.get("GPU_MUX_LLAMA_SERVER", "").strip()
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    in_path = shutil.which("llama-server")
    if in_path:
        return in_path
    for candidate in (
        "/usr/local/bin/llama-server",
        "/opt/llama.cpp/bin/llama-server",
        os.path.expanduser("~/llama.cpp/build/bin/llama-server"),
    ):
        if os.path.isfile(candidate):
            return candidate
    return "llama-server"


def _worker_python() -> str:
    env_py = os.environ.get("GPU_MUX_WORKER_PYTHON", "").strip()
    if env_py and os.path.isfile(env_py):
        return env_py
    return sys.executable


def select_worker_backend(
    artifact_format: str,
    pipeline_tag: str,
    requested_engine: str = "auto",
) -> str:
    """Choose concrete worker runner (`llamacpp`, `vllm`, `multimodal`, `llm-asm`, `mock`)."""
    req = (requested_engine or "auto").strip().lower()
    if req == "mock":
        return "mock"
    if req in ("llamacpp", "vllm", "llm-asm-cpu-os", "llm-asm-linux-nvrm"):
        return req
    if req in ("transformers", "diffusers", "onnx"):
        return "multimodal"
    fmt = (artifact_format or "safetensors").lower()
    pipe = normalize_pipeline_tag(pipeline_tag)
    if fmt == "gguf" and pipe in ("text-generation", "image-text-to-text", "feature-extraction"):
        return "llamacpp"
    if fmt == "asmbin":
        return "llm-asm-cpu-os"
    return "multimodal"


def build_worker_launch(
    *,
    slot_id: int,
    endpoint_id: str,
    model_id: str,
    source_uri: str,
    mmproj_uri: str,
    pipeline_tag: str,
    artifact_format: str,
    port: int,
    gpu_indices: tuple[int, ...],
    vram_quota_mb: int,
    total_gpu_vram_mb: int,
    ctx_max: int = 8192,
    requested_engine: str = "auto",
    host: str = "127.0.0.1",
    gpu_uuids: tuple[str, ...] = (),
) -> WorkerLaunchSpec:
    """Construct `WorkerLaunchSpec` with isolated `CUDA_VISIBLE_DEVICES` and VRAM cap."""
    pipe = normalize_pipeline_tag(pipeline_tag)
    fmt = (artifact_format or "safetensors").lower()
    backend = select_worker_backend(fmt, pipe, requested_engine)
    uri = source_uri or model_id

    env = dict(os.environ)
    if gpu_uuids and all(u.strip() for u in gpu_uuids):
        env["CUDA_VISIBLE_DEVICES"] = ",".join(u.strip() for u in gpu_uuids)
    elif gpu_indices:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_indices)
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""

    pkg_src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkg_src}:{existing_pp}" if existing_pp else pkg_src

    if backend == "llamacpp":
        bin_path = _find_llama_server()
        bin_dir = os.path.dirname(os.path.abspath(bin_path))
        if os.path.isdir(bin_dir):
            ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{bin_dir}:{ld}" if ld else bin_dir
        argv = [
            bin_path,
            "--host",
            host,
            "--port",
            str(port),
            "-m",
            uri,
            "-c",
            str(max(512, ctx_max)),
            "-ngl",
            "999" if gpu_indices else "0",
            "--alias",
            model_id,
        ]
        if mmproj_uri:
            argv.extend(["--mmproj", mmproj_uri])
        if pipe == "feature-extraction":
            argv.extend(["--embedding", "--pooling", "mean"])
        return WorkerLaunchSpec(
            backend_kind="llamacpp",
            argv=tuple(argv),
            env=env,
            health_url=f"http://{host}:{port}/health",
            port=port,
        )

    if backend == "vllm":
        py = _worker_python()
        frac = min(0.92, max(0.05, vram_quota_mb / max(1, total_gpu_vram_mb)))
        tp = max(1, len(gpu_indices))
        argv = [
            py,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--host",
            host,
            "--port",
            str(port),
            "--model",
            uri,
            "--served-model-name",
            model_id,
            "--gpu-memory-utilization",
            f"{frac:.4f}",
            "--max-model-len",
            str(max(512, ctx_max)),
            "--tensor-parallel-size",
            str(tp),
        ]
        if frac < 0.85 and os.environ.get("GPU_MUX_VLLM_CUDA_GRAPHS") != "1":
            argv.append("--enforce-eager")
        return WorkerLaunchSpec(
            backend_kind="vllm",
            argv=tuple(argv),
            env=env,
            health_url=f"http://{host}:{port}/health",
            port=port,
        )

    if backend in ("llm-asm-linux-nvrm", "llm-asm-cpu-os"):
        if backend == "llm-asm-linux-nvrm":
            ok, msg = check_nvrm_abi_compatible()
            if not ok:
                raise RuntimeError(f"Refusing to execute asm-llm-gpu: {msg}")
        py = _worker_python()
        argv = [
            py,
            "-m",
            "gpu_mux.backends.multimodal_worker",
            "--host",
            host,
            "--port",
            str(port),
            "--model-id",
            model_id,
            "--source-uri",
            uri,
            "--pipeline-tag",
            pipe,
            "--artifact-format",
            fmt,
            "--vram-quota-mb",
            str(vram_quota_mb),
            "--total-gpu-vram-mb",
            str(max(1, total_gpu_vram_mb)),
            "--mode",
            backend,
        ]
        return WorkerLaunchSpec(
            backend_kind=backend,
            argv=tuple(argv),
            env=env,
            health_url=f"http://{host}:{port}/health",
            port=port,
        )

    py = _worker_python()
    mode = "mock" if backend == "mock" else "real"
    argv = [
        py,
        "-m",
        "gpu_mux.backends.multimodal_worker",
        "--host",
        host,
        "--port",
        str(port),
        "--model-id",
        model_id,
        "--source-uri",
        uri,
        "--pipeline-tag",
        pipe,
        "--artifact-format",
        fmt,
        "--vram-quota-mb",
        str(vram_quota_mb),
        "--total-gpu-vram-mb",
        str(max(1, total_gpu_vram_mb)),
        "--mode",
        mode,
    ]
    return WorkerLaunchSpec(
        backend_kind="mock" if mode == "mock" else f"multimodal:{fmt}:{pipe}",
        argv=tuple(argv),
        env=env,
        health_url=f"http://{host}:{port}/health",
        port=port,
    )
