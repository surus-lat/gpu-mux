# gpu-mux

Bare-metal multi-endpoint GPU multiplexer (**`>1` concurrent endpoints per physical GPU**), **Best-Fit VRAM lease scheduler**, and OpenAI-compatible multimodal router across every model domain in `dl-catalog`, built with a zero-dependency core contract compatible 1:1 with [`surus-lat/nubecita`](https://github.com/surus-lat/nubecita).

---

## Capabilities

1. **Multi-Endpoint Co-Residency per Physical GPU (`src/gpu_mux/supervisor.py`, `src/gpu_mux/backends/`)**:
   - Packs up to `max_slots` isolated model worker subprocesses onto a single physical GPU (`GpuHostLease` -> `EndpointSlot[0..N-1]`).
   - Enforces per-slot GPU isolation and hard VRAM caps via `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES`, `torch.cuda.set_per_process_memory_fraction`, `vllm --gpu-memory-utilization`, and `llama-server` slot sizing.
   - Supports hot-adding (`POST /admin/endpoints`), SHA-256 weight streaming (`PUT /admin/slots/{slot_id}/weights`), and hot-removing (`DELETE /admin/endpoints/{endpoint_id}`) individual endpoints with zero interruption to sibling endpoints sharing the same GPU.

2. **Full `dl-catalog` Modality & Artifact Coverage (`src/gpu_mux/catalog.py`)**:
   - **8 Domains**: `llm-chat` (`text-generation`), `code` (`text-generation`), `vlm` (`image-text-to-text`), `ocr` (`image-to-text`), `embeddings` (`feature-extraction`), `asr` (`automatic-speech-recognition`), `tts` (`text-to-speech`), and `image-gen` (`text-to-image`).
   - **5 Artifact Formats**: `gguf` (`llama-server`), `safetensors` (`vllm` / `transformers`), `diffusers` (`DiffusionPipeline`), `onnx` (`onnxruntime-gpu`), and `asmbin` (`llm.asm` bare-metal / NVRM ABI-gated).
   - **Size Tiers**: `0-3B` through `70B+`, including multi-GPU tensor-parallel (`SlotQuota.per_gpu_mb()`) placement when `min_gpus > 1`.

3. **Three-Stage Best-Fit Lease Planner (`src/gpu_mux/planner.py`)**:
   - **Stage 1 — CPU-first threshold**: Optional offload of ultra-small text models (`<= 2048 MiB`) to CPU runtimes when host CPU/RAM headroom permits.
   - **Stage 2 — Active Lease Reuse (Best-Fit Bin-Packing)**: Packs incoming endpoints into the active `GpuHostLease` with the smallest sufficient `free_allocatable_vram_mb` that supports the model's `pipeline_tag` and `artifact_format`.
   - **Stage 3 — New Lease Provisioning (Best-Fit Physical GPU)**: Claims the idle GPU(s) leaving minimal residual VRAM, keeping larger GPUs free for large models.

4. **Unified Control-Plane (`/admin/*`) & Multimodal OpenAI Router (`/v1/*`) (`src/gpu_mux/server.py`)**:
   - Control-plane: `GET /health`, `GET /admin/status`, `POST /admin/endpoints`, `PUT /admin/slots/{slot_id}/weights`, `DELETE /admin/endpoints/{endpoint_id}`.
   - Data-plane: `GET /v1/models`, `POST /v1/chat/completions` (JSON + SSE `stream: true` + multimodal `image_url`), `POST /v1/embeddings`, `POST /v1/audio/transcriptions` (multipart WAV + JSON), `POST /v1/audio/speech` (`audio/wav`), `POST /v1/images/generations`.
   - Routes requests by `X-Endpoint-Id` header, `model` field, or automatic modality pipeline matching.

---

## Supported `dl-catalog` Domains

| `dl-catalog` Domain | Pipeline Tag | Artifact Formats | Worker Backends | OpenAI Route |
|---------------------|--------------|------------------|-----------------|--------------|
| `llm-chat` | `text-generation` | `gguf`, `safetensors`, `onnx`, `asmbin` | `llamacpp`, `vllm`, `transformers`, `onnx`, `llm-asm` | `POST /v1/chat/completions` |
| `code` | `text-generation` | `gguf`, `safetensors` | `llamacpp`, `vllm`, `transformers` | `POST /v1/chat/completions` |
| `vlm` | `image-text-to-text` | `gguf` (`+mmproj`), `safetensors` | `llamacpp`, `vllm`, `transformers` | `POST /v1/chat/completions` |
| `ocr` | `image-to-text` | `safetensors`, `onnx` | `vllm`, `transformers`, `onnx` | `POST /v1/chat/completions` |
| `embeddings` | `feature-extraction` | `gguf`, `safetensors`, `onnx` | `llamacpp`, `vllm`, `transformers`, `onnx` | `POST /v1/embeddings` |
| `asr` | `automatic-speech-recognition` | `safetensors`, `onnx` | `transformers`, `onnx` | `POST /v1/audio/transcriptions` |
| `tts` | `text-to-speech` | `safetensors`, `onnx` | `transformers`, `onnx` | `POST /v1/audio/speech` |
| `image-gen` | `text-to-image` | `diffusers`, `safetensors` | `diffusers` | `POST /v1/images/generations` |

---

## Bare-Metal Quickstart

### 1. Install

Core scheduler, control-plane, CLI, and `llama-server` orchestration require **zero third-party Python packages** (Python `>=3.10` stdlib only):

```bash
pip install -e .
# Optional in-process GPU runners (or point GPU_MUX_WORKER_PYTHON at an existing GPU venv):
pip install -e ".[torch,diffusers,onnx,vllm]"
```

### 2. Start the Bare-Metal Multiplexer Daemon

```bash
# Manage all host GPUs (or pin specific GPUs, e.g. --gpus 0,1)
gpu-mux serve --host 0.0.0.0 --port 18080 --gpus all --max-slots 8
```

### 3. Co-Locate Multiple Model Types on a Single Physical GPU

```bash
# Slot 0: GGUF Embeddings via llama-server (2 GiB quota on GPU 0)
gpu-mux up --endpoint-id ep-embed \
  --model google/embeddinggemma-300m \
  --source-uri /models/embeddinggemma.gguf \
  --pipeline-tag feature-extraction \
  --artifact-format gguf \
  --vram-mb 2048 --gpu 0

# Slot 1: Safetensors Chat LLM on the SAME physical GPU (3 GiB quota on GPU 0)
gpu-mux up --endpoint-id ep-chat \
  --model Qwen/Qwen3-0.6B \
  --pipeline-tag text-generation \
  --artifact-format safetensors \
  --vram-mb 3072 --gpu 0

# Slot 2: Safetensors ASR on the SAME physical GPU (3 GiB quota on GPU 0)
gpu-mux up --endpoint-id ep-asr \
  --model facebook/wav2vec2-base-960h \
  --pipeline-tag automatic-speech-recognition \
  --artifact-format safetensors \
  --vram-mb 3072 --gpu 0

# Inspect active leases, per-slot VRAM quotas, and live hardware telemetry
gpu-mux status --url http://127.0.0.1:18080
```

### 4. Query Multiplexed OpenAI Endpoints

```bash
curl -s http://127.0.0.1:18080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"google/embeddinggemma-300m","input":"bare-metal gpu multiplexing"}'

curl -s http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"Hello!"}],"max_tokens":32}'

curl -s http://127.0.0.1:18080/v1/audio/transcriptions \
  -F "model=facebook/wav2vec2-base-960h" \
  -F "file=@sample.wav"
```

---

## Repository Layout

| Path | Description |
|------|-------------|
| `src/gpu_mux/contracts.py` | Pure-stdlib frozen dataclasses & structural protocols (`GpuHostLease`, `EndpointSlot`, `SlotQuota`, `PIPELINE_TO_OPENAI_ROUTE`), duck-type compatible with `nubecita.runtimes.contracts`. |
| `src/gpu_mux/planner.py` | `BestFitLeasePlanner`: CPU-first offload, active-lease Best-Fit bin-packing with `pipeline_tag` filtering, multi-GPU TP sharding, and idle lease GC. |
| `src/gpu_mux/catalog.py` | `ModelSpec`, `build_model_spec()`, and `BaremetalEngineRegistry` covering all 8 `dl-catalog` domains and NVRM ABI safety checks. |
| `src/gpu_mux/probe.py` | Bare-metal `nvidia-smi` GPU discovery, `/proc/driver/nvidia/version` NVRM ABI gate, port allocator, and HTTP/serial readiness probes. |
| `src/gpu_mux/supervisor.py` | `GpuMuxSupervisor` managing per-GPU leases, isolated worker subprocesses, and SHA-256 weight uploads. |
| `src/gpu_mux/server.py` | Threaded `/admin/*` control-plane and `/v1/*` HTTP/SSE/multipart OpenAI router. |
| `src/gpu_mux/backends/` | Per-slot runners (`llamacpp`, `vllm`, `transformers`, `diffusers`, `onnx`, `llm-asm`). |
| `src/gpu_mux/cli.py` | `gpu-mux` CLI (`serve`, `status`, `up`, `down`, `plan`). |
| `systemd/gpu-mux.service` | Bare-metal Linux `systemd` service unit. |
| `schemas/appliance-admin-openapi.yaml` | OpenAPI 3.1 control-plane & multimodal data-plane contract. |
| `docs/` | Requirements (`FR-01`..`FR-18`), scheduler formulation, ring-0 `llm.asm` bare-metal spec, and roadmap. |

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## License

MIT License — Copyright (c) 2026 Universidad Nacional de Río Negro (UNRN) & SURUS.
