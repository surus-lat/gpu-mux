# Implementation Roadmap

`gpu-mux` is delivered in five incremental milestones (`M0`–`M4`) combining immediate bare-metal multi-endpoint GPU multiplexing across all `dl-catalog` modalities with the ring-0 `llm.asm` appliance track.

---

## M0 — Contracts, Best-Fit Lease Planner & OpenAPI Spec (Completed)
- **Scope**:
  - Pure-stdlib `gpu_mux` Python package (`contracts.py`, `planner.py`) compatible 1:1 with `nubecita.runtimes.contracts`.
  - CPU-first offload (`<= 2048 MiB`), active lease Best-Fit bin-packing, new lease Best-Fit physical GPU selection, 2 MiB-aligned `SlotQuota`, and idle lease eviction.
  - OpenAPI 3.1 appliance control-plane & multi-slot routing specification (`schemas/appliance-admin-openapi.yaml`).
- **Status**: Merged (`v0.1.0`).

## M1 — Bare-Metal Multimodal Multi-Endpoint Runtime & CLI (Completed)
- **Scope**:
  - Production bare-metal daemon (`gpu-mux serve`), CLI (`status`, `up`, `down`, `plan`), and `systemd` unit implementing `schemas/appliance-admin-openapi.yaml` directly on bare-metal Linux hosts.
  - Co-residency of `>1` concurrent endpoints per physical GPU across all 8 `dl-catalog` domains (`llm-chat`, `code`, `vlm`, `ocr`, `embeddings`, `asr`, `tts`, `image-gen`) and 5 artifact formats (`gguf`, `safetensors`, `diffusers`, `onnx`, `asmbin`).
  - Per-slot `CUDA_VISIBLE_DEVICES` isolation + VRAM quota enforcement (`torch.cuda.set_per_process_memory_fraction`, `vllm --gpu-memory-utilization`, `llama-server`), SHA-256 verified `PUT /admin/slots/{slot_id}/weights`, and NVRM kernel ABI safety gating for raw `/dev/nvidia*` engines.
- **Status**: Implemented & verified on bare-metal multi-GPU hardware (`v0.2.0`).

## M2 — Bare-Metal Ring-0 Subsystem A + B (Tagged 2 MiB GMMU & HTTP DMA Loader)
- **Scope**:
  - Implement `vram_page_bitmap` + `vram_page_owner[32768]` + per-slot 64 GiB GMMU virtual apertures in `gmmu_v2.asm` and `hal/gpu_ops.inc` (`alloc_tagged`, `free_owner`).
  - Implement post-`ExitBootServices()` `PUT /admin/slots/{slot_id}/weights` over `4 x 16 MiB` `q35_syspool_pa` bounce buffers -> GA10x copy engine `0xC7B5` + SHA-NI SHA-256 verification.
- **Exit Gate**: 1,000 allocate -> stream weights -> verify -> `DELETE` cycles on bare-metal UEFI with zero leaked 2 MiB pages (`NFR-03`).

## M3 — Bare-Metal Ring-0 Subsystem C + D (Phase 1) + E (Multi-Slot Ring-0 Inference)
- **Scope**:
  - Convert `bm_qwen35_main.asm` and dense `qwen3` bridge to `default rel` PIC with explicit `rdi = slot_ctx_ptr` over `endpoint_slots[8]` and shared `m3_vram_code`.
  - Cooperative round-robin `prefill_chunk(128)` + single-step `decode_step` scheduler on compute channel `0xC7C0`.
  - Ring-0 `/admin/*` bearer auth + `X-Endpoint-Id` / `model` routing in `net/http_openai.inc`.
- **Exit Gate**: Simultaneous streaming chat on Slot 0 and Slot 1 inside a single bare-metal VM with decode jitter `<= 35 ms` (`NFR-05`).

## M4 — Bare-Metal Ring-0 Subsystem D (Phase 2: Paged KV & Prefix Sharing)
- **Scope**:
  - Port `00-engine/runtime/scheduler/scheduler.asm` (`sb_create`, `sb_plan`, `sb_complete`, 16-token KV pages, FNV-1a radix prefix cache) to static ring-0 per-slot arenas.
  - Multi-request continuous batching within each `EndpointSlot`.
- **Exit Gate**: `>= 3x` concurrent SSE throughput on shared system prompts with zero dynamic host heap fragmentation.
