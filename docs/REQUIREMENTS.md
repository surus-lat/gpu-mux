# Functional & Non-Functional Requirements

This document captures the authoritative requirements for `gpu-mux` as the GPU lease scheduler and multi-endpoint bare-metal serving contract consumed by [`surus-lat/nubecita`](https://github.com/surus-lat/nubecita).

---

## 1. Problem Statement

1. **Physical VFIO Exclusivity vs. Fractional VRAM Demand**:
   A physical PCIe GPU passed through via VFIO (`passthrough_pci`) can belong to at most **one** guest VM (`ComputeLaunchSpec`) at a time. Without an explicit lease abstraction, each `POST /endpoints` call in `nubecita` locks an entire physical GPU to a single model endpoint.
2. **Worst-Fit GPU Waste**:
   `RuntimePlanner.select()` in `nubecita` previously scored candidate accelerators using `score = (is_local, acc.vram_mb - model.estimated_vram_mb, n.free_ram_mb)` sorted descending — i.e., **Worst-Fit**. Deploying a 1.5 GB model onto a host with an 8 GB GPU and a 24 GB GPU claimed the 24 GB GPU, blocking subsequent 14B/32B deployments.
3. **Single-Tenant Bare-Metal Assumptions in `llm.asm`**:
   Upstream `llm.asm/00-engine/baremetal/` assumes:
   - Bump-only GDDR6X allocation (`bm_gpu_alloc` in `ga10x_qwen35.inc` / `gmmu_v2.asm`) with no per-slot ownership or deallocation.
   - Pre-`ExitBootServices()` weight loading via UEFI `EFI_BLOCK_IO_PROTOCOL` only.
   - Fixed link virtual address (`0x400000`) and singleton global state in `bm_qwen35_main.asm` and `hal/llm_ops.inc`.
   - Greedy KV-cache sizing consuming 100% of remaining `ENV_VRAM_FREE` for a single 64K context.
   - Single-model routing in `net/http_openai.inc` (`http_gen_fn`).

---

## 2. Functional Requirements — Control Plane & Lease Scheduler

| ID | Requirement | Priority |
|----|-------------|----------|
| **FR-01** | **Two-Level Resource Model**: Separate physical GPU ownership (`GpuHostLease`: 1 guest VM or container runtime bound to `1..K` physical GPUs on a `node_id`) from logical model endpoints (`EndpointSlot`: 1 loaded model + KV arena + OpenAI route inside a lease). | P0 |
| **FR-02** | **CPU-First Threshold**: Models with `estimated_vram_mb <= cpu_first_max_mb` (default `2048` MiB) MUST prefer eligible bare-metal/CPU runtimes (e.g., `llm-asm-cpu-os`) when node vCPU/RAM headroom permits and no GPU-only engine is explicitly requested. | P0 |
| **FR-03** | **Active Lease Reuse (Best-Fit Bin-Packing)**: Before booting a new VM/container, the planner MUST inspect all `READY` multi-endpoint leases compatible with the model and select the lease with the **minimum sufficient `free_allocatable_vram_mb`** (`free_allocatable_vram_mb >= slot_quota.total_mb`) and available slot capacity (`len(slots) < max_slots`). | P0 |
| **FR-04** | **New Lease Provisioning (Best-Fit Physical GPU)**: When no active lease can host the model, the planner MUST select the compatible idle GPU that leaves the **minimum non-negative residual VRAM** (`allocatable_vram_mb - slot_quota.total_mb`), breaking ties by local-node preference and free host RAM. | P0 |
| **FR-05** | **Explicit Slot VRAM Quota**: Every `EndpointSlot` MUST carry an explicit `SlotQuota` aligned to 2 MiB GDDR6X pages: `weights_mb + kv_cache_mb + scratch_mb + gmmu_guard_mb`. Greedy full-card KV allocation is prohibited on multi-slot leases. | P0 |
| **FR-06** | **PCIe Exclusivity Enforcement**: Any `(node_id, pcie_addr)` claimed by a non-terminated `GpuHostLease` MUST be excluded from candidate accelerators for new leases until the lease transitions to `RELEASED`. | P0 |
| **FR-07** | **Idle Lease Reclamation**: Leases with `len(active_slots) == 0` past `idle_ttl_seconds` (default `300s`), or under preemption for a large multi-GB model that needs the underlying physical GPU, MUST be eligible for deterministic teardown (`reclaimable_leases`). | P1 |
| **FR-08** | **Multi-GPU Tensor/Pipeline Lease Support**: Models with `min_gpus > 1` MUST claim an atomic multi-GPU `GpuHostLease` (`exclusive=True` when `slot_quota` spans multiple devices) using compatible same-vendor GPUs on the same node. | P1 |
| **FR-09** | **1:1 `nubecita` Contract Compatibility**: All scheduler inputs (`ModelManifest`, `AcceleratorSpec`, `EngineCapability`, `NodeRuntimeView`) MUST interoperate via structural typing (`typing.Protocol`) with `nubecita.runtimes.contracts` without circular imports or third-party dependencies. | P0 |

---

## 3. Functional Requirements — Bare-Metal Appliance (`llm.asm/00-engine/baremetal`)

| ID | Requirement | Subsystem | Priority |
|----|-------------|-----------|----------|
| **FR-10** | **Tagged 2 MiB GDDR6X Page Allocator**: Extend `gmmu_v2.asm` and `hal/gpu_ops.inc` with a 2 MiB physical page bitmap + `uint8_t owner[MAX_2MB_PAGES]` (`0 = FREE`, `1..8 = slot_id`, `0xFE = SYSTEM/GSP/SASS`, `0xFF = RESERVED`) exposing `alloc_tagged(bytes, flags, slot_id)` and `free_slot(slot_id)`. | A (GMMU) | P0 |
| **FR-11** | **Bounded KV-Cache Sizing**: Replace `ENV_VRAM_FREE` greedy KV allocation in `bm_qwen35_main.asm` with `min(requested_ctx_tokens, quota_derived_max_tokens)` strictly bounded by `slot_ctx.vram_quota_bytes`. | A (GMMU) | P0 |
| **FR-12** | **Post-`ExitBootServices` Weight Loading**: Support loading model weights into an allocated slot at runtime via HTTP chunked `PUT /admin/slots/{slot_id}/weights` into host coherent bounce buffers (`q35_syspool_pa`, `4 x 16 MiB` double-buffered) copied to GDDR6X via GA10x DMA copy engine `0xC7B5` (with optional `virtio-blk` hotplug block fallback). | B (Loader) | P0 |
| **FR-13** | **SHA-256 / CRC32 Weight Verification**: Verify streamed weight payloads before transitioning a slot from `LOADING` to `READY`; on hash mismatch or connection drop, automatically invoke `free_slot(slot_id)`. | B (Loader) | P1 |
| **FR-14** | **PIC/PIE Multi-Slot Engine Context**: Compile bare-metal model bridges as position-independent code (`rel` addressing, no fixed VA `0x400000`), replacing singleton globals with `rdi = slot_ctx_ptr` over `endpoint_slots[MAX_SLOTS]` (`MAX_SLOTS = 8`) in `hal/llm_ops.inc` while sharing read-only SASS kernels (`m3_vram_code`). | C (Engine) | P0 |
| **FR-15** | **Phase 1 Cooperative Token/Chunk Multiplexing**: Multiplex active slots over compute channel `0xC7C0` via round-robin single-step decode (`decode_step`) and bounded prefill chunks (`PREFILL_CHUNK_TOKENS = 128`) so slow prefills on Slot $A$ do not starve decode TTFT/TPOT on Slot $B$. | D (Scheduler) | P0 |
| **FR-16** | **Phase 2 Ring-0 Paged KV & Prefix Cache**: Port `00-engine/runtime/scheduler/scheduler.asm` (`sb_create`, `sb_plan`, `sb_complete`, 16-token KV blocks, FNV-1a radix prefix sharing) into ring-0 per-slot KV page pools. | D (Scheduler) | P2 |
| **FR-17** | **Authenticated Admin Control Plane**: Expose `GET /admin/status`, `POST /admin/endpoints`, `PUT /admin/slots/{slot_id}/weights`, and `DELETE /admin/endpoints/{slot_id}` guarded by constant-time `Authorization: Bearer <lease_admin_token>`. | E (Net/API) | P0 |
| **FR-18** | **Multi-Slot OpenAI Routing**: Route `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, and `POST /v1/embeddings` in `net/http_openai.inc` by `X-Endpoint-Id` header or JSON `model` field to the matching `READY` `slot_id`. | E (Net/API) | P0 |

---

## 4. Non-Functional Requirements

- **NFR-01 (Zero External Python Dependencies)**: `src/gpu_mux` MUST use Python `>=3.10` standard library only, matching `nubecita/runtimes/contracts.py`.
- **NFR-02 (Deterministic Placement)**: Given identical `(model, nodes, active_leases, policy)` inputs, `BestFitLeasePlanner` MUST produce bit-identical placement plans.
- **NFR-03 (Zero VRAM Leak Across Slot Churn)**: 1,000 consecutive cycles of `POST /admin/endpoints` -> `PUT weights` -> inference -> `DELETE /admin/endpoints/{id}` MUST return `free_2mb_pages` to the exact post-boot baseline.
- **NFR-04 (2 MiB Alignment Guarantee)**: All GDDR6X allocations for weights, KV cache, and scratch arenas MUST be 2 MiB (`0x200000`) aligned to match GMMU v2 large-page PDEs and avoid TLB thrashing.
- **NFR-05 (Decode Tail-Latency Isolation)**: Under Phase 1 chunked prefill (`128` tokens/chunk), concurrent prefill on a sibling slot MUST NOT add more than `1x` chunk duration (`<= 35 ms` on 7B–8B Q4 models) to decode inter-token latency.
- **NFR-06 (Fault Containment)**: OOM, corrupt GGUF/ASMBIN header, or client disconnect on Slot $k$ MUST NOT corrupt or reset Slots $j \neq k$.
- **NFR-07 (Toolchain Reproducibility)**: Bare-metal x86-64 builds MUST remain deterministic under `nasm <= 2.15.05` with zero external C runtime (`libc`) dependencies.
- **NFR-08 (Public-Safe Repository Hygiene)**: Repository code, tests, schemas, and documentation MUST contain zero private LAN addresses, internal hostnames, credentials, or environment-specific identifiers.
