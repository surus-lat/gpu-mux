# gpu-mux

Fractional GPU lease scheduler (**Best-Fit VRAM bin-packing**) and multi-endpoint bare-metal GPU appliance specification over `llm.asm`, built as a zero-dependency library and runtime contract for [`surus-lat/nubecita`](https://github.com/surus-lat/nubecita).

---

## Motivation

In conventional single-tenant VFIO passthrough orchestration, deploying a small 1.5 GB model onto a node with an 8 GB GPU and a 24 GB GPU under a *Worst-Fit* heuristic (`vram_mb - estimated_vram_mb`) claims the 24 GB GPU and locks the entire PCIe function to a single VM. Meanwhile, bare-metal inference engines (`llm.asm/00-engine/baremetal`) assume a single static model loaded before `ExitBootServices()`, a bump-only GDDR6X allocator with no `free()`, and greedy KV-cache allocation consuming 100% of remaining VRAM.

`gpu-mux` solves both layers cleanly by decoupling **physical PCIe ownership** from **logical model serving**:

1. **Control-Plane Scheduler (`src/gpu_mux/`)**:
   - Separates a **`GpuHostLease`** (1 VM or container runtime owning 1 physical GPU via VFIO/passthrough) from an **`EndpointSlot`** ($N$ logical model endpoints multiplexed inside an active lease).
   - Replaces Worst-Fit selection with **3-tier Best-Fit placement**:
     1. **CPU-first threshold**: Small models (`<= 2048 MB`, configurable) route first to zero-disk bare-metal CPU runtimes (`llm-asm-cpu-os`) when vCPU/RAM headroom permits, preserving scarce GPU VRAM for larger workloads.
     2. **Active Lease Reuse (Best-Fit Bin-Packing)**: Reuses an already-booted `GpuHostLease` with the *smallest sufficient free allocatable VRAM* (`free_allocatable_vram_mb >= slot_quota_mb`), spawning a new endpoint in milliseconds via the appliance HTTP control plane without rebooting OVMF/GSP-RM.
     3. **New Lease Provisioning (Best-Fit Physical GPU)**: When no active lease fits, boots a new `GpuHostLease` on the compatible idle GPU that leaves the *minimum residual VRAM*, keeping larger GPUs free for large models.
   - Deterministic **VRAM quota accounting** (`weights + kv_cache + scratch + gmmu_guard`) and **idle lease reclamation** once all slots drain.

2. **Bare-Metal Multi-Endpoint Appliance Contract (`docs/BAREMETAL_APPLIANCE_SPEC.md` & `schemas/appliance-admin-openapi.yaml`)**:
   - **A. Tagged 2 MiB GDDR6X Page Allocator**: Replaces bump-only `bm_gpu_alloc` in `gmmu_v2.asm` / `hal/gpu_ops.inc` with a bitmap + `uint8_t owner[MAX_2MB_PAGES]` table (`alloc_tagged`, `free_slot`) and explicit per-slot `vram_quota_bytes` instead of greedy `ENV_VRAM_FREE` auto-sizing.
   - **B. Post-`ExitBootServices` Weight Streaming**: Streams `ASMLGGUF` / GGUF chunks over `PUT /admin/slots/{slot_id}/weights` into ring-0 PCIe DMA staging (`q35_syspool_pa`) -> copy engine `0xC7B5` into slot-owned GDDR6X pages (with optional `virtio-blk` hotplug fallback).
   - **C. PIC/PIE Multi-Slot Engine Bridges**: Eliminates fixed virtual address `0x400000` in `bm_qwen35_main.asm`, passing `rdi = slot_ctx_ptr` across `endpoint_slots[MAX_SLOTS]` (`MAX_SLOTS = 8`) while sharing read-only SASS kernel pages (`m3_vram_code`).
   - **D. Two-Phase Compute Multiplexing**:
     - *Phase 1*: Cooperative single-token decode / chunked prefill round-robin across active slots over compute channel `0xC7C0`.
     - *Phase 2*: Port of `00-engine/runtime/scheduler/scheduler.asm` (`sb_create`, `sb_plan`, `sb_complete`, 16-token KV pages, FNV-1a radix prefix cache) to ring-0 per-slot arenas.
   - **E. Authenticated Admin & OpenAI Multi-Slot Router**: Ring-0 HTTP endpoints (`GET /admin/status`, `POST /admin/endpoints`, `PUT /admin/slots/{slot_id}/weights`, `DELETE /admin/endpoints/{slot_id}`) and request dispatch by `model` or `X-Endpoint-Id` header in `net/http_openai.inc`.

---

> **Ring-0 implementation status (M1 control plane + M3 self-evolution):** see [`docs/RING0_MUX_STATUS.md`](docs/RING0_MUX_STATUS.md) — vendored `00-engine/baremetal` NASM tree, tagged 2 MiB slot allocator, authenticated `/admin/*` + multi-slot `/v1/*` router in Ring 0, uasm hot-reload apps with #PF/#UD trap recovery, and the diskless `BOOTX64_GPUMUX.EFI` (OVMF-verified). `make -C 00-engine/baremetal gpumux-verify gpumux-efi`.

## Architecture Overview

```
                     nubecita Control Plane
                               │
                 BestFitLeasePlanner.plan_endpoint()
                               │
        ┌──────────────────────┼──────────────────────┐
        ▼                      ▼                      ▼
  [<= 2048 MB]         [Reuse Active Lease]    [Boot New Lease]
llm-asm-cpu-os       POST /admin/endpoints    NodeDriver.launch()
(Multiboot ELF)      PUT  /admin/slots/N/wts  VFIO GPU Passthrough
                               │                      │
                               └──────────┬───────────┘
                                          ▼
                   ┌──────────────────────────────────────────────┐
                   │   GpuHostLease (1 VM = 1 Physical VFIO GPU)  │
                   │   llm.asm Bare-Metal Multi-Endpoint Engine   │
                   ├──────────────────────────────────────────────┤
                   │ Shared Read-Only: GSP-RM + GMMU + SASS Code  │
                   ├──────────────┬───────────────┬───────────────┤
                   │  Slot 0      │  Slot 1       │  Free GDDR6X  │
                   │  Qwen3-8B    │  Embed-0.6B   │  2 MiB Pages  │
                   │  Quota: 7 GB │  Quota: 1 GB  │  (Available)  │
                   └──────────────┴───────────────┴───────────────┘
```

---

## Repository Layout

| Path | Description |
|------|-------------|
| `src/gpu_mux/contracts.py` | Pure-stdlib frozen dataclasses & structural protocols (`GpuHostLease`, `EndpointSlot`, `SlotQuota`, `LeaseAllocationPlan`), 100% duck-type compatible with `nubecita.runtimes.contracts`. |
| `src/gpu_mux/planner.py` | `BestFitLeasePlanner`: CPU-first routing, active-lease Best-Fit bin-packing, new-lease Best-Fit GPU selection, and idle lease eviction. |
| `schemas/appliance-admin-openapi.yaml` | OpenAPI 3.1 specification for the bare-metal / microVM multi-endpoint appliance admin & OpenAI data-plane APIs. |
| `docs/REQUIREMENTS.md` | Complete functional (`FR-01`..`FR-18`) and non-functional (`NFR-01`..`NFR-08`) specification and acceptance criteria. |
| `docs/SCHEDULER_SPEC.md` | Mathematical formulation and state machine for `GpuHostLease`, VRAM accounting, Best-Fit scoring, fragmentation handling, and failure recovery. |
| `docs/BAREMETAL_APPLIANCE_SPEC.md` | Low-level x86-64 / GA10x hardware & assembly specification for `llm.asm/00-engine/baremetal` subsystems A through E. |
| `docs/ROADMAP.md` | Phased delivery milestones (`M0` through `M4`) and integration gates with `nubecita`. |
| `tests/test_planner.py` | Stdlib `unittest` suite covering Best-Fit vs Worst-Fit, multi-slot packing, CPU-first offload, quota calculation, and lease GC. |

---

## Quickstart & Integration with `nubecita`

`gpu-mux` uses **zero third-party runtime dependencies** (Python `>=3.10` stdlib only) so `nubecita` can vendor or install it directly via `requirements.txt`:

```txt
gpu-mux @ git+https://github.com/surus-lat/gpu-mux.git@main
```

### Example Usage

```python
from gpu_mux import BestFitLeasePlanner, LeasePolicy
from nubecita.runtimes.contracts import default_engine_registry

planner = BestFitLeasePlanner(
    registry=default_engine_registry(),
    policy=LeasePolicy(cpu_first_max_mb=2048, lease_vram_reserve_mb=768),
)

decision = planner.plan_endpoint(
    endpoint_id="ep-qwen-coder",
    model=model_manifest,
    nodes=cluster_nodes,
    active_leases=current_leases,
)

if decision.action == "reuse_lease":
    # Attach slot via POST /admin/endpoints + PUT /admin/slots/{slot_id}/weights
    print(decision.lease.lease_id, decision.slot.slot_id, decision.slot.quota.total_mb)
elif decision.action == "boot_lease":
    # Provision VM via NodeDriver using decision.runtime_plan.launch_spec, then allocate Slot 0
    print(decision.runtime_plan.node_id, decision.runtime_plan.accelerator.model)
elif decision.action == "boot_cpu_standalone":
    # Offload small model to bare-metal CPU runtime, preserving GPUs
    print(decision.runtime_plan.engine_id, decision.runtime_plan.node_id)
```

### Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## License

MIT License — Copyright (c) 2026 Universidad Nacional de Río Negro (UNRN) & SURUS.
