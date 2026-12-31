# gpu-mux

**Pack multiple model endpoints onto shared GPUs, with placement chosen automatically.**

`gpu-mux` is a zero-dependency Python library (Python `>=3.10`, stdlib only). It uses **Best-Fit VRAM bin-packing** to reuse existing GPU leases or choose the best idle GPU, and it can place several model endpoints on one physical GPU. Its runtime contracts integrate with [`surus-lat/nubecita`](https://github.com/surus-lat/nubecita); an advanced bare-metal appliance contract targets `llm.asm`.

> **In one sentence:** give `gpu-mux` a model, available nodes, and current leases; it returns a Best-Fit placement that has enough suitable VRAM.

## Contents

- [Start here](#start-here)
- [Concepts](#concepts)
- [How placement works](#how-placement-works)
- [Integrate with `nubecita`](#integrate-with-nubecita)
- [Bare-metal appliance](#bare-metal-appliance)
- [Repository layout](#repository-layout)
- [Running tests](#running-tests)
- [License](#license)

## Start here

### 1. Install

From a checkout:

```bash
git clone https://github.com/surus-lat/gpu-mux.git
cd gpu-mux
pip install -e .
```

To install `gpu-mux` into another project, such as `nubecita`, add it to `requirements.txt`:

```txt
gpu-mux @ git+https://github.com/surus-lat/gpu-mux.git@main
```

### 2. Run a small check

```bash
python3 -m unittest discover -s tests -v
```

No third-party runtime packages are required. The tests cover placement, multi-slot packing, CPU offload, VRAM accounting, and cleanup.

## Concepts

Start with four terms. You can use the scheduler without reading the advanced sections.

| Term | Meaning |
|------|---------|
| **`GpuHostLease`** | One VM or container runtime bound to one or more physical GPUs; a common lease has one GPU. |
| **`EndpointSlot`** | One model endpoint inside a lease. Several slots can share the same physical GPU. |
| **VRAM quota** | Memory reserved for a slot. Accounting includes `weights + kv_cache + scratch + gmmu_guard`. |
| **Best-Fit** | Choose the smallest sufficient available space, keeping larger capacity available for larger models. |

A simple analogy: a physical GPU is a room, endpoint slots are workstations inside it, and `gpu-mux` finds the smallest room that still fits instead of taking a larger room by default.

## How placement works

`BestFitLeasePlanner` checks placements in this order, from simplest to most expensive.

### 1. Reuse a small-model CPU runtime

Small models can run on a zero-disk bare-metal CPU runtime (`llm-asm-cpu-os`) when policy allows it. The default CPU-first threshold is `cpu_first_max_mb=2048`, configurable. This preserves scarce GPU VRAM for larger workloads.

### 2. Reuse an active GPU lease

If an already-booted `GpuHostLease` has enough room, `gpu-mux` adds an `EndpointSlot`; it does not reboot the GPU or its runtime.

- Required condition: `free_allocatable_vram_mb >= quota.total_mb`
- Choice: the compatible active lease with the smallest sufficient `free_allocatable_vram_mb`
- Filter: the runtime must support the model's `pipeline_tag`, `artifact_format`, and other compatibility requirements
- Action: attach a slot through the appliance HTTP control plane when available
- In milliseconds when supported: no need to reboot OVMF/GSP-RM

### 3. Boot a new GPU lease

If no active lease fits, `gpu-mux` chooses a compatible idle GPU for a new lease.

- Choice: the GPU that leaves minimum residual VRAM
- Benefit: keep larger GPUs free for larger models
- Support: multi-GPU tensor-parallel placement when `min_gpus > 1`

### Cleanup

VRAM is tracked per slot. An idle `GpuHostLease` can be reclaimed when all its slots drain.

## Integrate with `nubecita`

### Install and configure

```python
from gpu_mux import BestFitLeasePlanner, LeasePolicy
from nubecita.runtimes.contracts import default_engine_registry

planner = BestFitLeasePlanner(
    registry=default_engine_registry(),
    policy=LeasePolicy(cpu_first_max_mb=2048, baremetal_system_reserve_mb=768),
)
```

### Ask for a placement

`model_manifest`, `cluster_nodes`, and `current_leases` are your existing model, hardware, and lease records. Their exact shape comes from `nubecita`.

```python
decision = planner.plan_endpoint(
    endpoint_id="ep-qwen-coder",
    model=model_manifest,
    nodes=cluster_nodes,
    active_leases=current_leases,
)
```

### Handle the result

```python
if decision.action == "reuse_lease":
    assert decision.lease is not None
    assert decision.slot is not None
    # Attach slot via POST /admin/endpoints + PUT /admin/slots/{slot_id}/weights
    print(decision.lease.lease_id, decision.slot.slot_id, decision.slot.quota.total_mb)
elif decision.action == "boot_lease":
    assert decision.lease is not None
    assert decision.slot is not None
    # Provision a VM/container on `node_id` with `engine_id` + `accelerators`; Slot 0 is reserved.
    print(decision.lease.lease_id, decision.node_id, decision.engine_id)
    print([accelerator.model for accelerator in decision.accelerators])
elif decision.action == "boot_cpu_standalone":
    # Offload a small model to a bare-metal CPU runtime, preserving GPUs
    print(decision.node_id, decision.engine_id)
```

| `decision.action` | What happens next |
|-------------------|-------------------|
| `reuse_lease` | Attach `slot` to `lease`; upload its weights; `slot.slot_id` identifies the new slot. |
| `boot_lease` | Provision a VM/container on `node_id` with `engine_id` + `accelerators`; Slot 0 is reserved in `slot`. Release `evict_lease_ids` first if non-empty. |
| `boot_cpu_standalone` | Start CPU runtime `engine_id` on `node_id`. |

## Bare-metal appliance

This section is optional unless you are implementing or inspecting the low-level appliance, not just using `BestFitLeasePlanner`.

The multi-endpoint contract is in [`docs/BAREMETAL_APPLIANCE_SPEC.md`](docs/BAREMETAL_APPLIANCE_SPEC.md). The API schema is [`schemas/appliance-admin-openapi.yaml`](schemas/appliance-admin-openapi.yaml). Requirements and acceptance criteria are in [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md); scheduler details are in [`docs/SCHEDULER_SPEC.md`](docs/SCHEDULER_SPEC.md).

### What the appliance adds

| Area | What it means |
|------|---------------|
| **A. Tagged 2 MiB GDDR6X page allocator** | Replace bump-only `bm_gpu_alloc` in `gmmu_v2.asm` / `hal/gpu_ops.inc` with a bitmap plus `uint8_t owner[MAX_2MB_PAGES]`; provide `alloc_tagged`, `free_slot`, explicit per-slot `vram_quota_bytes`, and no greedy `ENV_VRAM_FREE` auto-sizing. |
| **B. Post-`ExitBootServices` weight streaming** | Stream `ASMLGGUF` / GGUF chunks over `PUT /admin/slots/{slot_id}/weights` into ring-0 PCIe DMA staging (`q35_syspool_pa`), then copy into slot-owned GDDR6X pages with copy engine `0xC7B5`. Optional `virtio-blk` hotplug can serve as a fallback. |
| **C. PIC/PIE multi-slot engine bridges** | Remove fixed virtual address `0x400000` in `bm_qwen35_main.asm`; pass `rdi = slot_ctx_ptr` across `endpoint_slots[MAX_SLOTS]` (`MAX_SLOTS = 8`) while sharing read-only SASS kernel pages (`m3_vram_code`). |
| **D. Two-phase compute multiplexing** | **Phase 1:** cooperative single-token decode / chunked prefill round-robin across active slots over compute channel `0xC7C0`. **Phase 2:** port `sb_create`, `sb_plan`, `sb_complete`, 16-token KV pages, and FNV-1a radix prefix cache from `00-engine/runtime/scheduler/scheduler.asm` to ring-0 per-slot arenas. |
| **E. Authenticated admin + OpenAI multi-slot router** | Add `GET /admin/status`, `POST /admin/endpoints`, `PUT /admin/slots/{slot_id}/weights`, `DELETE /admin/endpoints/{slot_id}`; dispatch requests by `model` or `X-Endpoint-Id` header. |

The contrast with conventional single-tenant GPU passthrough is capacity: conventional setups often reserve a whole GPU per workload; `gpu-mux` separates **physical PCIe ownership** from **logical model serving** and packs logical endpoints inside active leases.

### Bare-metal context

Some `llm.asm` bare-metal runtimes assume one static model is loaded before `ExitBootServices()`, use a bump-only GDDR6X allocator with no `free()`, and let KV cache consume available VRAM. The appliance contract above describes the changes needed for co-residency and isolation; it does not mean every simpler backend already supports those features.

### Ring-0 implementation status

Current status (**M0–M4 hardware-verified on physical RTX 3090, 3-endpoint co-resident UEFI appliance**): see [`docs/RING0_MUX_STATUS.md`](docs/RING0_MUX_STATUS.md) and [`docs/MULTI_MODEL_BATCHING.md`](docs/MULTI_MODEL_BATCHING.md).

- **Pure Ring-0 UEFI + SM86 SASS (`BOOTX64_QWEN35.EFI` / `BOOTX64_GPUMUX.EFI`)**: zero Linux, zero CUDA, zero `nvidia.ko`, zero libc; GSP-RM `610.43.02`, GMMU v2 tagged 2 MiB allocator (`12288` pages on 24 GiB GDDR6X), and `uasm` hot-reload with `#UD/#GP/#PF` trap recovery.
- **3 distinct architectures co-resident on one GPU (`gpumux-full.iso`, `2.9 GiB`)**:
  1. `ibm-granite/granite-docling-v2-2b` (`POST /v1/chat/completions`, text + ViT/DeepStack vision `image_url` OCR)
  2. `Qwen3.5-0.8B` (`POST /v1/chat/completions`, hybrid Gated-DeltaNet + attention, cross-arch VRAM pointer swap + 16-token cooperative interleave)
  3. `CohereLabs/cohere-transcribe-2.0` (`POST /v1/audio/transcriptions`, 48-layer conformer + 8-layer cross-attn decoder, multi-hour D7 sliding-window & `X-Audio-Reset` session streaming)
- **Measured hardware telemetry (RTX 3090)**: cold UEFI boot to `/health 200` in `28.0–30.1 s`; pre/post-ASR chat `0.11–0.15 s`; `en035.wav` ASR in `2.24 s` and 16.5 s 8-window `mseb773.wav` in `19.98 s` (`0` QMD L2 resubmit stalls via 8 MiB PA sub-offset rotation + GMMU TLB dirty-gating); constant `free_pages_2mb = 11904` across sequential, concurrent 3-endpoint, and multi-chunk D7 workloads.

```bash
make -C 00-engine/baremetal gpumux-verify gpumux-efi
```

### Upstream `llm.asm` sync and verified performance reference

The Ring-0 tree vendors [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) (MIT) under `00-engine/` with upstream relative paths intact. Latest upstream sync: **`eed379c` (#654)** — SM86 read barriers (`RB120`/`WB120`) are now emitted unconditionally for memory instructions whose registers are read by decoupled pipes (SM86 also needs this; previously a no-op, an SM86 `Xid 31` hazard with concurrent kernels). The sync brought `dense/audit_sass.py`, `multi-arch/audit.py`, SM86 hazard tests and exact-match base kernels; 6 pure-annotation macros were ported into locally diverged `qwen35-moe` sources after confirming instruction identity, and the 2 early waits the updated audit flagged were fixed (rope load stall in `kernels_decode.asm`, `S_S2R` stall in `kernels_dp4a.asm`). Upstream commits that depend on wide-batch / Qwen4 kernels absent from this vendored snapshot (`8528118` PagedAttention, `7e0511d` IQ4_XS route grouping, `84063e6` Qwen4 GDN/PLE/QSA checkpointing, `a1bd9cb` MTP verify Q/K normalization) or target other architectures (`b17beaa` SM50 Maxwell, `796c74b` AMD Navi23) were reviewed and not pulled.

Upstream `README.md` **`## Verified Bare-Metal Performance`** (unchanged since `1313f42`) measures single-model RTX 3090 baselines on the upstream engine (zero Linux / zero CUDA / zero `nvidia.ko`):

| Model / mode (upstream) | Measured result |
|---|---:|
| `Qwen4-35B-A3B` `UD-IQ4_XS` + 11 GiB PLE/MTP, 64K FP16 KV | `22,398 / 24,576 MiB`; decode `145–153.5 tok/s` (`134.8` @12.2K); `pp512 3,093 tok/s`; `26,641` SM86 slots, `0` violations |
| `Qwen3.5-35B-A3B` `Q4_K_M` (65,536 ctx, bare-metal UEFI) | decode `194–226 tok/s` |
| `Qwen3-0.6B` `Q8_0` (4,096 ctx, bare-metal UEFI) | decode `711.3 tok/s` |
| `Qwen3.5-35B-A3B` `Q4_K_M` (Linux static ELF) | `pp512 5,609.5 tok/s`; `tg64 224.55 tok/s` |
| `Qwen3.5-0.8B` `Q8_0` (Linux static ELF, 8,192+ ctx) | `pp512 28,935.6 tok/s`; `tg64 696.83 tok/s` |

These are upstream single-model engine benchmarks (Q8/IQ4/35B-class; Linux-static comparison rows noted); they are a performance reference and are **not directly comparable** to this repository's 3-endpoint co-resident Q4_K UEFI mux numbers. The rebuilt `eed379c`-synced `BOOTX64_QWEN35.EFI` (`sha256 f8831223…`) and its hardware re-verification are recorded in [`docs/RING0_MUX_STATUS.md`](docs/RING0_MUX_STATUS.md#upstream-sync--verification-2026-12-31).

### Architecture overview

<details>
<summary>Show diagram</summary>

```text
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

</details>

## Repository layout

| Path | Description |
|------|-------------|
| `src/gpu_mux/contracts.py` | Pure-stdlib frozen dataclasses & structural protocols (`GpuHostLease`, `EndpointSlot`, `SlotQuota`, `LeaseAllocationPlan`), 100% duck-type compatible with `nubecita.runtimes.contracts`. |
| `src/gpu_mux/planner.py` | `BestFitLeasePlanner`: CPU-first routing, active-lease Best-Fit bin-packing, new-lease Best-Fit GPU selection, and idle lease eviction. |
| `schemas/appliance-admin-openapi.yaml` | OpenAPI 3.1 specification for bare-metal / microVM multi-endpoint appliance admin & OpenAI data-plane APIs. |
| `docs/REQUIREMENTS.md` | Functional (`FR-01`..`FR-18`) and non-functional (`NFR-01`..`NFR-08`) requirements and acceptance criteria. |
| `docs/SCHEDULER_SPEC.md` | Mathematical formulation, Best-Fit scoring, VRAM accounting, state machine, fragmentation handling, and failure recovery. |
| `docs/BAREMETAL_APPLIANCE_SPEC.md` | Low-level x86-64 / GA10x hardware & assembly specification for `llm.asm/00-engine/baremetal`, areas A through E. |
| `docs/RING0_MUX_STATUS.md` | Ring-0 implementation status and verification notes. |
| `docs/ROADMAP.md` | Phased milestones (`M0` through `M4`) and `nubecita` integration gates. |
| `tests/test_planner.py` | Stdlib `unittest` coverage for placement, multi-slot packing, CPU-first offload, quota calculation, and lease GC. |

## Running tests

```bash
pip install -e .
python3 -m unittest discover -s tests -v
```

## License

MIT License — Copyright (c) 2026 SURUS.
