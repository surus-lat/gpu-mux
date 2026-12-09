# Bare-Metal Multi-Endpoint GPU Appliance Specification (`llm.asm`)

This document specifies the ring-0 x86-64 / GA10x hardware and assembly extensions required to turn `llm.asm/00-engine/baremetal/` from a single-model boot-time appliance into a dynamic multi-endpoint GPU serving appliance controlled by `gpu-mux`.

---

## Baseline Upstream Audit (`llm.asm/00-engine/baremetal/`)

| Upstream File | Current Single-Tenant Behavior | Multi-Endpoint Bottleneck |
|---------------|--------------------------------|---------------------------|
| `drivers/nvidia_ga10x/gmmu_v2.asm` & `ga10x_qwen35.inc` | Bump pointer `bm_gpu_alloc` mapping 2 MiB GDDR6X pages into GMMU v2 PDEs; zero `free()`. | Deleting an endpoint leaks 100% of its weights and KV VRAM until VM reboot. |
| `qwen35/bm_qwen35_main.asm` | Reads `ENV_VRAM_FREE` and greedily sizes KV cache up to 64K tokens; compiled against fixed VA `0x400000` with global symbols. | Slot 0 consumes all remaining VRAM; a second engine instance collides on VA `0x400000` and global state. |
| `ga10x_qwen35.inc` (`ASMLGGUF` loader) | Reads GGUF/ASMBIN sectors via `EFI_BLOCK_IO_PROTOCOL` **before** `ExitBootServices()`. | UEFI `BlockIO` disappears after `ExitBootServices()`; new models cannot be loaded at runtime. |
| `hal/gpu_ops.inc` & `hal/llm_ops.inc` | 64-byte global vtables (`gpu_ops_table`, `llm_ops_table`) with implicit singleton engine state. | No `slot_id` tag on GPU allocations and no `slot_ctx_ptr` parameter on LLM vtable calls. |
| `net/http_openai.inc` | Single global `http_gen_fn` callback; ignores `model` routing and has no `/admin/*` endpoints. | Cannot dispatch concurrent requests to distinct loaded models or manage slot lifecycle. |

---

## Subsystem A — Tagged 2 MiB GDDR6X Page Allocator & Quota Enforcement

### A.1 Page Ownership Table (`gmmu_v2.asm`)
GA10x physical VRAM up to 64 GiB equals at most `32,768` pages of `2 MiB` (`0x200000` bytes). We maintain two static ring-0 structures in `baremetal/state.inc`:

```nasm
%define MAX_2MB_PAGES       32768           ; Covers up to 64 GiB GDDR6X
%define MAX_SLOTS           8               ; Slots 0..7 (owner tag = slot_id + 1)
%define OWNER_FREE          0x00
%define OWNER_SYSTEM        0xFE            ; GSP-RM, FWSEC-FRTS, GMMU PDEs, shared SASS
%define OWNER_RESERVED      0xFF            ; VBIOS / FB / unusable upper carveout

vram_page_bitmap:   resq (MAX_2MB_PAGES / 64)   ; 4 KiB bitmask (0 = free, 1 = allocated)
vram_page_owner:    resb MAX_2MB_PAGES          ; 32 KiB owner tag per 2 MiB frame
slot_vram_used_pg:  resd MAX_SLOTS              ; 2 MiB pages currently owned by slot_id
slot_vram_quota_pg: resd MAX_SLOTS              ; Hard cap in 2 MiB pages from SlotQuota
```

### A.2 Extended `gpu_ops_table` (`hal/gpu_ops.inc`)
Preserve existing offsets `+0..+56` for backward compatibility and append two vtable entries (`gpu_ops_table` grows from 64 to 80 bytes):
- `+64 GPU_OPS_ALLOC_TAGGED`: `alloc_tagged(rdi=bytes, rsi=flags, edx=owner_tag) -> rax=gpu_va (0 on quota/OOM)`
  - Rounds `bytes` up to `2 MiB`.
  - If `1 <= owner_tag <= MAX_SLOTS`, checks `slot_vram_used_pg[slot] + req_pages <= slot_vram_quota_pg[slot]`.
  - Scans `vram_page_bitmap` for contiguous or GMMU-virtually-contiguous 2 MiB physical frames, maps them into the per-slot GMMU virtual aperture (`SLOT_VA_BASE(slot) = 0x1000_0000_0000 + slot * 0x10_0000_0000`, 64 GiB VA window per slot!), marks `vram_page_owner[frame] = owner_tag`, and flushes GMMU TLB (`NV_PFB_PRI_MMU_INVALIDATE`).
  - **Key property**: Because GMMU v2 maps arbitrary 2 MiB physical frames into each slot's contiguous 64 GiB virtual aperture, **physical VRAM fragmentation never prevents contiguous virtual tensor allocation**!
- `+72 GPU_OPS_FREE_OWNER`: `free_owner(edi=owner_tag) -> rax=freed_pages`
  - Unmaps all PDE entries in `SLOT_VA_BASE(slot)`, zeroes `vram_page_owner[i] == owner_tag` and corresponding bits in `vram_page_bitmap`, zeroes `slot_vram_used_pg[slot]`, and issues a single GMMU TLB + L2 invalidate.

### A.3 Bounded KV Sizing (`bm_qwen35_main.asm`)
Replace `mov rax, [env + ENV_VRAM_FREE]` with:
```nasm
mov rax, [rdi + SLOT_CTX_VRAM_QUOTA_BYTES]
sub rax, [rdi + SLOT_CTX_VRAM_USED_BYTES]   ; Remaining bytes inside THIS slot's quota
```
capped further by `[rdi + SLOT_CTX_REQ_CTX_MAX]`.

---

## Subsystem B — Post-`ExitBootServices` Dynamic Weight Streaming

Once UEFI `ExitBootServices()` has executed, disk/network I/O runs exclusively through ring-0 drivers (`e1000` / `virtio-net` and optional `virtio-blk`).

### B.1 Primary Path: HTTP Chunked DMA Streaming (`PUT /admin/slots/{slot_id}/weights`)
1. At boot, reserve a `64 MiB` physically contiguous host bounce region (`q35_syspool_pa`), partitioned into **4 ring-0 DMA staging buffers of `16 MiB`** (`STAGE_BUF_0..3`), mapped coherent into GMMU system aperture (`flags & 2`).
2. `PUT /admin/slots/{slot_id}/weights` streams raw `ASMLGGUF` / `.asmbin` bytes (with `X-Expected-Sha256` and `Content-Length`):
   - **Header Parse (first 64 KiB)**: Validates magic, tensor directory, architecture (`qwen3`, `qwen3_5_moe`, `llama`), and total weight footprint against `slot_vram_quota_pg[slot_id]`. Allocates the slot's weight VA region via `alloc_tagged(..., slot_id + 1)`.
   - **Double-Buffered Pipeline**: While NIC TCP receive fills `STAGE_BUF_(k % 4)` on CPU and updates incremental SHA-256 (SHA-NI `sha256rnds2`), GA10x Copy Engine (`0xC7B5`, `GPU_OPS_DMA_COPY`) asynchronously DMAs `STAGE_BUF_((k-1) % 4)` into `SLOT_VA_BASE(slot_id) + offset`.
   - **Commit**: On final byte, waits for DMA semaphore `wait_u64`, compares SHA-256 digest, initializes KV/scratch arenas inside the remaining slot quota, and flips `slot_state` from `LOADING` -> `READY`. On any error/timeout, calls `free_owner(slot_id + 1)` and transitions to `ERROR`.

### B.2 Secondary Path: `virtio-blk` Hotplug Read-Only Block Device
For air-gapped or zero-copy local host-cache workflows (`host-cache-block`), a minimal ring-0 PCI `virtio-blk` driver (`baremetal/drivers/virtio/virtio_blk.asm`, ~280 LOC NASM) polls PCI bus 0 on `POST /admin/endpoints` with `"source_type": "virtio-blk"`, DMA-reading sectors into `STAGE_BUF_0..3` -> `0xC7B5` using the exact same verifier and allocator.

---

## Subsystem C — PIC/PIE Multi-Slot Engine Bridges & `slot_ctx_t`

### C.1 Eliminating Fixed VA `0x400000`
- Assemble all model bridges (`bm_qwen35_main.asm`, dense `qwen3`, `llama`) with `default rel` (`-f bin` with zero absolute 32-bit relocations).
- Share **one** copy of read-only GPU SASS microcode (`m3_vram_code`, ~2–4 MiB) allocated under `OWNER_SYSTEM` (`0xFE`) across all slots using the same architecture family.

### C.2 `slot_ctx_t` Table (`endpoint_slots[MAX_SLOTS]`)
`hal/llm_ops.inc` passes `rdi = slot_ctx_ptr` as the explicit first argument (`SysV ABI`, shifting existing parameters right by one register):

```nasm
struc slot_ctx_t
    .slot_id:           resd 1      ; 0..7
    .state:             resd 1      ; 0=FREE, 1=ALLOCATED, 2=LOADING, 3=READY, 4=ERROR
    .endpoint_id:       resb 64     ; NUL-terminated logical ID ("ep-...")
    .model_name:        resb 128    ; NUL-terminated OpenAI model ID
    .vram_quota_bytes:  resq 1
    .vram_used_bytes:   resq 1
    .weights_gpu_va:    resq 1      ; Base VA inside SLOT_VA_BASE(slot_id)
    .kv_gpu_va:         resq 1      ; Base VA of slot's KV arena
    .scratch_gpu_va:    resq 1      ; Activation / QMD / cbuf0 arena
    .cbuf0_cpu_ptr:     resq 1      ; Coherent host pointer for QMD launch params
    .ctx_pos:           resq 1
    .ctx_max:           resq 1
    .ops_table_ptr:     resq 1      ; Pointer to family's PIC llm_ops_table
    .sched_arena_ptr:   resq 1      ; Phase 2 per-slot sb_* scheduler state
    .req_queue_head:    resq 1      ; Active HTTP/SSE connections bound to this slot
endstruc
```

---

## Subsystem D — Two-Phase Compute Channel Multiplexing (`0xC7C0`)

### Phase 1: Cooperative Single-Step / Chunked Round-Robin
All slots submit QMDs onto the primary GA10x compute channel (`0xC7C0`) serialized by the ring-0 main event loop:
1. Poll NIC (`e1000` / `virtio-net`) and parse incoming HTTP frames.
2. Iterate `slot_id = (last_slot + 1) % MAX_SLOTS`:
   - If `slot` has an active **prefill** request, run `llm_ops.prefill_chunk(slot_ctx, ids_ptr + pos, min(remaining, 128))` (`PREFILL_CHUNK_TOKENS = 128`), advancing `pos` and yielding back to the event loop.
   - Else if `slot` has an active **decode** stream, run **one** `llm_ops.decode_step(slot_ctx, tok_id)`, emit the SSE `data: {...}\n\n` chunk over TCP immediately, and yield.
3. Because each QMD submission updates its own `slot_ctx.cbuf0_cpu_ptr` and references tensors inside `SLOT_VA_BASE(slot_id)`, zero GPU context switch is needed between consecutive steps of different slots!

### Phase 2: Ring-0 Port of `runtime/scheduler/scheduler.asm`
Port the proven userland scheduler (`00-engine/runtime/scheduler/scheduler.asm`) into ring-0 (`baremetal/sched/bm_scheduler.asm`) by replacing `mmap`/`brk` with a static host pool carved at boot (`16 MiB` per slot):
- **Paged KV Cache**: `16` tokens/page inside `slot_ctx.kv_gpu_va`, eliminating internal KV fragmentation across concurrent SSE connections on the same slot.
- **FNV-1a Radix Prefix Cache**: Automatic system-prompt KV page sharing within a slot (`refcount > 0` pin, LRU eviction on `refcount == 0`).
- **Continuous Batching**: `sb_plan` packs ragged prefill chunks + multi-request decode batches per slot per tick.

---

## Subsystem E — Authenticated Control Plane & Multi-Slot OpenAI Router

### E.1 Admin Endpoints (`net/http_admin.inc`)
Boot config injects a 256-bit `lease_admin_token` via UEFI cmdline / fw_cfg / kernel cmdline. Every `/admin/*` route verifies `Authorization: Bearer <token>` in constant time:
- `GET /admin/status`: Returns physical GPU telemetry (`GPU_OPS_TELEMETRY`), total/system/free `2 MiB` pages, and per-slot state/VRAM/latency counters.
- `POST /admin/endpoints`: Reserves `slot_id`, sets `slot_vram_quota_pg[slot_id]`, binds `endpoint_id` + `model_name`, transitions `FREE -> ALLOCATED`.
- `PUT /admin/slots/{slot_id}/weights`: Executes Subsystem B streaming DMA load (`ALLOCATED -> LOADING -> READY`).
- `DELETE /admin/endpoints/{slot_id}`: Drains in-flight SSE stream (or aborts if `?force=true`), calls `free_owner(slot_id + 1)`, resets `slot_ctx_t` (`-> FREE`).

### E.2 Multi-Slot OpenAI Data Plane (`net/http_openai.inc`)
- `GET /v1/models`: Iterates `endpoint_slots[0..7]` where `state == READY` and emits an OpenAI `list` object containing all active models on the GPU.
- `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings`:
  1. Checks HTTP header `X-Endpoint-Id` first (exact match against `slot_ctx.endpoint_id`).
  2. Falls back to JSON `"model"` field match against `slot_ctx.model_name`.
  3. Returns `404 model_not_found` if no `READY` slot matches, or `503 slot_loading` if the target slot is still in `LOADING`.
