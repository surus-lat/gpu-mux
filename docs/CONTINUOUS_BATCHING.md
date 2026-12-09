# Continuous batching + two-model serving — design and status

Status: **foundation landed** (scheduler ported to Ring‑0 and tested).
Batched graph execution is the next increment; this document is the
contract for it. Related: [`BAREMETAL_APPLIANCE_SPEC.md`](BAREMETAL_APPLIANCE_SPEC.md)
Subsystem D, [`RING0_MUX_STATUS.md`](RING0_MUX_STATUS.md).

## What already exists (verified on hardware 2026‑12‑09)

- Slot mux + tagged 2 MiB allocator: per-slot VA windows
  (`SLOT_VA_BASE(slot)`), quotas, `slot_ctx_t` with `kv_gpu_va`,
  `ctx_pos`, `ctx_max`, `cbuf0_cpu_ptr`, `weights_gpu_va`.
- Engine bring-up on real GA102: GSP 610.43.02, Radix3, BooterLoad,
  `SET_PAGE_DIRECTORY`, channels `0xC7C0` (compute) / `0xC7B5` (copy),
  SM86 SASS decode graph (145‑QMD chained graph in
  `kernels/sm86/qwen35-moe/host_graph.asm`), `M2 PASS`.
- Prefill is already resumable in chunks at engine level
  (`bm_prefill_ids` loops `CHUNK` tokens per `forward` call, position
  persists in engine state) — the host loop just never interleaves.

## Landed this increment: the scheduler (host side)

`00-engine/baremetal/sched/bm_scheduler.inc` ports the userspace
scheduler (`00-engine/runtime/scheduler/`, vendored verbatim) to Ring‑0:

- `sb_create(blocks, slots, limit, stride, nodes, mem=r9, kv_base=r10)` —
  caller-owned host pool; `kv_base != 0` puts the KV payload arena in
  GDDR6X (allocated via `gmmu_mux_alloc_tagged(..., OWNER_SYSTEM)` in
  `gpumux_arena_init`, 1024 blocks × 16 tok × 49152 B/tok for
  Qwen3.5‑0.8B FP16 KV) and excludes it from the host layout.
  `sb_destroy` is a no-op (pool reuse). Speculative verify (`sb_verify_*`)
  is not included in v1.
- Pure-logic core unchanged: paged KV (16 tokens/block), FNV‑1a radix
  prefix cache with refcount COW, LRU eviction, and the
  `sb_admit`/`sb_plan`/`sb_complete` planner: round‑robin cursor,
  per-slot rows `{slot, PREFILL|DECODE, pos, count, version}`, token
  budget + prefill chunk limit, stale-plan rejection by version.
- Verified by `tests/native_bm_scheduler.asm` (39 checks: upstream
  COW/pinning flow + admit→chunked‑prefill→decode plan sequence).
- **Ring‑0 constraint:** with a GPU VA kv base, host code must never
  dereference KV payloads: call `sb_extend`/`sb_complete` with
  `kv_or_null=NULL` (GPU kernels write KV), and avoid COW copies of
  shared pages until the copy path goes through the `0xC7B5` DMA
  engine (documented Phase‑2 item). Prefix-cache *metadata* (tokens,
  tables, radix) stays host‑side and is exact.

## Kernel batching audit (starting point)

Decode kernels already receive batch in `grid.x` in several families —
e.g. `k_rmsnorm_256` (`kernels_decode.asm:2076`: `b = SR_CTAID_X`,
advances `x_va/y_va` by `b*dim*4`). `SR_CTAID_X` appears 48× across
decode/prefill/attention/dp4a files, but meanings differ per kernel
(batch, head, or tile). Classification work per kernel:

| Family | Batch status | Work |
|---|---|---|
| RMSNorm / norm_quant (`RMS256`) | batch-ready (`CTAID_X` = batch) | launch with `grid.x = batch` |
| Elementwise/vector (`k_vec_add_128`, swiglu heads) | per-row parallel | verify stride math per batch row |
| GEMV decode (`k_gemv_*`, `k_gemv_q8_4w` …) | tile over output rows; batch needs grid.z or CTAID remap | grid.z = batch, weight ptr shared, input/output offset by batch |
| Prefill GEMM/HMMA (`k_gemm_*_hmma`) | already processes token blocks per launch | feed concatenated chunk rows from multiple seqs (ragged edges need per-seq row masks) |
| Attention (`k_flash256_half`, merge stripes) | seq-local KV walks | needs paged-KV block-table lookup in-kernel (Phase‑2) or flat per-slot KV (Phase‑1) |
| DeltaNet (`k_delta*`, conv, gates) | recurrent state per seq | per-seq state pointers from cbuf array indexed by batch |
| MoE (`k_moe_*`) | routed experts | batch = more tokens in bucket-sort; router per token already parallel |
| Argmax (`k_argmax_fast_*`) | two-pass over vocab | grid over (batch × vocab-chunks), per-row reduce |

## Execution plan

### Phase 1 — time-sliced graphs, flat KV (next increment)
1. Per-slot flat KV arenas in slot VA windows (contiguous `max_seq`
   tokens; allocator already provides this via `alloc_tagged`).
2. Parameterize graph launch: QMD grid dims + cbuf0 pointer fields are
   host-written per submit (`fill_launch`); extend graph builder to
   emit launches parameterized by (slot KV base, position, batch=1)
   instead of baked single-seq pointers.
3. Agent layer drives `sb_plan` loop: admit HTTP requests into slots,
   run plan rows (prefill chunks ≤128, decode 1 step/slot/round),
   retire rows via `sb_complete` with the sampled token. Two slots
   interleave on one engine instance **only if** engine state is
   per-slot — otherwise serialize whole requests but overlap
   prefill-of-B during decode stalls of A (still a latency win).
   Honest prerequisite: per-sequence engine context (KV pointers +
   DeltaNet state + position) — the refactor surface in
   `bm_qwen35_main`/`host_graph` state globals.

### Phase 2 — true batched kernels + paged KV
1. Batch-aware launches (`grid.z = batch`) for GEMV/norm/elementwise
   families using the audit above; attention/DeltaNet read KV through
   the block table (`sb_kv` physical mapping passed as cbuf table).
2. COW page copies and prefix-cache hits move data via `0xC7B5` DMA
   between slot windows (host never dereferences GPU VA).
3. Ragged batching: sb_plan emits per-row (slot,pos,count); prefill
   concatenates chunks, decode advances every active row per round.

### Two different models
- Same architecture, different weights (e.g. two 0.8B fine-tunes):
  two weight sets in two slot windows, one graph, per-launch cbuf
  selects the weight base. Works with Phase‑1/2 unchanged.
- Different architectures: two graphs (two engine builds) time-sliced
  at QMD submit granularity on channel `0xC7C0`; scheduler rows carry
  a `model_id` and the loop only mixes rows of the resident graph,
  switching graphs when the queue drains for that model. No kernel
  changes needed beyond Phase‑1 parameterization.

## Acceptance tests (per phase, hardware window)

1. Two slots, same model: parallel chats with distinct prompts return
   prompt-correct distinct answers; SSE interleaving shows both
   streams progressing (Phase‑1) or in one launch (Phase‑2).
2. Prefill of a long prompt on slot B does not stall ep‑a decode
   beyond one chunk quantum (Phase‑1) / at all (Phase‑2).
3. Prefix-cache hit: second request sharing a long system prompt
   completes prefill measurably faster; COW page result still correct.
4. Two weight sets (same arch): ep‑a/ep‑b answer in their own style
   (e.g. different `max_tokens` behaviors or a fine-tune marker).
