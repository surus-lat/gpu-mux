---
name: baremetal-arch-adaptation
description: Bring up / adapt a bare-metal Ring-0 GPU inference stack (UEFI + SM86 SASS, no Linux/CUDA) to a new model architecture or a second weights set. Covers M1 Falcon bring-up (FWSEC/BooterLoad/GSP), GGUF parsing, per-layer state sizing, DMA staging, ctx switching, and hardware-window verification on passthrough VMs.
triggers:
  - new model architecture on GPU bare-metal
  - add Granite-Docling / Cohere Transcribe / any new GGUF arch
  - second weights set / two models simultaneously (P2a/P2b)
  - FWSEC-FRTS / BooterLoad / GSP_INIT_DONE failures
  - Falcon DMA wedge, 2KB window, BADF register patterns
---

# Bare-metal arch adaptation (gpu-mux)

## Contract

Use when: porting a new GGUF architecture into the Ring-0 engine, swapping
weights in-place, or debugging M1/Falcon bring-up on real hardware.
Exit when: engine reaches `GSP_INIT_DONE` + `ENGINE READY` on the target GPU
and the new arch answers correctly on HTTP, sequential *and* concurrent.

## Golden rules (hard-won, windows 0-95)

1. **Prefer the original upstream path.** Every workaround added to appease a
   wedged device state (DMA split, resets between sub-xfers, FLR at M1,
   FBIF scrubs, usable-fb clamps) later had to be reverted. Bisect backwards
   toward upstream before inventing new machinery.
2. **Mask, don't clamp, device strap registers.** `NV_USABLE_FB_SIZE_IN_MB`
   (BAR0+0x1183A4) can read back garbage upper bits (`BADF5108`); mask
   `0xFFFF` only. The fuse value (0x6000 = 24 GiB on RTX 3090) is what
   FWSEC/WprMeta/BooterLoad agree on — clamping to a driver carveout
   (0x5108) makes WprMeta mismatch and BooterLoad reject.
3. **TRANSCFG0: preserve upper bits** (`(old & ~7) | 5`). Exact-writing
   guessed values breaks Falcon DMA windows.
4. **Never zero unknown PFB/FBIF registers.** PFB window regs
   (0x1FA82C/0x830 etc.) hold live aperture config; writes may not stick
   (locked) or may break windows. WPR2_LO/HI (0x1FA824/828) store addr>>8.
5. **Debug dumps must not clobber live args.** Loader-side `hex` clobbers
   rax/rdi between reads — reload base+index before *every* value.
   Engine-side `sys_write_str` clobbers rsi/rdx — never call it between
   function entry and arg saves (this corrupted `bm_prefill_ids` args and
   faked a P2a failure for weeks). Engine dumps: `eng_hex32` (preserves
   regs) + `bm_emit_ser`, wrapped in push/pop of caller-saved regs.
   64-bit VAs need hi/lo `eng_hex32` pairs — low32 alone reads 0 on
   4 GiB-aligned GPU VAs. Never hardcode absolute addresses in dumps
   (stale after relayout); always symbol-based.
6. **Verify copies before debugging compute.** After any DMA weights swap,
   read back GPU VRAM via the BAR stage window (`gpu_dma_copy` dst=stage,
   CPU-read stage) vs RAM source at several offsets (0, 8MB, 256MB, tail).
   Only then blame kernels.
7. **Isolate sequential before concurrent.** If endpoint B works alone
   but fails nested, the bug is in save/restore/switch/clobber surface —
   not in B's compute. Probe single-endpoint first, always.
8. **Stage instrumentation must preserve sub-stages.** `flcn_fail_stage`
   (1=IMEM DMA, 2=DMEM DMA, 3=halt poll, 9=halted, 11/12/13 = DMA
   init/issue/idle timeouts): fail paths must not overwrite 11-13 with 1/2.
9. **Tolerant fallthroughs hide root cause.** FWSEC listen: keep the
   tolerant path only while diagnosing; a clean `FWSEC-FRTS EXECUTED`
   without the preceding `exec timeout` ERR is the real pass marker.
10. **Hardware windows:** the test VM destroy+create first boot often reads
    BAR0=0xFFFFFFFF (device in reset) — second start works. OVMF boot-menu
    flake likewise: restart the test VM only. Cloudflare tunnel drops are
    frequent: run captures with `setsid`, retry loops, verify ISO
    (size + CD001 at 32769) before `mv` into the template.

## Bring-up checklist (M1 → engine)

1. PCI probe: BAR0/1/3 sane (PMC_BOOT_0 = arch ID, not 0xFFFFFFFF).
2. VBIOS parse: descriptor fields sane (ucodeId, engMask, sigVer).
3. `usable_fb` masked; `fwsec_frts` entry check `frts>>12 < 2^32`.
4. FWSEC: patch DMEM mapper, patch RSA sig, reset GSP Falcon, exec.
   Pass = `FWSEC-FRTS EXECUTED` with **no** preceding timeout ERR.
5. Radix3 + queues + WprMeta built from the *same* `wpr_layout` output
   as the FWSEC mapper frts page (single source of truth).
6. BooterLoad (SEC2): MB0 must return 0. MB0 unchanged + MB1=1 = applet
   rejected early (sig/meta); MB0=<code> = applet wrote a specific error.
7. GSP RPC: SYSINFO + REGISTRY, wait `GSP_INIT_DONE`.
8. Engine: GGUF parse → tokenizer init → weights DMA → IMMA views (only
   if weights never swap) → decode graph. Pass = `ENGINE READY`.
9. HTTP: health → models → create endpoints → PUT weights → chat.
   Sequential single-endpoint chat first; concurrency second.

## Falcon DMA rules

- `flcn_dma_xfer`: BASE=src>>8, BASE1=(src>>40)&0x1FF, per-chunk
  MOFFS/FBOFFS += 256, poll TRFCMD bit0 before issue, bit1 at idle.
- Known wedge: transfers crossing 2KB fault (busy stuck, TRFCMD=0x617)
  in degraded device states; split into ≤2KB sub-xfers with
  `flcn_reset_falcon` between them is the workaround — but first try the
  original single-stream path after a device rescan/FLR cycle settles.
- `gpu_dma_copy` (CE) is synchronous (semaphore wait) — ordering vs
  compute submits is safe; in-flight async compute is not a thing in
  this engine (per-step submit+wait).

## Weights swap (P2a in-place) checklist

- One `[weights]` region; per-slot RAM sources in `ctx_wts[]`; snapshot
  `[wts_base]` at init and reload `[weights]` at every HAL entry
  (prefill/greedy/decode) — the global gets zeroed by an unknown writer.
- `ctx_wts_loaded` tracks resident slot; DMA-copy on switch only.
- IMMA packed views are primary-weights-specific: `use_imma=0` whenever
  a second weights set exists (gate on env+240 at engine entry).
- Segmented admission OFF with wts2 (nested-complete only): per-quantum
  800MB swaps are absurd.
- Verify with readback (rule 6) before touching kernels.

## New-arch adaptation procedure

> Checklist operativo end-to-end (converter -> refs -> slices -> HW): `docs/ARCH_RUNBOOK.md`. Esta seccion sigue siendo el resumen; el detalle de comandos/paths esta alla.

1. Parse GGUF offline: dims, layer count/types (attention vs SSM/GDN),
   tied embeddings, vocab size + special token ids, tensor file offsets.
2. Map per-layer state: KV bytes (attn) vs conv/ssm bytes (GDN) —
   mirror the ctx0 alloc loop exactly for any extra context; zero-fill
   recurrent/conv states via stage buffer (attention KV is overwritten
   by position before read).
3. Identify encoder-only parts (vision ViT, conformer encoder): they
   need their own kernels + host frontend (patch embed / log-mel);
   decoder reuses the dense path with cross-attention additions.
4. Keep tensor metadata from the primary GGUF when swapping weights
   only if geometry is identical; otherwise re-parse per model (P2b).
5. Forward token validation (`id < vocab`) will fatal on garbage —
   dump first token ids (eng_hex32, preserved regs) before blaming DMA.
6. Runtime-prove each stage with dumps: embed output (`sx` after first
   forward chunk, ctx0 vs ctx1), prefill logits argmax (greedy tok),
   first decode tokens. NaN `sx` (0x7fffffff) = forward broken at
   embed/layer0; sane `sx` + invalid decode tok = baked graph issue.

## Anti-patterns

- Clamping strap registers to observed driver-era values.
- Zeroing/writing unknown PFB/FBIF registers to "unlock" things.
- Dumps with hardcoded absolute addresses or single-reg reads across
  clobbering calls (`hex`, `sys_write_str`, `emit`).
- Debugging concurrency before sequential single-endpoint passes.
- Trusting a debug dump's own values without checking its register
  preservation (two multi-week false leads came from this).
- Restarting the production VM / cycling the cluster GPU to heal state when the
  user reserved the GPU — bare-metal resets first (FLR, rescan,
  destroy+create), escalate only with explicit approval.

## Verification markers (serial)

- `FWSEC-FRTS EXECUTED` (no timeout ERR before it)
- `BooterLoad DONE` / `GSP_INIT_DONE RECEIVED FROM REAL RTX 3090`
- `BARE-METAL LLM ENGINE READY ON REAL RTX 3090`
- HTTP: CREATE 201, PUT 200, chat 200 with correct content,
  mid-generation GET ~0.00s, second model distinct answer.


## P2a closure lesson (window 101): mirror the init layout exactly

When a second weights source is added beside a proven init upload,
diff the *source pointer semantics*, not just the copy loop:
init copied from `[data_base]` (aligned tensor-data start, header
skipped by the GGUF parse); the switch-time uploader copied slot1
from the file start (`env+240`). The VRAM region was shifted by
`data_base-file_base` against every `tensor.offset` — compute read
neighbouring tensors and produced NaN from layer 0, while CE
readbacks kept "verifying" the upload because they compared VRAM
against the same shifted source.

Techniques that cracked it:
- Dump the *emitted* weight VA (`[weights]+tensor.offset`) at the
  failing kernel and CE-read the dword there.
- Search that dword's bytes in the weights file (streaming scan):
  found at `file[qk_rel]` vs expected `file[data_start+qk_rel]` —
  the shift value fell out immediately.
- Localize by layer/substep with dumps gated to the failing context
  AND to real prefill (`batch>=16`): embed OK -> attn_norm OK ->
  QKV proj NaN. Beware dumps that `flush_graph` mid-emit during
  decode-graph *build* (batch=1): they reset `pending` and corrupt
  the baked graph.
- A readback that compares destination vs the copy source proves
  the copy, never the layout. Verify against the file's own tensor
  table (`data_start + tensor.offset`), on host, offline.


## Granite-Docling decoder slice (P3-1) lessons

- **GGUF arch-prefixed keys**: the engine parser (`parameter_address`)
  looks up `<general.architecture>.<key>` (e.g. `granite.block_count`).
  Unprefixed keys silently read as 0 and fail RANGE checks. Mirror the
  reference GGUF key list exactly when converting a new arch.
- **sqkv interleaved layout**: the QK-rope kernel reads Q heads from
  `sqkv` at per-head interleaved offsets `[Q_h | gate_h]`. If the arch
  has no gate tensor, pad WQ rows per-head with zeros — a single tail
  pad block scrambles heads >= 1.
- **Plain-attention kernels must read start_pos from [state_va+4]** like
  the gated ones. A start_pos VALUE baked into the QMD at graph-build
  time (position=0) makes decode attend only to token 0 forever.
  Also check arg semantics per macro: the plain macro expects
  ratio (nhead/nkv), the gated one expects gqa_shift (log2) — same
  slot, different meaning.
- **Kernel macro edits are schedule edits**: removing the RMS reduction
  block from QK_NORM_ROPE_KV for a nonorm variant corrupted rot1 stores
  (scoreboard timing). Restore the block and skip only the normalize
  multiply to keep the proven schedule.
- **Mid-emit flush dumps are not free**: flush_graph resets `pending`;
  dumps that flush during graph BUILD corrupt the baked pool. Gate
  dumps to prefill batch>=16. And never insert prints between a
  `cmp` and its conditional jump — emit routines clobber flags (once
  cost us a whole layer loop via a duplicated `inc` that exited early).
- **Verify with a numpy reference, but de-interleave first**: the
  reference initially disagreed with correct engine output because it
  consumed the padded WQ tensor naively. Layer-0 exactness (embed,
  sx_norm, layer out vs dumps) is a fast sanity gate before full runs.

- **Gate/fused-tensor discriminator trap**: qwen35 attention layers have
  NO separate `attn_gate.weight` (gate is fused inside `attn_q.weight`
  rows), so `[layer+Z]==0` is true for qwen attention too. Gating the
  plain-attention branch on Z!=0 silently hijacked qwen decode to the
  plain kernel (prefill unaffected: different kernel path). Discriminate
  on the ARCH flag (`is_granite`), never on optional-tensor presence,
  unless you verified the tensor is present in every other arch.

- **Subroutine fallthrough trap (P2b)**: code shared between the entry
  path and a runtime call site must END IN `ret`. `tok_tr_refresh` was
  written as entry fallthrough into `device_init`; calling it from the
  ctx-switch/probe re-ran upload+alloc in an endless loop (VRAM leak,
  mystery "allocation failed" on re-entry). Fix shape: entry does
  `call <sub>` + `jmp <cont>` over the body; body ends in `ret`.
  Any label reused as a subroutine gets audited for a `ret` first.
- **Cached llm_info snapshot goes stale on arch switch (P2b)**: the OS
  layer caches tok_start/tok_end/think ids in `llm_info_cur` at boot.
  A cross-arch engine reparse updates the engine globals but NOT the
  snapshot: the other arch then gets the primary's template ids
  (qwen prompt starting with granite's im_start 100258 instead of
  248813 -> degenerate loop). `llm_hal_ctx_switch` must call
  `llm_hal_refresh_info` after the engine switch.
- **Per-file header offsets are not transferable (P2b)**: deriving the
  secondary slot's tensor-data source as `env240 + (primary data_base -
  primary file_base)` (P2a trick) silently breaks cross-arch: header
  sizes differ per file. Always parse the secondary file itself and
  take ITS `data_base`. Same-arch hides this (identical headers).
- **Init-time packed views are per-arch state (P2b)**: IMMA Q8 views
  (`prepare_imma_weights`) and scratch buffers (`imma_q/imma_sc`) are
  built at init for the PRIMARY arch only (and skipped entirely when
  the primary has `use_imma=0`). Cross-arch switch must re-upload,
  lazily alloc scratch, and repack after upload. Cache the packed
  buffer (reuse if big enough) so repeated switches don't leak VRAM.
  Same-arch wts2 with identical linears hides a missing repack.
- **Reparse-on-switch beats snapshots**: when both blobs stay resident
  in RAM, `gg_parse_at` + `graph_init` + `tokenizer_init` on the target
  file at switch time is cheap and exact — no metadata snapshots to
  drift. `tokenizer_init` must memset the vtable first (stale slots
  from the other arch's vocab would otherwise survive).

- **Computed buffers are not in the checkpoint (P3-2a)**: some archs
  carry position embeddings as computed buffers (`persistent=False`),
  absent from safetensors (Granite connector 2D sinusoidal pos).
  A converter that only maps checkpoint tensors silently drops them.
  Recompute from the modeling code and bake as a tensor; verify
  against `_init_weights` source, not the state dict.
- **Q8_0 width padding (P3-2a)**: intermediate widths need not be
  multiples of 32 (granite vision fc2 k=4304). Zero-pad rows to the
  block multiple, keep TRUE widths in metadata, and slice on
  dequantize. Never round the architecture to fit the quantizer.
- **Pixel-shuffle is an index permutation, not a reshape**: replicate
  the exact view/permute/reshape sequence from modeling code in the
  reference (and later in kernels); a "natural" 2x2 merge ordering
  scrambles spatial layout silently while shapes still match.
  Equivalence vs the direct forward catches it; shape checks do not.
- **Validator scope**: the gguf_compat Validator encodes the TEXT
  decoder profile (tokenizer, attn_norm naming). Encoder-only archs
  fail it legitimately — gate them with reference-forward equivalence
  instead of contorting the file format to pass a decoder check.

- **Standalone kernel launch pattern (P3-2b)**: `launch_ex` only
  APPENDS a QMD to the pending graph; execution happens at
  `flush_graph` (with `[target_pool]` preset, e.g. to `[qmd_pool]`).
  For one-off diagnostic kernels: zero `args` (6 qwords), fill the
  c0 ABI slots, set `[grid_y]/[grid_z]`, set k_block_x/regs/shmem/
  smem_cfg/prefetch, `launch_ex`, `flush_graph`. Coherent sysmem
  buffers (alloc flags 2|8|16, VA==PA) double as CPU-readable
  activation memory — no reverse DMA needed for dumps.
- **Superblock slot additions**: packer sb struct, loader sb parse +
  stream block + env write, and `q35_env` size in state.inc must all
  move together (env offsets 256/264 needed `resq 32 -> 34`).
  A missing env-size bump truncates the new fields silently.
- **GEMV has no bias/LN-affine**: decoder kernels assume bias-free
  linears + RMSNorm. ViT linears carry biases and encoder blocks use
  LayerNorm (mean/var + affine). Budget a small elementwise kernel
  (bias add / LN) before porting blocks; do not try to fold biases
  into weights (breaks Q8 scales and the reference check).

- **Wrapper state-reset traps in multi-region mode (P2c)**: HAL entry
  wrappers that reload a cached base pointer (`[weights]=[wts_base]`)
  silently undo per-context swaps. Symptom: first token after a
  cross-arch switch is the argmax sentinel (garbage logits).
  Audit every wrapper that touches global weight/state bases when
  adding per-context regions; select by `ctx_active`, not by a
  boot-time snapshot.
- **Loader-context CE is ~1000x slower than engine-context CE
  (P2c, measured)**: staging 16 MiB chunks via `m2_dma_copy` from
  `ga102_run` took ~19 s/chunk (0.84 MB/s) vs GB/s for the identical
  loop in `device_init`. Do bulk copies in engine context; the
  loader phase is for allocation/streaming only.
- **Post-EBS firmware is unreachable (P2c)**: with the loader's
  private CR3, DXE driver code (BlockIO) is unmapped — calling it
  from the engine faults on instruction fetch. BS is also dead
  (loader itself calls ExitBootServices). Design runtime services
  as MMIO/own drivers from the start; do not plan on firmware calls
  after the jump to the engine.
- **PA > 4 GB high dwords (P2c)**: loader BSS lives at VA ~0x1_82xxxxx;
  every DMA descriptor (AHCI CLB/FB/CTBA/PRDT in the parked attempt)
  needs the high dword written. Truncation presents as a hang with
  no error bits set — check the >4 GB case first when DMA stalls.
- **emit_serial_only clobbers RAX (P2c)**: debug prints inserted
  between a call's return-value test and its store corrupted the
  stored pointer (0x42='B' in ABAR low byte). Test/store first,
  print second, in bring-up code.

- **GEMV K-tail truncation (P3-2b)**: `k_gemv_q8_1w` and
  `k_gemv_q8_4w` both drop the K tail beyond the last full block:
  measured K=1152 computes as K=1024 (bit-exact vs host truncated
  product), while K=768 (exact 3x256) is exact. Text shapes are all
  1024-multiples so decode never noticed. Fix at conversion time:
  pad GEMM K dims to a multiple of 1024 with zero blocks and pad
  activation strides to match (zero-filled). Do NOT patch the proven
  decoder kernels for this until a tail-safe variant is budgeted.
- **Row-stride units**: GEMV `row_stride` arg is BYTES per weight row
  ((K/32)*34 for Q8_0). A wrong stride (2176 vs 1088) presents as
  output row i = correct row 2i — check element mapping against
  host row-by-row before suspecting the kernel math.
- **Warp-per-row kernel pattern**: one warp per row, lanes stride
  the row, REDUCE (butterfly) for sum/max. Works for arbitrary
  widths (1152 = 36 iterations). Two REDUCEs in sequence are safe
  (macro only touches value+scratch regs).
- **Per-head attention loop state**: keep the head counter ONLY in a
  memory global, reloaded after every `launch_ex`/`flush_graph`/CE
  call (engine launch paths clobber caller-saved registers freely),
  and print the counter (via `eng_hex32`, register-preserving) at the
  loop TOP on the first boot — a dump gated on `h==1` after launches
  cannot distinguish "loop exited" from "state corrupted mid-body".
  GEMV-f32 parallel reduction order differs from host sequential
  sums: expect a few f32 ULP of divergence (rel ~1e-5) vs numpy
  references — judge by relative error, not bit equality.
- **Elementwise warp-per-row kernels assume width % 32 == 0**: the
  loop bounds `i < width` but indexes `lane + i`, so a width like
  4304 (= 32*134 + 16) writes 16 garbage columns past the end of
  every row. Symptom: dumps fine at cols 0..7, downstream GEMV sums
  NaN because the padding region holds Inf/garbage instead of zeros.
  Workaround without touching proven kernels: run the elementwise
  pass at the next multiple-of-32 width (4352) with bias staged in
  sysmem plus appended zeros so overshoot reads stay finite, and let
  the consumer GEMV's zero-padded weight columns neutralize them.
  A kernel-side fix (predicate the store on `lane+i < width`) is the
  durable answer when budgeted. Zero-fill scratch buffers must be
  CPU-zeroed after alloc (bump-pool pages are NOT guaranteed zero
  beyond the first pages) and sized >= the largest width zero-filled.
- **Tensor name lengths**: `vis_find_tensor` matches by exact byte
  length; `blk.0.fc1.weight` is 16 chars, `blk.0.fc1.bias` 14 (count
  them, don't eyeball). A wrong length returns null and the GEMV
  silently reads garbage weights — dumps go huge/NaN, not crashy.
- **Padded-column scratch hygiene (multi-layer loops)**: repack
  buffers padded to width 96 but written only to column 72 carry
  STALE data in the padding when the staging buffer (e.g. `vis_sys`)
  is reused across layers — layer 0 passes only because fresh
  sysmem pages are zero. Symptom arrives one layer late, downstream
  of correct-looking dumps. Rule: zero the staging buffer before
  every repack whose consumer GEMV reads the padded width, or zero
  the padding columns explicitly. Same class as the `vis_zero`
  sizing rule: any buffer a kernel reads beyond the valid region
  must be zero by construction, every iteration.
- **Softmax max sign**: `exp(x + max)` instead of `exp(x - max)` is
  silently correct (common factor cancels in normalization) until
  `x + max > ~88` overflows f32 and the whole row goes NaN — a
  data-dependent cliff layers away from the cause. When a softmax
  works for small scores and NaNs for large ones, check the sign of
  the max term first.
- **LN kernel inv_width arg is width-dependent**: slot8
  (`args+0x40`) is 1/width, hardcoded 0x3a638e39 (=1/1152) from the
  encoder launches. Reusing it at width 2048 (ln_mid/ln_out)
  silently computes wrong mean/var — outputs look plausible but
  are off by per-element varying ratios. Pass 0x3a000000 (1/2048)
  for width-2048 launches.
- **In-place LN with mismatched strides permutes rows**: ln_in
  in-place on the stride-2048 lnb buffer with in_stride=1152 made
  the kernel read rows at the wrong stride, permuting tokens by
  the 1152/2048 factor — symptoms appear downstream (shuffle
  output wrong from row 1 on, row 0 fine). In-place elementwise
  kernels still need in_stride == the buffer's actual stride.
- **qword counts in rep movsq**: a 1152-float chunk is 4608 bytes =
  576 qwords, not 144 (1152/8). Unit confusion here packs chunks
  at 1/4 stride and leaves zero/garbage gaps that downstream
  GEMVs happily sum.
- **Sign selection via FSETP/FSEL produced 0 in a new kernel**:
  the FSEL destination read back zero (ctrl/latency encoding trap
  in this macro system), so gelu degenerated to exactly 0.5*x —
  recognizable because implied erf came out 0.0000 for every
  element. Bitwise sign extraction (LOP3_AND 0x80000000 then
  LOP3_OR 0x3f800000) is robust and predicate-free; prefer it for
  sign-of-float work in new kernels. Kernel-stage isolation
  (store poly*e, then erf_abs) pinpointed the failing stage in
  two boots instead of guessing.
- **Buffers written by early stages must be allocated before those
  stages run**: tap-persistence buffers allocated at connector
  time were still VA 0 when the encoder taps fired at layers
  8/16/24; the CE copy to VA 0 hung the guest mid-encoder with
  stage leftovers masquerading as dump data. Hoist all allocs
  before the first producer.
- **Mid-graph flush + CE overwrite as an injection seam**: the
  dynamic graph builder already flushes mid-emission for debug
  dumps (`.ef_dump_sx`); the same seam (flush -> CE copy ->
  resume emitting) overwrites embedding rows with multimodal
  features without a custom kernel, and per-layer additive
  injections are just an extra emitted elementwise kernel
  restricted to a contiguous row range via pointer offset +
  grid_y=256. Gate on arch + a flag set only when the vision
  pipeline has produced features, so text-only ISOs never touch
  the path.

## Cohere P4 + switch-back lessons (2026-12-15)

### GEMV ABI (k_gemv_q8_1w) — hard-won
- Y (output) stride is **M**, X (input) stride is **K**. Batch row r is at
  x_va + r*K*4, y_va + r*M*4. Do not assume Y stride == K.
- Kernel processes K in **1024-element blocks**: pad every GEMM K dim to a
  multiple of 1024 with zero Q8 blocks in the converter (zero blocks:
  scale f16 = 0 is fine, dequantizes to 0). K=512/256 unpadded computes
  garbage/zero chunks silently. (Same lesson as the ViT GEMM padding.)
- grid_x = M/4, block_x=128, regs=48 per kernel header (64 also works).

### Parser limits (gg_parse_at)
- Tensor struct holds max **3 dims** (k/n/experts); the ndims check rejects
  ndims>3. Declare 4D convs as 3D [kh,kw,Cout] — same flattening order,
  and parser byte math (row*n*experts) stays correct.
- Tensor data pointers are **data_base-relative**, not file_base-relative.
  file_base points at the GGUF header; offsets in tensor records are from
  the aligned data start. Off-by-header-size reads as plausible garbage.

### Buffers the GPU writes
- Must be coherent sysmem allocs (alloc_checked flags 2|8|16, VA==PA),
  never static BSS: engine BSS sits at VA 0x400000+off whose PA differs,
  so GPU stores land in the wrong RAM and CPU reads back zeros/stale.
- Elementwise kernels (k_vit_*/k_silu): stride arg is the **row stride in
  elements** (plane size), not the active width. Width=stride=plane
  elements for full-plane passes.

### Per-context state at ctx switch (bm_ctx_switch)
- Save/restore EVERY graph global per context: dec_pool, dec_long,
  dec_linked, **dec_tot_cnt, dec_fwd_cnt**, state_ptrs, position.
  Missing dec_tot_cnt made switch-back patch the release semaphore into
  a zeroed QMD slot of the other arch's graph (223 vs 197 slots): GPU
  computed correctly but never signalled; symptom masqueraded as a
  network reset. When a switch must rebuild, save after build too.

### TCP idle eviction vs long generation
- net_tcp_tick evicts empty idle ESTABLISHED conns (10s/30s). A conn whose
  request was consumed and generation is running looks idle-empty and gets
  RST-evicted mid-generation. Pin it: http_cur_tcb (+ http_outer_tcb for
  nested) checked in tick sweep and alloc tier3; clear in tcp_close_slot.

### Inline-struct addressing trap
- Loader structs like q35_env are **inline storage** (resq N), not pointers:
  address fields as [q35_env+off]. `mov rax,[q35_env]` dereferences field 0
  (= GGUF base) and writes through it — corrupts the pointed-to buffer
  (found by header XOR-checksum bisection over 64 KB chunks).

### Corruption localization recipe
- XOR checksum (per 4 KB chunk) of a file region at pipeline entry vs
  restore/error point; compare against host file chunk checksums to find
  the corrupted chunk, then dump dwords in that chunk and diff vs host.
  Identified an 8-byte overwrite at GGUF+0x118 in one boot cycle.

### Cohere Transcribe 2.0 conversion facts
- checkpoint featurizer.fb [128,257] + window[400] are precomputed: embed
  as mel_fb/mel_window F32 tensors, no filterbank construction in Ring-0.
- BatchNorm1d in conformer conv folds into depthwise conv (eps 1e-5):
  W*=gamma/sqrt(var+eps), b=(b-mean)*gamma/sqrt(var+eps)+beta. Bit-exact.
- Subsampler: Conv2d 1->256 s2 + SiLU, then DW(s2)+PW+SiLU twice (freq
  128->16, time /8), Linear 4096->1280. Masking after each conv layer is
  equivalent to zero-padding the time axis per stage (valid-len chain).
- FFT twiddles: embed exact f32 table (256 cos/sin pairs) as a GGUF
  tensor instead of computing trig in ASM. log via x87 fyl2x.
- Encoder RMS eps is 2.44e-10 (tiny): compute variance in f64 on CPU
  paths or accept f32 rounding differences ~1e-6.
- Debug prints in Ring-0 handlers: `lea rdi,[str]` before a puts-style helper CLOBBERS rdi if rdi is live (chunk offsets, cursors) — the helper only restores rdi to its own entry value (the string). Push/pop live regs around every diagnostic print; a print between a call and its arg save/store can also clobber rax (serial helpers). Cost paid: WAV-walk 400s on >0.35s bodies traced to W1/LP prints (2026-12-15).


## P1b batched-decode lessons (2026-12-19)

- Loader asm (relocated image): `[symbol]` becomes RIP-relative, but
  `[symbol+reg]` falls back to disp32 absolute (base 0) and reads
  garbage at runtime. Always `lea` the base into a register first
  and index through it. (Engine binary at fixed VA 0x400000 is the
  exception.)
- A batched-step stub that only runs the head on stale activations
  can look "verified" (identical prompts -> identical tokens).
  Always compare against single-seq refs per slice (DB2CHK pattern:
  refs via dynamic forward(batch=2 dup-token) + head_in row0).
- Chunked copy bookkeeping: subtract clamped floats, not
  rows*row_width — overshoot makes `left` negative, rows computes
  0, and grid_y=0 launches stall the channel waits forever.
- Nested admission pinning: capture the outer TCB from
  http_gen_req+HREQ_CB_CTX; http_cur_tcb already points at the new
  request. Release the pin at generation end (.fin_all), not at
  partner finish — the outer keeps generating in between.
- Idle prompt loop must net_poll (try_read_key_dual + net_poll);
  HTTP/ARP otherwise only works while a generation runs.
- Nested-context flush_graph submits can stall on semaphore
  timeouts (~21 s each, boot-variant) while identical submits in
  the agent loop signal instantly; batch copies into one flush and
  gate risky paths default-off (env+392) behind the proven path.

## Co-residency, QMD L2 rotation & D7 seam lessons (2026-12-30)

- **QMD pushbuffer PA rotation must exceed GPU L2 capacity**: GA102 has a
  `6 MiB` L2 cache. Recycling only 2 pushbuffer slots (`128 KiB`) causes
  SKED to prefetch stale QMD lines on rapid `flush_graph` loops, hitting
  `100 ms` `R00000000` resubmit timeouts (~400 stalls per 8-window ASR).
  Rotating `pool_sel` across `128 x 64 KiB = 8 MiB` (`((rot & 63) << 21) +
  (((rot >> 3) & 15) << 16)`) while preserving `rcx` drops runtime
  `R00000000` stalls to `0` (`72 s -> 19.98 s` on 8-window ASR).
- **Dirty-gate GMMU TLB invalidation**: `m2_tlb_invalidate` polls BAR0 MMIO;
  calling it unconditionally on paths where no PTE changed wastes MMIO
  bandwidth. Gate it on `m2_tlb_dirty` set at every PTE write site
  (`m2_map_pages_4k`, `m2_map_pages_2m`, `m2_or_leaf_4k`, `slot_mux`).
- **Seam deduplicator boundary checks**: in multi-window ASR accumulation,
  reaching end-of-new-span (`rcx == seNL`) or start-of-accumulator (`rcx == 0`)
  at the end of the `j`-th word is a valid word boundary (`je .dt_wf_end`),
  not a mismatch; and if the entire new window matches the overlap suffix,
  skip emitting a trailing joiner space.
- **Caller slot preservation across nested & segmented chat**: `http_handle_chat`
  must push/pop `[http_active_slot]` across nested admission, and `seqb` must
  swap partner saved slot around `http_nested_begin` / `http_seqb_body` /
  `http_nested_end` so `SLOT_MODEL` and quota accounting never bleed across
  concurrent cross-arch requests.

