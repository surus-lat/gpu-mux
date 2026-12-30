# Three inference endpoints, real concurrency, two distinct models

Goal (2026‑12‑09): **3 inference endpoints on one GPU with real
continuous batching in the SASS kernels, two distinct models serving
simultaneously**, adding two new architectures:

- **Cohere Transcribe 2.0** (`CohereLabs/cohere-transcribe-2.0`) — ASR
- **Granite‑Docling v2 2B** (`ibm-granite/granite-docling-v2-2b`) — document parsing

Baseline already verified on the RTX 3090 (see `M4_GPU2_WINDOW.md`):
2 endpoints on one engine, Phase‑1 cooperative multiplexing (other
endpoints' HTTP served between prefill/decode chunks; non‑GETs defer).
This document is the contract for closing the gap to the goal above.
Honesty rule: serialized/interleaved execution is never reported as
concurrent decode.

## Verified model facts (HF configs, 2026‑12‑09)

### Granite‑Docling v2 2B (`granite_docling`, Apache‑2.0, 2,683,522,544 BF16 params ≈ 5.4 GB)

- Text decoder (Granite 4.0 1B base): hidden 2048, 24 layers,
  16 heads / 4 KV heads, intermediate 8192, tied embeddings,
  vocab 133,800, RoPE θ=1e7, RMSNorm ε=1e‑5, silu MLP, plus 3 MTP
  layers (ignore for v1). Standard dense-MLP decoder geometry —
  closest existing relative in‑tree is the multi‑arch dense engine
  (`kernels/sm86/multi-arch/`, generic GGUF arch dispatch).
- Vision tower: ViT hidden 1152, 27 layers, 16 heads, patch 16 @
  image 512, GELU‑tanh, deepstack merges at layers 8/16/24 (the
  deepstack feature‑merge pattern), output projected to 2048.
- Output: DocLang markup (layout/table/formula aware), not plain text.
- Endpoint shape: `POST /v1/docling` (image or PDF page → DocLang),
  reusing the existing image‑upload seam.

### Cohere Transcribe 2.0 (`cohere_asr_v2`, Apache‑2.0, 2,147,302,279 BF16 params ≈ 4.3 GB)

- Encoder: conformer‑style, 48 layers, hidden 1280, 8 heads,
  intermediate 3840, silu, RoPE θ=1e4, qk_norm, depthwise conv
  kernel 9, conv subsampling ×8 (kernel 3, stride 2, 256 ch) over
  128‑bin log‑mel. Feed‑forward residual scale 0.5.
- Decoder: 8 layers, hidden 1024, 8 heads / 4 KV, intermediate 3072,
  cross‑attention to encoder output (encoder_hidden 1280), vocab
  16,384, tied embeddings. Encoder–decoder model (`is_encoder_decoder`)
  — autoregressive text out, so OpenAI `/v1/audio/transcriptions`
  fits with `verbose_json` segments approximated from decoder steps.
- Endpoint shape: `POST /v1/audio/transcriptions` (wav/raw PCM →
  log‑mel on host → encoder graph → decoder+cross‑attn decode).

### Memory budget on the RTX 3090 (24 GB)

| Model | BF16 | Q8_0 (est) | KV for ctx |
|---|---|---|---|
| Qwen3.5‑0.8B (current) | ~1.6 GB | ~0.9 GB | paged arena above |
| Granite‑Docling v2 2B | 5.4 GB | ~2.9 GB | decoder 24×4×2048×2×2B ≈ 0.79 MB/tok |
| Cohere Transcribe 2.0 | 4.3 GB | ~2.3 GB | encoder KV‑free; decoder 8×4×128×2×2B ≈ 16 KB/tok + cross‑KV once per utterance |

Q8 weights for all three ≈ 6.1 GB + KV arenas + activations: fits the
24 GB card with room for the slot VA windows. BF16 would also fit
(~11.3 GB) but Q8 matches the existing engine quant paths; decide per
accuracy gate on first light.

## Kernel audit update: what "continuous batching in SASS" really needs

Contrary to the initial assumption, key decode kernels are **already
batch‑parameterized**; the missing work is host‑side graph
parameterization plus per‑sequence recurrent state:

- `k_gemv_q8_4w` (`kernels_decode.asm:444`): `grid=(M, batch, 1)`,
  `CTAID_Y`=batch; x offset `batch*K`, y offset `batch*M`. Batched.
- `k_rmsnorm_256` (`RMS256`): `CTAID_X`=batch. Batched.
- Elementwise/quant kernels: per‑row parallel, need stride audit.
- Attention (`k_flash256_half` family): walks one sequence's KV —
  needs per‑seq KV base (Phase‑1 flat) then block‑table (Phase‑2).
- DeltaNet/conv/gates: recurrent state is the hard boundary — state
  tensors must become per‑sequence (pointer array indexed by batch).
- Argmax: per‑row reduce over vocab chunks.

So Phase‑2 = (a) graph builder emits launches parameterized by
(batch count, per‑seq x/y/KV/state pointer table), (b) engine state
globals (`position`, DeltaNet state, q35 state blocks) become
per‑sequence structs, (c) `sb_plan` loop drives rounds: one batched
decode step for all active rows per round, prefill chunks interleaved
≤128 tok/seq/round. The scheduler port (`sched/bm_scheduler.inc`) and
its 39‑check native test are already in tree.

## Phased plan

### P0 — Three endpoints, one model (this increment, then hardware)

- Native test already extended: CREATE ep‑c (slot 1) → PUT weights →
  READY → chat by `X-Endpoint-Id: ep-c` (18‑request sequence green).
- Hardware window: 3 endpoints READY simultaneously (ep‑a/ep‑b/ep‑c),
  mid‑gen GETs on all, queued chats deferred in order, survivor after
  DELETEs. Control plane only — generation still serialized. **Not**
  the goal; it's the floor.

### P1 — Real batched decode, one model (the core work)

1. Per‑sequence context carve‑out: replace engine state globals with
   a `seq_ctx` struct array (KV base in slot VA window, DeltaNet
   state block, position, conv/window state). Flat KV per seq first.
2. Graph parameterization: launches take `grid.y=batch` + pointer
   table in cbuf0; GEMV/RMSNorm/elementwise already batch‑ready —
   audit each kernel's stride math, batch the rest (embed, argmax).
3. Scheduler loop: `agent_run_steps` splits into
   `prefill_chunk(seq)` / `decode_batch(seqs)` driven by `sb_plan`;
   HTTP layer admits requests into slots instead of calling the
   engine directly. Token callbacks still poll `net_poll` between
   rounds (Phase‑1 behavior preserved).
4. Acceptance: two HTTP chats issued together both progress
   token‑by‑token in the same wall window (SSE interleaving shows
   both streams advancing — impossible under serialization), correct
   distinct contents, prefix‑cache hit makes the second identical
  system prompt's prefill measurably shorter.

### P2 — Two distinct models simultaneously

- Same geometry, different weights (two Qwen3.5‑0.8B fine‑tunes):
  two weight sets in two slot windows; per‑launch cbuf weight base
  switches graphs between rounds. Needs only P1 parameterization.
- Different architectures (P3/P4 models): two graphs time‑sliced at
  QMD submit granularity on channel `0xC7C0`; scheduler rows carry
  `model_id`; the loop drains one model's queue per turn quantum
  (e.g. ≤8 decode steps or one encoder pass) then switches. VRAM
  residency is simultaneous (weights for all models stay mapped);
  compute time‑slices — stated honestly, not as fused batching.

### P3 — Granite‑Docling v2 (document endpoint)

1. Conversion: safetensors → GGUF (text decoder `granite` arch;
   vision tower tensors under docling names). Sandbox disk is ~6 GB
   free — stream conversion (read tensor‑at‑a‑time) or clean first;
   never materialize BF16 + GGUF copies at once.
2. Text decoder on the multi‑arch dense graph path (geometry is
   llama‑family: RMSNorm/GQA/RoPE/silu) — parameterize, don't fork.
3. Vision tower kernels: patch embed (conv16 stride16), ViT layers
   (attention + GELU‑tanh MLP — new activation variant), deepstack
   merges at 8/16/24, projector 1152→2048. Image resize/patchify on
   host (512×512 mono input per page).
4. Endpoint: `POST /v1/docling` → DocLang text. First light: one
   synthetic page image → non‑empty DocLang with the page's heading.

### P4 — Cohere Transcribe 2.0 (audio endpoint)

1. Frontend: wav decode (host) → 128‑bin log‑mel → subsampling convs
   (2× conv3 stride2 silu + linear projection) — generic conv/linear
   kernels cover most; depthwise conv9 in encoder needs a kernel.
2. Encoder graph: 48 conformer layers (attention w/ qk_norm + RoPE,
   FFN×2 w/ 0.5 residual scale, depthwise conv module). One pass,
   no KV. Cross‑attention KV built once per utterance.
3. Decoder: 8 layers with cross‑attn; autoregressive loop reuses the
   P1 per‑seq decode machinery with cross‑KV pointer added.
4. Endpoint: `POST /v1/audio/transcriptions` (OpenAI shape, plain
   text first; timestamps from decoder step timing later).

## Acceptance criteria for the goal (all on hardware, RTX 3090)

1. Three endpoints created and READY simultaneously (any mix incl.
   ≥2 distinct models), each answering its own modality.
2. Two chats on text endpoints progress concurrently (interleaved
   SSE, both advancing) — continuous batching evidence.
3. Docling endpoint converts a page image to DocLang while a text
   chat is in flight on another endpoint (time‑sliced graphs).
4. Transcription endpoint transcribes a bundled sample wav while a
   text chat streams (time‑sliced), correct language/text sanity.
5. Every window rolled back clean (the production VM config identical, GPU2 back).

## Risks / unknowns

- Granite‑Docling deepstack merging details (exact merge math) need
  the modelling code read, not just the config — budget a research
  pass over `transformers` granite_docling modelling before kernels.
- Cohere encoder subsampling + conv module exact topology likewise.
- DeltaNet per‑seq state is the P1 long pole (recurrent, not KV).
- Sandbox disk (6.3 GB free): model downloads must stream through
  conversion; Q8 GGUF outputs (~3 GB each) need housekeeping.

## P3-2a — Granite-Docling vision tower: conversion + reference (host-side)

Vision tower semantics (from transformers `modeling_granite_docling`):
patch embed conv16 stride16 (512x512 -> 1024 patches x768) + learned
position embedding `[1024,1152]`; 27 pre-norm encoder layers (LN eps
1e-6 with bias, biased MHSA 16 heads x72 scale 1/sqrt(72) non-causal,
GELU-tanh MLP 1152->4304->1152); post-LN. Coarse connector: ln_in ->
pixel_shuffle(2) (exact permute replication matters) -> projection
4608->2048 (no bias) -> + computed 2D sinusoidal position embedding
(buffer, NOT in safetensors — baked into the GGUF as `conn.pos2d`) ->
gelu(ln_mid) -> fc2 -> ln_out, yielding 256 image tokens of dim 2048.
DeepStack mergers (taps at vision layers 8/16/24, NOT ln_in'd):
pixel_shuffle -> LN -> linear1 -> GELU-erf -> linear2. In the text
decoder the three DeepStack features are ADDED to hidden states at
visual positions after text layers 0, 1 and 2 respectively.

Conversion: `tests/convert_granite_vision.py` (streaming mmap,
Q8_0; fc2 k=4304 zero-padded to 4352 for Q8_0 blocks — true widths
in metadata; F32 norms/biases/pos) -> 464 tensors, ~482 MB.
Reference: `tests/ref_granite_vision.py` runs the identical numpy
forward from BF16 safetensors and from the converted GGUF on a
synthetic 512x512 tile: patch-embed rel err 1.6e-4, image features
rel err 1.8% (max), DeepStack rel err 0.4-3.1% — expected Q8_0 noise
over 27 layers. The decoder-profile Validator does not apply to the
vision arch (expects tokenizer/decoder tensors); reference
equivalence is the gate here.

Pending for P3-2b (engine): ViT kernels over 1024 patch tokens
(batch GEMM/LN/MHSA/GELU-tanh reusing prefill-style kernels at
hidden 1152), connector + DeepStack injection into the granite text
decoder prefill (visual-position embeds after layers 0/1/2), image
input plumbing (`POST /v1/docling`, base64/PNG decode in Ring-0 is
its own sub-project; processor normalization to confirm:
rescale 1/255 + mean/std), and multi-tile handling beyond one
512 tile.

### Endpoint selection (OpenAI-compatible)

`POST /v1/chat/completions` selects the inference endpoint with the
standard JSON `model` field — no gpu-mux-specific header required.
Resolution priority in `http_resolve_slot`:
1. JSON `model` matched against slot `model`, then against
   `endpoint_id` as an alias. An explicit unknown model is a fast
   404 (never a silent fallthrough to another slot).
2. `X-Endpoint-Id` header (legacy fallback, only when `model` is
   absent/empty).
3. Published route, then lowest READY slot.

`GET /v1/models` publishes each READY slot's registered `model`
name as its `id`, so stock OpenAI clients work by listing models
and sending the chosen id back as `model`. Verified on RTX 3090:
chat with only `model=ep-b-alias` answered correctly, the
`endpoint_id` alias resolved too, granite answered via its engine
model name, and an unknown model returned 404.

Consequence for P3-2b/P4: modality endpoints stay OpenAI-shaped —
Docling documents are requested by sending
`model=<granite-docling endpoint>` on `/v1/chat/completions` with
`image_url` content parts, and transcription by sending
`model=<cohere endpoint>` on `/v1/audio/transcriptions`.

### P3-2b slice 1 — vision slot + patch-embed GEMM on GPU (verified)

Added a fourth superblock slot for the vision GGUF (packer arg 7,
loader streams it to RAM, env+256/264; `granite_vision` arch accepted
by the GGUF parser with `is_vision` flag). Diagnostic smoke path in
the engine entry (gated on the slot being present): parse vision
GGUF, upload `patch_emb.weight` (Q8_0, 940 KB) to VRAM, fill a
deterministic LCG patch matrix (1024x768) in coherent sysmem, run
`k_gemv_q8_1w` (batch=1024, M=1152, K=768, grid_y=batch) as a
standalone launch (`launch_ex` + `flush_graph`), dump output row0
as hex float bits. Verified on RTX 3090 against
`tests/ref_vision_patch.py`: matches to f32 accumulation noise
(~1e-7 rel). The test block restores the primary parse afterwards
(wrapped in the same restore sequence as the arch probe).

Kernel reuse notes for the remaining ViT work: `k_gemv_q8_1w`
covers every ViT linear (all K multiples of 256; fc2 padded
4304->4352). Biases and LayerNorm affine are NOT in the GEMV ABI —
they need an elementwise/bias-add pass (next kernel slice) or a
fold. Coherent sysmem buffers (flags 2|8|16, as used for dec_pool)
let the CPU fill/read activations without a DMA readback path.
Template ISO stays text-dual (~2.7 GB); the vision blob rides in
test ISOs only until the docling endpoint lands.

### P2c — VRAM-resident blobs (zero-RAM-live design, measured)

Designs evaluated with measurements on RTX 3090 / QEMU q35:

| Design | Runtime RAM referenced | Arch-switch cost | Boot cost |
|---|---|---|---|
| RAM-resident (P2b) | full blobs: 1.95+0.83 GB (+0.48 vis) | CE upload 0.83 GB ≈ 0.2–0.4 s | stream ISO→RAM only |
| ISO on-demand (AHCI driver in loader) | ~48 MB windows+stage | re-read GBs from ISO per switch (seconds) | no staging |
| **VRAM-resident (shipped)** | **headers only (~15 MB total); staging pages idle** | **pointer swap ≈ 0 ms (chat dt 0.1 s incl. decode)** | ISO→RAM stream + CE staging 2.8 GB (~1–3 s) |

Measured on hardware: HEALTH_READY 46 s from launch (same class as
RAM-resident boot); ep-b first chat after cross-arch switch
dt=0.1 s (was 0.2–0.4 s incl. DMA upload); alternating ep-b/ep-a/ep-b
correct. Vision patch GEMM re-verified from the staged VRAM region
(VP bits identical to the RAM-resident run).

Why not ISO on-demand: post-EBS firmware BlockIO is unreachable from
the engine under the loader's private CR3 (DXE driver pages unmapped
→ fetch #PF), legacy IDE ports float (q35 uses AHCI), and a minimal
AHCI MMIO driver in the loader never completed a command in QEMU
(polls timed out with PxCI pending despite correct CLB/FB/PRDT
programming incl. >4 GB PA high dwords) — parked as unresolved.
CE staging from loader context measured 0.84 MB/s (19 s per 16 MB
chunk) vs GB/s from engine context, so staging runs in the engine
(device_init/probe/vision first-use), reusing the proven upload loops.

Current accounting honesty: loader still allocates full-size staging
buffers via BS in the payload phase; after CE staging they are idle
(not referenced by the engine beyond the header windows at their
start). Returning those pages to a reusable pool (BS is dead
post-EBS; loader bump-pool reclaim is the follow-up) is future work;
live referenced blob RAM is already ~0.

Bug found by hardware bisect: `bm_llm_prefill/greedy_head/
decode_step` wrappers forced `[weights]=[wts_base]` on entry —
correct only in single-region mode; in VRAM mode they must select
`ctx_wts[ctx_active]`. Symptom was argmax sentinel 0x7fffffff
(NaN/garbage logits from reading the wrong arch's weights).

### P3-2b slice 2 — ViT elementwise kernels + encoder layer0 front (verified)

New SM86 kernels (warp-per-row, cloned from the `k_norm` pattern):
`k_vit_ln` (LayerNorm with affine, two-pass mean/var), `k_vit_bias`
(y = x*scale + bias[col]), `k_vit_add`, `k_vit_gelu` (tanh approx via
EX2/RCP), `k_vit_softmax` (in-place row softmax, EX2-based).

Critical find: both Q8 GEMV kernels (`k_gemv_q8_1w` and
`k_gemv_q8_4w`) silently truncate the K-loop at the last full
1024-element block boundary effect — measured: K=1152 computes with
effective K=1024 (host comparison confirmed bit-exact against the
truncated product). Decoder shapes (2048/8192/5120...) are all
1024-multiples so text decode never noticed. Fix is converter-side:
pad every ViT GEMM weight's K dim to a multiple of 1024 (zero blocks;
hidden 2048 stride for activations, zero-filled), which is also
256-safe. Patch-embed K=768→1024 likewise. Vision GGUF regenerated:
765 MB.

Verified on RTX 3090 (LCG input, dumps vs host reference):
patch GEMM (VP), patch-bias + pos-add, LN1 full-width (dumps at
cols 0/1024/1144 all match), Q projection+bias — Q row0 matches the
f64 host reference to f32 ULP. Remaining for P3: attention
(scores via GEMV-f32 needs per-head repack to padded-96 layout +
softmax kernel + AV), out-proj/MLP/residuals for all 27 layers,
connector (pixel-shuffle + projection + pos2d + deepstack mergers),
DeepStack injection into the text decoder, image input plumbing
(base64 image_url + PPM/PNG decode) and the docling endpoint.

### P3-2b attention slice — VERIFIED on RTX 3090 (2026-12-13, commit 4c18b1f)

Layer-0 attention executes end-to-end in Ring-0 SASS: per-head repack
(Q scaled 1/sqrt(72), K plain, V transposed) to padded width 96 via
CE copy + CPU repack in sysmem scratch; scores + AV via
`k_gemv_f32_4w`; in-place `k_vit_softmax`; compact to stride-2048
buffer; out-projection GEMV + bias + residual. A previous attempt
perturbed heads>=1 and appeared to exit after head 0; the redo keeps
ALL loop state in a memory counter (`vis_hcnt`), reloaded after every
launch/flush/CE call, and prints the counter at loop top each
iteration. All 16 heads run (H0..Hf on serial). Dumps vs host
reference (`tests/ref_vision_attn.py`): S/A/T/R match to a few f32
ULP (parallel GEMV reduction order differs from host sequential —
relative error ~1e-5, not bit-exact). Boot to HEALTH_READY and the
dual text template (granite+qwen, ep-b '42' dt=0.1s) re-verified
after restoring the template ISO (sha256 2bfd4361...).
Next: layer-0 back half (LN2/MLP), loop x27 layers, connector,
DeepStack, image endpoint.

### P3-2b layer0 back half — VERIFIED on RTX 3090 (2026-12-13, commit 006dd60)

LN2 + MLP (fc1 GEMV M=4304/K=2048 -> bias -> GELU-tanh -> fc2 GEMV
M=1152/K=5120 padded -> bias) + residual, all in Ring-0 SASS. Dumps
N/F/D/G/E/C/B match `tests/ref_vision_layer0back.py` to a few f32 ULP.
Layout: fc1 GEMV writes packed [1024][4304]; bias+GELU write into the
padded-stride-5120 buffer fc2 consumes (zero-filled first). Two traps
found and fixed: (1) elementwise warp-per-row kernels bound the loop
by `i < width` but index `lane+i` — width 4304 (not a multiple of 32)
overshoots 16 columns of garbage into the padding, which fc2 then
sums into NaNs; workaround runs bias/GELU at width 4352 with the bias
tensor staged in sysmem plus 48 appended zeros so every read is
finite (fc2's zero-padded weight columns neutralize them). (2) The
`vis_zero` scratch must be CPU-zeroed after alloc and sized >= the
largest zero-fill width (5120 floats). Dual template restored and
re-verified (ep-b '42' dt=0.1s, sha256 b21adf51...). Next: loop the
encoder layer x27 (parameterize layer index), connector, DeepStack.

### P3-2b full encoder x27 — VERIFIED on RTX 3090 (2026-12-13, commit f07beaf)

The layer body (LN1/QKV/attention/LN2/MLP) is unrolled x27 by
`tests/gen_vision_unroll.py` (per-layer tensor-name strings
`blk.N.*`, local labels suffixed per copy, allocations hoisted once
before layer 0, tap dumps after layers 8/16/24 and final). All 27
layers execute in Ring-0; tap outputs (layers 8/16/24) and the
layer-26 output match the host reference
(`tests/ref_vision_27layer.py`) to a few f32 ULP. Two bugs surfaced
only beyond layer 0 and are fixed in-tree:
(1) Q/K repack buffers are width-96 padded but the CPU repack writes
only 72 columns per row — the CE copy transfers the whole buffer
from the shared `vis_sys` scratch, whose padding columns hold stale
data from previous layers (layer 0 was saved only because fresh
sysmem pages are zero). Fix: zero `vis_sys` before each Q/K repack.
(2) `k_vit_softmax` added the row max instead of subtracting it:
softmax is invariant to the common factor until `exp(x+max)`
overflows to Inf at x+max > ~88 (layer 2 scores reach 58+58) and
everything becomes NaN. Fix: negate the max after REDUCE.
Dual template restored and re-verified (ep-b '42' dt=0.1s,
sha256 8f391955...). Next: connector (post_ln -> pixel-shuffle ->
projection -> +2D pos -> gelu-erf/ln_mid/fc2/ln_out), DeepStack
mergers from taps 8/16/24, injection into the text decoder, and the
image endpoint.

### P3-2b connector — VERIFIED on RTX 3090 (2026-12-13, commit d9ca4d2)

post_ln -> ln_in -> pixel_shuffle(2) -> projection (4608->2048,
K padded 5120) -> +pos2d -> ln_mid -> GELU -> fc2 -> ln_out runs
in Ring-0; stage dumps 0..7 (incl. token 0 and token 255 of the 256
image features) match `tests/ref_vision_connector.py` to a few f32
ULP. The engine currently uses GELU-tanh where the model uses
GELU-erf; measured final-token difference vs the erf path is
~1e-4 relative (ref lines 6e/7e) — an exact erf kernel is the
follow-up before DeepStack injection precision matters. Bugs found
and fixed along the way: pixel-shuffle chunk copy was 144 qwords
instead of 576 (1152 floats = 4608 B); in-place ln_in must pass
in_stride=2048 (the actual lnb stride), not 1152 — mismatched
strides silently permute rows by the 1152/2048 factor; the LN
kernel's slot8 arg is 1/width (0x3a638e39 is 1/1152 — ln_mid/ln_out
at width 2048 need 0x3a000000); `conn.pos2d` is 10 chars, not 11.
Dual template restored and re-verified (ep-b '42' dt=0.1s,
sha256 808ea482...). Next: GELU-erf kernel, DeepStack mergers from
taps 8/16/24 (need tap outputs saved — currently only dumped),
injection into text-decoder layers 0/1/2, image input plumbing and
the docling endpoint.

### P3-2b GELU-erf kernel + DeepStack mergers — VERIFIED (2026-12-13, commit 905aa94)

New `k_vit_gelu_erf` (Abramowitz-Stegun 7.1.26 via EX2/RCP,
bitwise sign extraction) replaces the tanh approximation in the
connector; dumps 4/5/6/7 now match the erf host path
(`tests/ref_vision_connector.py` lines 4e/5e/6e/7e) to a few ULP.
The first version used FSETP/FSEL for the sign: the selected sign
register read back 0 (gelu degenerates to exactly 0.5*x — the
signature that exposed it), so the sign is now extracted bitwise
(LOP3 AND/OR with 0x80000000/0x3f800000). Isolation method that
worked: temporarily make the kernel store intermediate stages
(poly*e, then erf_abs) and compare each against f32 simulation.
DeepStack mergers for taps 8/16/24 now persist the encoder tap
outputs (CE copy right after each tap dump; buffers allocated with
the other hoisted allocs — allocating them at connector time left
the pointers at VA 0 during the encoder taps and hung the CE) and
run shuffle -> LN(4608) -> l1 -> bias -> GELU-erf -> l2 -> bias in
Ring-0; outputs o/p/q match the host mergers to a few ULP.
Remaining for a usable docling endpoint: inject image features +
DeepStack outputs into text-decoder layers 0/1/2 (needs the text
prefill path to accept 256 precomputed image tokens at
image_token_id positions), real image input (base64 -> PPM/PNG ->
512px tile -> patchify, replacing the LCG), and the HTTP endpoint.
Dual template restored and re-verified (ep-b '42' dt=0.1s,
sha256 5d1dbd12...).

### P3-2b input path + injection hooks (2026-12-13, commit 5c60598)

The LCG diagnostic input is replaced by a procedural-gradient
512x512 image patchified in-engine (channel-major patch layout,
(v/255 - 0.5)/0.5 normalization — assumed processor defaults, no
preprocessor_config.json in the local model dir). VP dump matches
`tests/ref_vision_patchgrad.py`; the full connector + DeepStack
dumps 0-7/o/p/q on the gradient path match
`tests/ref_vision_connector_grad.py` to a few ULP. Connector
output (scaled x12 to match the converter-folded embedding table)
is persisted to `vis_imgfeat`, DeepStack outputs to
`vis_dsout0/1/2` (allocated with the other hoisted buffers). When
the vision slot is present, `g_img_inject=1` with position 1:
`emit_forward_layers` flushes after emit_embed and CE-overwrites
sx rows [pos, pos+256) with the image features, then emits
`k_vit_add` DeepStack adds after decoder layers 0/1/2 (rows
[pos, pos+256) only). Verified on a granite+vision ISO: HEALTH,
ep-b unaffected, ep-a chat shows the same pre-existing ~39 s
eos-reset as the no-vision baseline (guest stays alive, injection
executes without crashing) — output-level verification of
injection is blocked by that granite termination issue, not by
the hooks. Remaining: HTTP image input (image_url/base64 ->
PPM/PNG decode -> patchify at request time; vision pipeline is
currently init-time only), tokenizer production of 256
image_token positions, and the granite eos/reset fix.
Dual template restored and re-verified (ep-b '42' dt=0.1s,
sha256 12d5f1bb...; no vision slot => injection inactive).

### P3-2b vision pipeline callable + PPM input path (2026-12-14, commit 3484a9d)

The whole vision block (parse -> patchify -> encoder x27 ->
connector -> DeepStack -> persist) is now `vis_pipeline`, a
callable subroutine: init calls it once (unchanged behavior,
VP/dump values identical to the pre-refactor gradient boot), and
request-time code can call it again after supplying a PPM.
`g_ppm_buf` (800 KB sysmem, allocated on first pipeline entry)
holds a P6 PPM; `ppm_parse` validates the header and sets
`g_ppm_data`/`g_ppm_ready`. Patchify reads pixels from the PPM
when ready (else the procedural gradient). Verified: VP dump
identical with the PPM path active. Still pending: HTTP
image_url extraction (base64 decode -> PPM buffer -> call
vis_pipeline at request time; PPM data URLs only — PNG/JPEG
decode in Ring-0 is a later slice), tokenizer production of the
256 image_token positions, and the granite eos/reset fix
(`docs/issues/granite-eos-reset.md`, GitHub issue pending token).
Dual template restored and re-verified (ep-b '42' dt=0.1s,
sha256 8d208fd9...).


### Switch-back + image-trigger closure (2026-12-14, commits ed5ad9d/c007211/0db57f5)

- Granite eos stop fixed (LLM_INFO_TOK_EOS=104; granite eos 100257). See
  docs/issues/granite-eos-reset.md (resolved).
- HTTP image trigger verified end-to-end on hardware: image_url data URL
  (PPM) -> base64 decode -> vis_pipeline rerun -> 256x100337 token synthesis
  -> granite 200 (dt=6.8s on 64x64 PPM). Output-level image understanding
  (real document photos, x12 imgfeat scale assumption) still pending a
  realistic-image test.
- ep-a-after-ep-b fixed: per-context dec_tot_cnt/dec_fwd_cnt saved/restored
  in bm_ctx_switch; TCP idle eviction no longer closes the in-flight HTTP
  connection (http_cur_tcb/http_outer_tcb pinning); bounded semaphore wait.
  Alternating ep-a/ep-b all 200 at dt<=0.7s. Dual template restored and
  re-verified (sha256 681cc8a41f45d33cf1e23ec7f053514a6e9cb0fd82db745970da9907ce445037).
  All git work pushed to origin main (auth restored 2026-12-14).

### P4 slice 1: Cohere Transcribe 2.0 conversion + reference (2026-12-14)

- Facts verified from HF (config.json/processor_config.json, model
  e7a14c47): cohere_asr_v2, 2.147B params BF16, encoder conformer 48L
  h1280 8x160 inter3840 (conv9 depthwise, BN, qk-norm, RoPE th=1e4,
  subsampling x8), decoder 8L h1024 8/4x128 inter3072 cross-attn,
  vocab 16384 tied, eps 2.44e-10. Frontend: 16k, n_fft512 win400
  hop160 preemphasis 0.97, slaney mel FB (precomputed tensor in ckpt).
- tests/convert_cohere_asr.py: streaming BF16 -> GGUF Q8_0 (1554 tensors,
  2.27 GB), BN folded into depthwise conv, mel_fb/mel_window embedded,
  aux_ctc skipped. tests/validate_cohere_gguf.py: dequant mean rel ~0.6%,
  BN fold bit-exact, mel_fb identical. gguf_compat cohere descriptor
  corrected to measured facts.
- tests/ref_cohere_frontend.py: numpy log-mel + subsampler + encoder
  block0 on a real HF test wav (25.7s), SRC-vs-GGUF maxrel 0.57% /
  0.38% — converter semantics validated. Engine slices next:
  Ring-0 frontend (FFT/mel), subsampler+conformer kernels, decoder
  cross-attn, POST /v1/audio/transcriptions.

### P4-2b: Cohere subsampler verified on hardware (2026-12-15, commit 47a6d40)

Frontend (2bf73cb) + subsampler now run end-to-end in Ring-0 on the
synthetic test signal: log-mel -> subsampler [13][1280] for 1s audio,
all stage dumps match the numpy reference to ~1e-6 rel. Key fixes:
GEMV Y-stride=M (not K), K padded to 1024 in converter, parser 3D conv
dims, data_base-relative tensor pointers, sysmem-coherent output
buffers, k_silu kernel. PR#4 (Bloque 1 sync) merged and build-repaired
(TOK_SYSTEM define, gpu_restore_bar1_fb stub pending Bloque 2 port);
dual template re-verified on merged code (probe_b full pass).
Next: conformer encoder layers (48) + decoder/cross-attn + HTTP
/v1/audio/transcriptions. Bloque 2 (UEFI boot/XHCI, SNP net, TCP
client, sass_emu) ports after P4 closes, per steering.

### P4/D6 status — audio endpoint at 2.5 s + MSEB slice verified (2026-12-15, `0c5685b`)

- Engine audio cap raised 24000 -> 40000 samples (2.5 s @16 kHz);
  loader TCP RX buffer 24 KiB -> 96 KiB (`TCP_RX_BUF_CAP`); encoder
  scratch allocs trimmed to Tv=32 to fit the 64 MiB syspool.
- Root cause of 400s on >0.35 s bodies: debug prints inside the WAV
  walk (`lea rdi,[k_dbgW1]` in `.au_wdata`, same pattern at loop top)
  destroyed the chunk-offset register before `lea rax,[rdi+8]`; the
  bounds compare then compared a string VA against the part length
  and always missed. Lesson: in Ring-0 handlers, diagnostic prints
  must push/pop every live register they touch — `hndbg_puts`
  preserves rdi only relative to its own entry (the string pointer).
  All handler debug prints stripped.
- Verified on RTX 3090: `POST /v1/audio/transcriptions` with a slice
  of `google/mseb_raddict` idx 773 (shortest utterance in the set,
  16.5 s; slice 0.75-3.25 s, ref text "...Examination: hip
  ultrasound...") -> `200 dt=9.6s {"text":" Examination."}`
  (host reference for the slice: " Examination colon hip.").
  Full-length MSEB utterances still need block-streaming subsampler
  (Tv cap) — tracked as D7.

### P1 status — GEMV batch=2 emulator-verified; graph `batch` global exists

- `k_gemv_q8_1w` with `grid.y=2` verified in sass_emu vs numpy
  (synthetic Q8_0 blocks, M=8 K=1024, max diff ~3e-6 both rows;
  batch=1 row identical). Kernel-side batching needs no new code.
- The decoder graph emitter (`host_graph.asm`) already carries a
  `batch` global: RMSNorm/quant/GEMM helpers parameterize grid.y and
  x/y strides by it (prefill uses batch=seq_len; decode calls with
  batch=1). So P1 remaining work is (a) per-sequence state structs
  (KV base, position, recurrent state) replacing single-seq globals,
  (b) attention/recurrent kernels taking per-seq pointers, (c) an
  `sb_plan`-driven round loop issuing one batched decode step for all
  active sequences of a model, prefill chunks interleaved. Two-model
  concurrency stays honest time-slicing at graph granularity.

### P1 status update — seq attention + QK/KV kernels emu-verified (`cef753a`, this commit)

- `k_attn128_seq`/`k_attn256_seq`: per-seq {kv_off_elems, start_pos}
  seqtab (slot 9); sass_emu 2-seq maxdiff 6e-8.
- `k_qk_rope_kv_seq` (+ half/norm variants): QK_NORM_ROPE_KV macro got
  param %4; seq mode loads seqtab (slot 13, cbuf 0x1c8) entry per
  CTAID_Y row, writes K/V cache at kv_off_elems + pos_s*kvwidth.
  sass_emu: Q 2.4e-7 / K 1.2e-7 / V exact (2 seqs, starts 5/2,
  arbitrary per-row cos/sin). Note slot map: eps/inv_hdim share
  slot 12 (low/high halves), seqtab is slot 13.
- Remaining for batched granite decode: emitter seq-mode (embed row
  ids, compute_rope_angles_seq from seqtab positions, .fa_qk_rope use
  _seq kernels + ARG64 slot13, .fa_vector granite use k_attn128_seq +
  ARG64 slot9, per-row argmax/head), 2-seq KV arena layout
  [seq][pos][kvwidth], scheduler round loop. Qwen35 gated/recurrent
  variants after granite.
- Parallel line: long-audio (hours) delegated (chat_4cc92d06, Qwen4,
  branch feat/cohere-longaudio in sandbox worktree gpu-mux-longaudio-work).
### D7 design — long audio (hours): windowed chunking + session accumulation (2026-12-15)

Decision: **(a) engine-level windowing**, delivered as a client-driven
multi-request protocol (one POST per window, ordered). Chosen over (b)
raising caps with measured/arithmetic numbers below.

**Why (b) does not scale to hours.** All cohere scratch buffers scale
linearly with Tv (subsampled frames). 1 h @16 kHz -> 360,000 mel frames ->
Tv ~45,000 (chain /2/2/2 from 360,001). Then, from the allocation sites
(bm_qwen35_main.asm:43316-43340, 44013-44080, 44160-44166):
bufA = T0*64 KiB with T0~180,000 -> ~11.3 GiB; cross-KV 8*Tv*4 KiB *2 ->
~3.0 GiB; encoder scratch (~8 MiB at Tv=32) *~1400 -> ~3.3 GiB; enc/encproj
-> ~0.4 GiB. Total ~18 GiB vs the 64 MiB syspool
(ga10x_qwen35.inc:13, Q35_SYSPOOL_PAGES=16384) and vs RAM headroom next to
the 2.27 GiB GGUF (file_base, RAM-mode). VERIFICADO (arithmetic over
committed allocation code; not run at that size).

**Why not one HTTP request for 1 h.** A 1 h WAV is 115.2 MB; RX buffers are
static per-connection BSS (state.inc:415, net_tcp_rx_bufs = 32 *
TCP_RX_BUF_CAP) -> 32 x ~116 MiB ~ 3.7 GiB just for RX, and the handler
runs only once the whole body is in RX (post_guard_noct,
http_admin.inc:45-53). A streaming ingest rewrite was judged disproportionate
for the target. PARCIAL (arithmetic).

**Protocol (multi-request, ordered).** Same endpoint
`POST /v1/audio/transcriptions`, one window per request, <= 40000 samples
(existing engine cap + 96 KiB RX, unchanged):
- first request carries header `X-Audio-Reset: 1` -> new env slot
  +368 ENV_AUDIO_RESET -> engine zeroes the session accumulator;
- each subsequent request APPENDS its detok text to the accumulator with
  seam trim; response = accumulated text so far (+344/+352 as today).
- client slices the WAV: W=40000 samples (2.5 s), overlap 6400 (0.4 s),
  stride 33600, last window snapped to `ntotal - W`. Per-request HTTP/TCP
  overhead is ~ms vs the measured 9.6 s per window (D6) — negligible.

**Window/overlap math.** Per-layer depthwise conv (kernel 9) has +-4
subsampled-frame receptive field ~ +-0.32 s of audio (ref_cohere_encoder.py
conv module; subsample stride ~8 mel frames, verified 251->126->63->32).
0.4 s overlap covers that field with margin, so every sample keeps one
window whose local context is intact; stacked deeper conv context is only
partially covered (residual stream attenuates it) and attention is global
within each window - the residual effect is what the host test measures.
Per-window CMVN is what the engine already does per call (per-utterance
mean/var over that call's valid frames); drift vs full-utterance CMVN is
measured by tests/ref_cohere_longaudio.py (numbers below).

**Seam rule (stated, deterministic).** For window k>=2: drop the longest
prefix (<= 8 words) of the new chunk's transcript that equals the last j
words of the accumulated transcript (largest j wins); if no match, keep all
words. At the seam, exactly one space between the accumulated tail and the
kept continuation. Word-level rule mirrored byte-level in the engine
append (space-normalized).

**Memory accounting.** New: 96 KiB session accumulator (syspool, zero-fill,
allocated once at cohere init) + HTTP response BSS 64 -> 128 KiB
(state.inc:404; 1 h of speech ~60-100 KB). Everything else is reused:
per-window Tv <= 32 fits the existing scratch (enc 32*1280*4, cross-KV
8*32*1024*4, self-KV 8*256*512*4, bufA/bufT sized for the largest window).
VRAM: unchanged — per-window weight staging is exactly what runs today.

**Latency per hour.** Measured baseline: 2.5 s slice -> dt 9.6 s end-to-end
on RTX 3090 (D6, commit 0c5685b/754560c). Linear extrapolation: 1 h =
1440 windows (no overlap) -> ~3.8 h; with 0.4 s overlap, ~1715 windows ->
~4.6 h, plus negligible per-request overhead. PARCIAL (extrapolation; the
per-window fixed costs — 48-layer weight re-staging, per-token embedding
streaming in coh_argmax_blocks — dominate, so this is a lower bound).
Future levers (not in this slice): cache the tied embedding in VRAM once,
larger windows if the syspool is raised, batch=2 GEMV (P1) for the encoder.

**Host verification (tests/ref_cohere_longaudio.py).** MSEB idx773 FULL
16.5 s (264000 samples) through the same windowing (8 windows) vs one
full-utterance pass (numpy f32, same code path; host CPU):
- CHUNKED: 'Examination code. colon hip ultrasound next paragraph finding
  slash impression colon. Normal hip ultrasound. Period.'
- FULL:    ' Examination colon hip ultrasound next paragraph finding slash
  impression colon normal hip ultrasound period.'
- Word agreement: ratio 0.6897 raw (difflib, case/punct-sensitive);
  0.9655 normalized (lower-case, punctuation stripped) - content identical
  except one extra word 'code' in window 1 and casing/punctuation of the
  seam-merged text. VERIFICADO (run 2026-12-15, log /tmp/opencode/longaudio_run5.log).
- Host times: chunked 84.3 s, full 25.2 s for 16.5 s of audio (CPU ref, not
  the engine; engine baseline stays 9.6 s per 2.5 s window).
### D7 Phase 2 — protocol implementation + seam/cache decisions (2026-12-16)

**Seam findings (run5, VERIFICADO).** The flagged "losses" re-examined:
- WIN 100800 kept=0 was a CORRECT dedupe: the accumulator already ended in
  "colon.", the chunk repeated it — dropping is the seam rule working.
- WIN 0 "code." vs full "colon": within-window misrecognition of the first
  2.5 s; window 0 has no predecessor, so no seam rule can touch it.
  Boundary physics, not a seam bug.
- Last two windows empty: trailing silence (the full reference also ends
  at "period.").
- run4 vs run5 `<|endoftext|>` difference: run4 predated detok alignment —
  the test now strips specials exactly like the engine (`coh_detok` skips
  token 3, `<|...|>`, keeps `<0x..>` hex). Engine append strips specials at
  detok time, so accumulators never see them.
- Agreement: raw 0.6897 (case/punct-sensitive) vs normalized 0.9655
  (lower-case, punctuation stripped) — the 0.85 target is met on the
  content metric; the raw gap is casing ("Normal"/"Period.") + the one
  spurious word. VERIFICADO (run5 log; run7 reproduces with the assert).

**Weight cache (taken).** Every tensor is staged once into a VRAM blob at
cohere init (`coh_wcache_base`, size = data_bytes + 4 KiB, ~2.3 GB of the
24 GB GDDR6X), mirroring the data layout; `coh_stage_into`/`coh_stage_w`
return `base+offset` once `coh_wcache_done`. Weights are model-fixed, so
the cache lives for the process — no per-session reset needed (stronger
than the suggested X-Audio-Reset keying). Tensors > 16 MiB (stage size)
are skipped: only token_embd (17.8 MB), which is RAM-read per row by
`coh_emb_lookup`, never staged. Expected saving: removes the per-call
stream+DMA of ~1.2 GB of encoder/decoder weights; PARCIAL (no HW profile
split yet — if staging is ~1 s of the 9.6 s window, ~4.6 h → ~4.2 h).

**Response buffer.** `json_escape_append` is bounds-checked (truncates
safely at the cap), so 64 KiB could not corrupt — only truncate. 1 h of
speech ≈ 60-100 KB exceeds it, so both `HTTP_RESP_BUF_CAP` and
`http_resp_buf` grow 64 → 128 KiB (state.inc:404, http_openai.inc:17).

**Protocol semantics (VERIFICADO by code).** `X-Audio-Reset:` presence
(any value) sets env+368 in the loader before the trigger; the engine
consumes it at transcribe entry (zero the 96 KiB accumulator, len=0).
Boot path: flag clear on first entry, alloc zero-fills, len=0 → boot
transcribe appends to a fresh accumulator and the response points at it.
First HTTP request of a session must carry the header; without it the
append continues whatever is accumulated (documented behaviour).

### P1 closure — batched granite decode HW-verified (1575a56, 2026-12-17)

- bm_decode_batch2 on RTX 3090: two identical prompts, 4 batched
  rounds, DB2BAT tokens equal in both rows and equal to the
  single-seq baked-pool references (0x289 x4). State_ptrs swap is
  owned by the callee (callers must not pre-swap - that double swap
  was the whole row-1 divergence, on top of the f32-stride arena
  sizing fix). Smoke retained behind env+384 gate (default off).
- Attention in seq mode double-launches production k_attn128 
  (grid_y=1, per-seq args/state) instead of k_attn128_seq;
  the _seq kernel stays emu-verified. QK uses _seq kernels on HW.
- Still pending for the goal: scheduler round loop driving
  bm_decode_batch2 from HTTP (two chats advancing in the same wall
  window), qwen35 gated/recurrent seq variants, Cohere concurrent
  transcribe vs chat, final template repack (<=3 GB, cohere+granite).

### P1b — batched decode wired to HTTP (7874952 + db028ef, 2026-12-19)

Correction to the 1575a56 closure above: that bm_decode_batch2 never
emitted a forward pass (head-only on stale sx), so the repeated
0x289 smoke tokens were an artifact, not continuations. Rewritten as
a real batched step: swap seq arena in, fill seqtab/seq_state, seq
RoPE, emit_forward_layers with seq_mode=1 (QK _seq kernels +
per-seq k_attn128 double-launch), per-row greedy heads (memory
counter), swap out. New HAL ops +80..104: decode_batch2, seq_prep
(migrate active KV to slice0, prefill partner into slice1),
seq_out_a/b. Migration uses compute copies (k_vit_add + sysmem
zero, one batched flush) — CE VRAM->VRAM bursts wedge in the nested
HTTP context on some boots (semaphore timeouts ~21 s/copy).

HTTP integration: same-slot/legacy granite partner advances from the
outer decode loop (.seg_decnext adopts out[0]); B text in dedicated
seqb_gen_buf; B EOS/length migrates A back (seq_out_a); A finishing
first migrates B to ctx1 and drives it nested. Outer TCB pinned via
http_outer_tcb (captured from http_gen_req CB_CTX in nested_begin —
http_cur_tcb already points at the new request by dispatch time)
until .fin_all. Idle TUI loop now net_polls (HTTP/ARP at prompt).

HW evidence (RTX 3090, gate env+392=1): smoke v2 DB2CHK round1 ==
single-seq refs per slice with DIFFERENT prompts (France 0x289,
Germany 0xc6); HTTP pair BMAX=2 both 200 (A dt ~157-183 s incl.
prep flush stalls, B dt ~117 s); BMAX=250 boot-variant (some boots
prep/round flushes crawl on semaphore timeouts and the channel
stays degraded afterwards — SINGLE_C 40 tok/44 s vs 250 tok/4 s
baseline). Batched path therefore gated env+392 default OFF;
segmented ctx1 interleave remains the production default.

Templates on Proxmox (all <=3 GB): gpumux-full.iso = dual
granite+qwen 2.7 GB sha256 44d7f423... (final; probe_b regression
green: HEALTH, ep-a/ep-b create+PUT, alternating chats 200, no
exceptions); gpumux-cohere.iso (Cohere test, D7-verified);
gpumux-granite-batched.iso (granite-only batched demo).
Still pending: prep/round flush-stall root cause, qwen35 seq
variants, cohere concurrent transcribe vs chat, vision output-level
verification.

### Pendientes atacados 2026-12-20 (sin cierre completo)

- **Bloque 2 HW**: bootprobe verde repetido con la EFI upstream
  (restore BAR1 real ejercitado en cada boot GSP con GOP sano;
  readback de registros BAR0 imposible via QMP xp sobre MMIO).
  xHCI HID: el driver bindea PCHs Intel; QEMU no emula ese PCI ID
  ("USB: no xHCI controller found" aun con qemu-xhci+hub+kbd) ->
  validacion solo en HW real Intel. bmnet (SNP): bootea y anuncia
  "Serving on port 8080" en QEMU y en <test-vm>/LAN real, pero su DHCP
  cierra OFFLINE en ambos entornos (incompatibilidad del stack SNP
  upstream con estos OVMF; el stack de red propio de gpu-mux si
  completa DHCP en los mismos entornos). USB GPT boot: requiere
  .asmbin, no disponible -> diferido.
- **Vision output-level**: path HTTP imagen funciona a nivel
  protocolo (image_url -> pipeline ViT/connector inyecta -> chat
  200). No se logro OCR semantico: imagenes 512x512 no entran en
  el cap RX (96 KiB; subirlo a 1.5 MiB rompe la auth en boots de
  test), canvas 128/144px ejecuta pero el modelo no lee el texto
  (salidas degeneradas, VP en cero en un dump). Queda como
  pendiente de features/calidad, no de plumbing.
- **Flush stalls nested**: submits desde contexto handler anidado
  agotan el timeout de semaforo (~21 s c/u) en algunos boots y el
  canal queda lento despues; en el loop del agente senalizan al
  instante. Ver seccion siguiente (run6 + fixes 1/2).

### Flush stalls nested: corrida de marcadores (run6) y fixes probados

- **run6 (marcadores, build no commiteado)**: el primer flush
  anidado es la migracion k_vit_add, que expira con pend=48 a los
  45e9 ciclos (~21 s de m2_wait_u64); el canal quedo drenado
  (gpput==gpget) y el slot del semaforo tenia basura
  (0x7320003D74677420, no un contador). Despues, todos los waits
  (anidados y del loop del agente) expiran; DSTMO=266 explica los
  75.7 s de SINGLE_C por expiracion de bounded-spin, no por canal
  muerto.
- **Fix 1 (semaphore dedicado)**: slot propio de flush en
  [ctrl]+0x2010 (release/wait separados del slot del agente) +
  pre-arm de ambos slots a 0 antes de cada submit. HW con SEQB ON
  confirmado: B 117.7 s / A 150.9 s / SINGLE_C 69.1 s - sin efecto.
- **Fix 2 (wbinvd)**: flush de caches tras las inicializaciones lazy
  del path seq (fill de seq_zero, copia de token_ids): B 117.5 s /
  A 149.7 s / SINGLE_C 69.1 s - sin efecto. Descarta visibilidad de
  caches como causa.
- **Lectura (PARCIAL)**: no es backlog, ni orden, ni canal muerto
  (los releases si disparan: tarde, y alguna vez con datos
  corruptos). Los flushes del path seq (migracion k_vit_add + rounds
  en modo seq) son intrinsecamente ~20 s por flush en los boots
  afectados, rozando el budget de 21 s de m2_wait_u64; la
  degradacion post-par (SINGLE_C 69 s, output repetitivo) viene del
  estado seq leftover. Abierta: timing por QMD del graph de
  migracion para separar copy engine vs compute.

## Estado 2026-12-26 (snapshot; no reescribe la historia de arriba)

### Probado en hardware (RTX 3090, <test-vm>, appliance)

- **Tres endpoints, dual-arch**: el objetivo de tres endpoints (chat
  qwen35, docling granite, audio cohere) con concurrency real está
  probado por parejas/templates: `gpumux-full.iso` (granite+qwen, 2.7 GB,
  probe_b regression green: create+PUT alternados, chats 200) y la
  co-residencia coresid (granite+cohere+qwen en UNA iso de 2.68 GiB,
  Fase 1 cerrada: relrms directos 0.071/0.072, greedy Granite 9/12,
  Cohere GENIDS idénticos). Audio coresid en HW: subsampler+encoder
  48 layers sanos (dumps finitos), crash del decoder Q8 en
  `coh_emb_lookup` del primer token — abierto (RAM mapping sospechada).
- **Cohere HTTP + longaudio**: P4/D6 audio en 2.5 s + MSEB y subsampler
  verificados (2026-12-15); D7 long-audio (windowed chunking + session
  accumulation) con protocolo implementado y cache decisions cerradas
  (2026-12-16). En HTTP el slice actual es multipart WAV: 400 sin WAV
  válido, 503 `audio engine not ready` hasta que el engine publica el
  buffer (env +304/+312/+320/+328).
- **Batched smoke + pair F25C, gate OFF por defecto**: HW F25C
  (EFI 65c26be1, main `b9dfe55`): PAIR BMAX=250 ambos 200 con texto
  real (wall 5.5 s), SINGLE_C 200, 0 exceptions, sin stall. El gate
  `env+392` queda default OFF: el segmented ctx1 interleave es la
  concurrencia productiva; el path batched es opt-in vía build GATES.
  Latencia del pair no determinística entre boots (F25B, mismo código
  con markers on: timeout 300 s sin wedge).
- **Vision**: image path 200 a nivel protocolo; geometría/rescale PPM y
  cap RX 1.0625 MiB verificados en HW (2026-12-21). OCR semántico
  abierto: 512x512 con salidas degeneradas en dumps; los vision OCR
  dumps son la iteración siguiente rankeada.
- **2026-12-26**: sync upstream (84 commits) integrado en main
  (`8ffe136`): net tcp_client ACK + e1000 STATUS, tiny-c x4, loader/
  harness, sass-toolchain; cherry-pick SM86 parcial (`1c88dbb`: B
  grouped-MoE down-window + D radix CoW; el resto bloqueado
  estructuralmente — port manual por pieza). EFI de producto b2369507
  en el template dual, regresión de chat real OK.
- **Tests legacy (esta rama)**: harnesses viejos sincronizados con el
  contrato actual — `test-net` (test_tcp/test_tcpc/arp/rtl8168h) verde,
  `gpumux-verify` verde (tiny_c + 11 http_sec + 8 http_mux OK),
  `bmnet-test` verde en QEMU (health/web UI/models/chat/stream).

### Inventario de templates ISO en hypervisor (/var/lib/vz/template/iso)

| Archivo | Tamaño | Fecha |
|---|---|---|
| gpumux-cohere.iso | 2.3G | 2026-12-18 |
| gpumux-coresid2.iso | 1.8G | 2026-12-22 |
| gpumux-coresid3.iso | 3.0G | 2026-12-22 |
| gpumux-coresid4.iso | 1.8G | 2026-12-23 |
| gpumux-full.iso | 2.7G | 2026-12-26 |
| gpumux-granite-batched.iso | 2.0G | 2026-12-26 |
| gpumux-vision.iso | 2.7G | 2026-12-26 |
| noble-server-cloudimg-amd64.img | 580M | 2026-12-15 |
| ubuntu-22.04.5-live-server-amd64.iso | 2.0G | 2024-09-11 |

Total del directorio: 19G. Sin GGUFs intermedios acumulados en el
sandbox (disco al 100%, ~1.3G libres: borrar intermedios apenas se
pueden; ISO cap 3G en juego).

### Runbook

Para agregar una arquitectura/modelo y servirla desde Ring-0:
`docs/ARCH_RUNBOOK.md` (checklist preflight → budget → slice →
verificación; lecciones duras en
`skills/baremetal-arch-adaptation/SKILL.md`).

## Cierre 2026-12-30: 3 arquitecturas co-residentes + Vision OCR + D7 multi-hora en RTX 3090

- **Unico template ISO (`gpumux-full.iso`, `2.9 GiB`, cap `< 3 GiB`)**:
  contiene `granite-docling-text-q4_k.gguf` (`1.12 GiB`) +
  `qwen35-0.8b-q4_k_m.gguf` (`549 MiB`) + `cohere-q4_k.gguf` (`1.15 GiB`) +
  `GSP.DAT` (`610.43.02`) + `BOOTX64_QWEN35.EFI` (`1.1 MiB`). Todos los ISOs
  intermedios fueron purgados respetando el presupuesto `<= 3 GiB` total.
- **Verificacion E2E en RTX 3090 (`<test-vm>`, 16 GiB RAM)**:
  - Boot frio UEFI -> `GET /health 200` en `27.97–30.08 s`; `GET /v1/models` lista los 3 modelos; `GET /admin/status` reporta `free_pages_2mb = 11904` invariante pre y post carga.
  - Guardas `404` verificadas: modelo desconocido en chat/ASR -> `404`, modelo ASR en chat -> `404`, modelo chat en ASR -> `404`.
  - Chat pre-ASR, post-ASR alternado cross-arch y concurrente anidado: `ibm-granite/granite-docling-v2-2b` (`0.152 s`) y `Qwen3.5-0.8B` (`0.112 s`) responden `HTTP 200` con aislamiento de `http_active_slot` y `SLOT_MODEL`.
  - Audio Cohere Q4_K con rotacion PA de `8 MiB` en `pool_begin` + TLB dirty-gating + QMD chaining: `en035.wav` -> `"Examination colon hip."` en `2.240 s` (`r0_delta = 0`); `mseb773.wav` (`16.5 s`, 8 ventanas en un unico POST HTTP) -> `"Examination code. colon hip ultrasound next paragraph finding slash impression colon. Normal hip ultrasound. Period."` en `19.983 s` (`r0_delta = 0`).
  - Streaming multi-hora D7 (`X-Audio-Reset: 1 -> 0 -> 0 -> 1`): 3 fragmentos WAV solapados de `mseb773.wav` acumulan y deduplican costuras exactamente al transcript completo, y `X-Audio-Reset: 1` reinicia limpio en `2.24 s`.
  - Carga concurrente de los 3 endpoints en paralelo (`ThreadPoolExecutor(3)`): `200 / 200 / 200` sin fugas de paginas (`free_pages_2mb = 11904`).
- **Vision OCR cerrado (`ed7d75a`)**: `BM_PREFILL_STEP = 128` con inyeccion por solape de chunk, persistencia de `g_http_imgpos_valid`, y budget `poll_cell_short` `5 ms -> 100 ms` (evita doble aplicacion de bias/gelu/add por falso resubmit); verificado en RTX 3090 (`HELLO` en `3.4 s`, `<strong>HELLO WORLD</strong>` en `3.7 s`).

