# gpu-mux Ring-0 self-evolving bare-metal OS — implementation status

> Scope of this document: what is **actually implemented and verified** on
> branch `feat/ring0-self-evolving-mux` (M1 control plane + M3
> self-evolution), what is stubbed with an honest seam for M2, and what
> remains for M4 (physical RTX 3090). The target architecture remains
> [`BAREMETAL_APPLIANCE_SPEC.md`](BAREMETAL_APPLIANCE_SPEC.md) and the wire
> contract remains [`../schemas/appliance-admin-openapi.yaml`](../schemas/appliance-admin-openapi.yaml).

## Layout

The Ring-0 tree is vendored from `surus-lat/llm.asm` (MIT, alesha-pro) so
upstream relative paths keep working unchanged:

```
00-engine/baremetal/   UEFI loader, HAL, drivers, net, OS (pure x86-64 NASM)
00-engine/kernels/     SM86 SASS kernels (dense + qwen35-moe)
00-engine/runtime/     http-server shared includes for the qwen35 engine build
00-engine/targets/     nvidia-ga10x target profile (SM86)
shared/                math/tokenizer shared sources for qwen35_bm
src/gpu_mux/           zero-dependency Python planner contracts (nubecita)
```

No Linux, no CUDA, no `nvidia.ko`, no libc in the Ring-0 image:
`BOOTX64_GPUMUX.EFI` is one flat PE/COFF binary (`nasm -f bin`).

## M1 — control plane + multi-slot router (implemented)

| Piece | File | Behaviour |
|---|---|---|
| Tagged 2 MiB allocator | `00-engine/baremetal/hal/slot_mux.inc` | `vram_page_bitmap` + `vram_page_owner[32768]`, quota-checked `gmmu_mux_alloc_tagged` (owner = slot+1 or `0xFE` system), `gmmu_mux_free_owner`, monotonic per-slot VA bump into `SLOT_VA_BASE(slot)=0x1000_0000_0000 + slot*0x10_0000_0000` (64 GiB/slot). Physical fragmentation never blocks contiguous virtual tensors. Mapping delegates to `mux_map_fn` (GMMU v2 `gmmu_map`, 2 MiB leaves) only when a live arena ctx exists; otherwise pure accounting. |
| Slot table | `slot_mux.inc` (`slot_ctx_t`, 320 B × 8) | `slot_alloc` (dup endpoint → `-4`, no slot → `-1`, quota-reservation overflow → `-2`, bad quota → `-3`), finders by endpoint/model slice, `slot_load_weights` (magic `GGUF`/`ASML` + size vs quota + SHA-256 verify → READY, or typed failure codes), `slot_free`. |
| SHA-256 | `00-engine/baremetal/hal/sha256.inc` | Pure NASM FIPS 180-4, verified against `sha256sum` for 12 lengths. |
| GPU HAL | `hal/gpu_ops.inc` | Appended `GPU_OPS_ALLOC_TAGGED +64`, `GPU_OPS_FREE_OWNER +72`; wrappers in `slot_mux.inc`. |
| HTTP control plane | `net/http_admin.inc` + routing in `net/http_openai.inc` | Bearer-auth (constant-time, existing `http_token`) `GET /admin/status`, `POST /admin/endpoints` (201/409/507/422), `PUT /admin/slots/{id}/weights` (200/404/422/507, slot freed on validation failure), `DELETE /admin/endpoints/{id}` (200 + freed_pages), `X-Endpoint-Id` / `X-Expected-Sha256` header parsing. |
| Data plane routing | `http_resolve_slot` | `X-Endpoint-Id` → JSON `model` → published route → lowest READY slot; `404 model_not_found`, `503 slot_loading`. Legacy single-engine behaviour only when nothing is provisioned (keeps upstream `test_http_security.py` green). |
| `/v1/models` | dynamic | Lists every READY slot's model; falls back to the upstream static list when no slot is READY. |
| `/v1/embeddings` | mux-level deterministic embedding | FNV-1a(ids) 16-dim `0.d` vector, correct OpenAI shape. Placeholder seam until per-modality SASS kernels land (M2). |
| `/v1/audio/transcriptions`, `/v1/audio/speech`, `/v1/images/generations`, `/v1/ocr` | resolve → `503 modality_not_bound` | Routing/loading semantics are real; inference kernels are M2. |

Known M1 limits (explicit, not silent):

- `PUT .../weights` bodies ride the existing 24 KiB TCP receive buffer in
  M1. Chunked double-buffered streaming through `q35_syspool_pa` + copy
  engine `0xC7B5` (Subsystem B of the spec) is M2 wiring; the verifier,
  allocator and state machine it plugs into already exist.
- `mux_fb_base` is published as 0 until the M4 bring-up; the mapper is
  only invoked with a live GMMU arena, which M2/M4 gate.

## M3 — Ring-0 self-evolution (implemented)

- **Micro-assembler**: `06-zero-app-os/src/uasm.asm` converted to
  `os/uasm.inc` (section/global stripping only; ~41 KiB state in
  `state.inc`). `uasm_assemble` is a single-pass 1-to-1 emitter with
  labels, fixups and a line map.
- **RAM-FS hot-reload**: `app_fs_write(lang="asm")` (`APP_LANG_ASM=3`)
  assembles into staging first — syntax errors return the assembler
  diagnostic and never corrupt committed bytecode (same atomicity as the
  tiny-C path). Metadata lives in the reserved `app_meta` bytes
  `AM_ASM_LEN=240`, `AM_ASM_ENTRY=244`; existing offsets untouched.
- **Trap recovery**: `os/uasm_sandbox.inc` `sandbox_run_asm` executes
  assembled code in Ring 0 with `g_sandbox_active`/`g_sandbox_kernel_rsp`
  armed; the IDT handler (`runtime.inc`) unwinds `#UD/#GP/#PF` to
  `sandbox_run_asm_recover` (`eax=-1`, vector in `g_sandbox_fault`)
  instead of halting. Agent code is trusted — this is a safety net, not
  a Ring-3 boundary. Native harnesses mirror it with `rt_sigaction`
  (ucontext RIP/RSP/RAX rewrite, offsets verified empirically).
- **Agent OS tools** (`os/agent_harness.inc`, dispatch 9–13):
  `slot_alloc`, `slot_dma_load` (weights from the decoded `code` arg +
  optional `sha256`), `uasm_mount` (name+code → asm app hot-reload),
  `sass_bind` (modality registry binding on a READY slot; DMA kernel
  upload is M2), `route_publish` (sets the default route slot). All
  listed in the agent system prompt.

## GPUMUX_OS diskless boot mode

`-DGPUMUX_OS` builds `BOOTX64_GPUMUX.EFI`: payload BlockIO scan skipped
(no `MODEL.DAT`, no `ASMLGGUF`, no GSP.DAT, stub manifest/blobs/engine
blob committed under `tests/`), `gpumux_os_init` brings up the slot table
(12288 × 2 MiB accounting), GMMU delegate and the RAM-FS, then the normal
`gpu_probe` → shell path runs. Weights and apps arrive live over HTTP.

## Verification (all on `sandbox`, QEMU TCG — no physical GPU touched)

```bash
cd 00-engine/baremetal
make gpumux-verify   # native ELF64 suites below
make fuzz-replay     # committed libFuzzer corpus (http/json/dhcp)
```

| Suite | Covers | Result |
|---|---|---|
| `build/test_gmmu_mux` (31 checks) | allocator, quotas, reservation accounting, SHA-256 load path, free/reclaim, system owner | PASS |
| `tests/test_http_mux.py` (7 tests, 15-request sequence) | 401→200→201→409→507→200 READY→404→models→chat by model→404→embeddings→503 modality→chat by `X-Endpoint-Id`→DELETE→status FREE | PASS |
| `tests/test_http_security.py` (upstream, 10 tests) | auth/CT/header/decimal bounds invariants unchanged | PASS |
| `build/test_uasm_trap` (12 checks) | uasm assembly+commit bytes, execution returns 42, bad-asm atomicity, `ud2` recovery (SIGILL signum recorded) | PASS |
| `tests/test_tiny_c.py` (upstream) | tiny-C staging/sandbox intact | PASS |
| `make fuzz` bounded 15 s + `fuzz-replay` | http/json/dhcp parsers incl. new PUT/DELETE/admin surface | clean |
| Repo planner tests (`PYTHONPATH=src python3 -m unittest`) | M0 contracts unchanged | 5/5 OK |
| `make gpumux-efi` (173 KiB) + `tests/boot_gpumux.py` | OVMF TCG (`-cpu max`) diskless boot → `GPUMUX:` banner → serial shell `help` → DHCP → Bearer token on serial → real HTTP over e1000/slirp hostfwd (`/health` 200, `/admin/status` 200 with 12288 pages / 8 slots) → ACPI S5 shutdown | PASS (`evidence/boot-gpumux.txt`) |

## Next milestones

- **M2**: chunked `PUT` streaming DMA (`0xC7B5`, double-buffered
  `q35_syspool_pa` staging, >24 KiB weights), `virtio-blk` source,
  per-modality SM86 SASS kernels behind `sass_bind` (real ASR/TTS/image/
  OCR/embedding inference replacing the mux-level seams), `0xC7C0`
  round-robin compute multiplexing.
- **M4**: physical RTX 3090 boot through the full
  `BOOTX64_QWEN35.EFI` path (real GSP blobs, GMMU arena live,
  `mux_fb_base` publish), VFIO slot isolation on a coordinated window —
  deliberately not part of the sandbox-only M1–M3 verification.

## M4 + P1/P2/P3/P4 — Hardware-verified 3-endpoint co-residency on RTX 3090 (2026-12-30)

`BOOTX64_QWEN35.EFI` (`1.1 MiB`) + single `gpumux-full.iso` (`2.9 GiB`, <= 3 GiB cap) packs three distinct Q4_K GGUF architectures and GSP `610.43.02` onto one physical GA102 GPU (`24 GiB` GDDR6X):

| Slot | Endpoint | Model (`model` selector) | Modality & Route | VRAM Quota | Verified Latency & Accuracy |
|---|---|---|---|---|---|
| `0` | `ep-granite` | `ibm-granite/granite-docling-v2-2b` | Chat + Vision OCR (`POST /v1/chat/completions`) | `1120 MiB` | `0.152 s` chat; `3.4–3.7 s` 512x512 ViT+DeepStack OCR (`HELLO`, `<strong>HELLO WORLD</strong>`) |
| `1` | `ep-qwen` | `Qwen3.5-0.8B` | Chat (`POST /v1/chat/completions`) | `550 MiB` | `0.112 s` chat; cross-arch VRAM pointer swap + nested/segmented concurrency |
| `2` | `ep-cohere` | `CohereLabs/cohere-transcribe-2.0` | ASR (`POST /v1/audio/transcriptions`) | `1150 MiB` | `2.240 s` (`en035.wav`), `19.983 s` (`mseb773.wav` 16.5 s / 8 windows), exact greedy transcript |

### Key architectural closures

- **Zero QMD L2 resubmit stalls (`r0_delta = 0`)**: `pool_begin` (`host_device.asm`) rotates QMD pushbuffer physical sub-offsets across `128 x 64 KiB = 8 MiB` (> GA102 `6 MiB` L2 cache), eliminating stale QMD fetches and `100 ms` `R00000000` resubmit stalls during dense QMD chains.
- **GMMU TLB dirty-gating (`ga10x_m2.inc`, `slot_mux.inc`)**: `m2_tlb_dirty` tracks PTE mutations (`m2_map_pages_4k`, `m2_map_pages_2m`, `m2_or_leaf_4k`, slot mux mapping) so `m2_tlb_invalidate` fast-returns without BAR0 MMIO polling when page tables are clean.
- **Cohere Q4_K GPU & SSE fast-path (`bm_qwen35_main.asm`)**: non-flushing QMD chaining (`coh_gemv_q`, `coh_gemv_splitk_q`, `coh_dec_gemv1_q`) once weights are cached in VRAM (`coh_wcache_done = 1`), single `M = 16384` GPU vocab GEMV in `coh_argmax_blocks`, in-place `coh_silu_launch`, hoisted RoPE table, and 4-wide SSE inner loops.
- **Multi-hour D7 audio (`http_openai.inc`, `bm_qwen35_main.asm`)**: server-side sliding window (`W = 40000` samples = `2.5 s`, stride `33600`, `0.4 s` overlap, tail snap) plus client-side multi-chunk session accumulation controlled by `X-Audio-Reset: 1` (default, new utterance) vs `X-Audio-Reset: 0` (append with <=8-word exact boundary seam deduplication into `96 KiB` `coh_sess_ptr`).
- **Strict OpenAI `model` routing & concurrency isolation**: unknown `model` or cross-modality mismatch (`Qwen3.5-0.8B` on `/v1/audio/transcriptions` or `CohereLabs/cohere-transcribe-2.0` on `/v1/chat/completions`) returns deterministic `HTTP 404`; `http_active_slot` is saved/restored across nested admission and `seqb` 16-token segments; `free_pages_2mb = 11904` remains invariant before and after full sequential + 3-endpoint concurrent load.



## Upstream sync & verification (2026-12-31)

### Upstream pull / skip table

| Upstream commit(s) | Subject | Disposition for this snapshot |
|---|---|---|
| `eed379c` | SM86 read-barrier hazard waits (#654) | **Applied**: unconditional `RB120`/`WB120` in `dense/sass_sm86.inc`; synced `audit_sass.py` / `multi-arch/audit.py` + `test_audit_sass.py`; base kernels and exact-match hunks merged; 6 pure-annotation macros ported into locally diverged `qwen35-moe` sources (`kernels_prefill.asm`, `kernels_dp4a.asm`, `kernels_decode.asm`); 2 early waits fixed (rope `S_LDG_E` stall in `kernels_decode.asm`, `k_moe_gate_up_dp4a_softmax` `S_S2R` stall in `kernels_dp4a.asm`). |
| `8528118` | PagedAttention (#652) | Not pulled: depends on `host_batch_body.inc` / `host_batch_wide.inc` / `host_wide_attn.inc` / `kernels_batch_wide.inc` absent from this vendored snapshot. |
| `7e0511d` | IQ4_XS route grouping (#651) | Not pulled: Qwen4 route-group code (`k_idx_group_union`) not present. |
| `84063e6` | Qwen4 GDN/PLE/QSA checkpointing (#665) | Not pulled: Qwen4-only kernels not vendored. |
| `a1bd9cb` | MTP verify Q/K normalization (#644) | Not pulled: MTP verify path not vendored. |
| `233edbf`, `b17beaa`, `796c74b` + AMD/RDNA/tiny-c SM50 commits | docs / SM50 Maxwell / AMD Navi23 | Not applicable to GA102 SM86. |

### Audit & test status

- `dense/audit_sass.py` on built `qwen35/build/kernels.o`: **0 early waits** (`0` guards under 13 cycles, `0` waits on a barrier set the previous cycle), **residual 33 kernels / 640 late register reads** inherited from older diverged local snapshot kernels (`DELTA_PREFILL`, `ARGMAX_TIE_UPDATE`, `RMS256`, `Q8_GEMV_1W`, `EMIT_Q4K_COMPUTE_BLK`, etc.); not claimed audit-clean.
- `qwen35-moe/tests/verify_sass.py`: `28,509` instruction slots, `0` scheduler violations; `tools/sass-toolchain/sass.py verify`: `0` errors / `588` warnings.
- Host suites: `dense/test_audit_sass.py` 27 passed; root planner `unittest` 5 OK; `tests/test_q4k_spec.py` ALL OK; `tests/test_audio_parse.py` ALL PASS; `make qwen35-efi gpumux-efi gpumux-verify test-net fuzz-replay` pass.
- Rebuilt `BOOTX64_QWEN35.EFI` sha256 `f883122306254ee0cf7b00cb4a863b1ce625010d0701eeadbd9cc60fa80e20f0` (`1,064,960 B`); `BOOTX64_GPUMUX.EFI` sha256 `4283b48ec6cce77516e2755bb3cfdc34025db5e61eab06699261d13df236d7b2`.

### Hardware re-verification (RTX 3090, GPU2 window, new EFI)

- Cold UEFI boot -> `/health 200`: `30.39 s` (host load average ~10 on 48 logical CPUs; prior build baseline `28–30 s`).
- `/v1/models`: `200` -> `ibm-granite/granite-docling-v2-2b`, `Qwen3.5-0.8B`, `CohereLabs/cohere-transcribe-2.0` (`98.1 ms`).
- 404 guards: unknown chat `404`, unknown ASR `404`, `Qwen3.5-0.8B` on ASR `404`, `CohereLabs/cohere-transcribe-2.0` on chat `404`.
- Alternating cross-arch chats: Granite `0.096 s` / `0.884 s`, Qwen3.5 `0.218 s` / `0.248 s`, all `200` with correct answers.
- ASR `en035.wav`: `200`, exact `Examination colon hip.` (`14.80 s`); `mseb773.wav` (8 windows): `200`, exact full transcript (`197.94 s`); `X-Audio-Reset: 0` appended a second transcript pass in order (`159.19 s`); `X-Audio-Reset: 1` reset cleanly to the exact `en035` transcript (`16.19 s`).
- Concurrent 3-endpoint: `200 / 200 / 200` (`wall 20.77 s`: Granite `0.695 s`, Qwen3.5 `0.602 s`, Cohere `20.77 s`).
- `/admin/status`: `free_pages_2mb = 11904` before and after (invariant); VM RSS `16,834,044 kB` (`VmHWM 16,841,440 kB`).
- Repacked `gpumux-full.iso` sha256 `160d1d11054d786b9c60f83874b8ad6e7de8639b646de41b7343ba18b413c842` (`3,061,186,560 B`), packing the rebuilt EFI and the same 3 Q4_K GGUFs.
- The test guest was stopped after the window (forced-stop fallback after a serial `shutdown` did not complete ACPI powerdown within timeout); the co-resident production guest was left running untouched.
- Functional parity was verified (all models, guards, D7 reset/accumulate semantics, concurrent 3-endpoint isolation). Latency on this run was higher than the 2026-12-30 baseline (`en035 2.24 s`, `mseb773 19.98 s`) on the shared host; no controlled A/B against the pre-sync EFI was run, so performance parity or regression is not asserted — benchmark in an isolated window before making performance claims.
