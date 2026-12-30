# Implementation Roadmap

`gpu-mux` is delivered in incremental milestones:

- **M0–M4**: Core multi-endpoint GPU serving infrastructure
- **M5–M8**: Optional Embedded Agent OS (autonomous agents with tool execution on GPU)

The first phase (`M0`–`M4`) gives `nubecita` immediate Best-Fit GPU packing and fractional lease management. The second phase (`M5`–`M8`) extends slots to run full agents with VRAM filesystems and tool execution — inspired by [GCPU](https://github.com/Generated-Computers/GCPU).

---

## Phase 1: Multi-Endpoint Infrastructure (M0–M4)

---

## M0 — Contracts, Best-Fit Lease Planner & OpenAPI Spec (Current)
- **Scope**:
  - Pure-stdlib `gpu_mux` Python package (`contracts.py`, `planner.py`) compatible 1:1 with `nubecita.runtimes.contracts`.
  - CPU-first offload (`<= 2048 MiB`), active lease Best-Fit bin-packing, new lease Best-Fit physical GPU selection, 2 MiB-aligned `SlotQuota`, and idle lease eviction.
  - OpenAPI 3.1 appliance control-plane & multi-slot routing specification (`schemas/appliance-admin-openapi.yaml`).
  - Unit test suite verifying placement invariants against `nubecita` contract shapes.
- **Exit Gate**: 100% unit test pass; zero external dependencies; consumed by `nubecita` `POST /endpoints` planner.

## M1 — Userland Multi-Endpoint Mux Shim (Linux VM / OCI Proxy)
- **Scope**:
  - Thin reference daemon implementing `schemas/appliance-admin-openapi.yaml` inside a single VFIO Linux microVM or OCI GPU pod (`llamacpp-mux-vm` / `vllm-mux-container`), enforcing `SlotQuota` VRAM caps across child processes/workers on a shared GPU.
  - Validates the `nubecita <-> gpu-mux <-> /admin/*` control loop in production on Ampere/Ada/Hopper/RDNA3 today while bare-metal `T1` matures.
- **Exit Gate**: Pack 3 distinct models (`8B-Q4` + `4B-Q4` + `0.6B-Embed`) onto a single 24 GiB GPU via `nubecita`, hot-add/remove slots with zero downtime on sibling endpoints.

## M2 — Bare-Metal Subsystem A + B (Tagged 2 MiB GMMU & HTTP DMA Loader)
- **Scope**:
  - Implement `vram_page_bitmap` + `vram_page_owner[32768]` + per-slot 64 GiB GMMU virtual apertures in `gmmu_v2.asm` and `hal/gpu_ops.inc` (`alloc_tagged`, `free_owner`).
  - Implement post-`ExitBootServices()` `PUT /admin/slots/{slot_id}/weights` over `4 x 16 MiB` `q35_syspool_pa` bounce buffers -> GA10x copy engine `0xC7B5` + SHA-NI SHA-256 verification.
- **Exit Gate**: 1,000 allocate -> stream weights -> verify -> `DELETE` cycles on bare-metal UEFI with zero leaked 2 MiB pages (`NFR-03`).

## M3 — Bare-Metal Subsystem C + D (Phase 1) + E (Multi-Slot Ring-0 Inference)
- **Scope**:
  - Convert `bm_qwen35_main.asm` and dense `qwen3` bridge to `default rel` PIC with explicit `rdi = slot_ctx_ptr` over `endpoint_slots[8]` and shared `m3_vram_code`.
  - Cooperative round-robin `prefill_chunk(128)` + single-step `decode_step` scheduler on compute channel `0xC7C0`.
  - Ring-0 `/admin/*` bearer auth + `X-Endpoint-Id` / `model` routing in `net/http_openai.inc`.
- **Exit Gate**: Simultaneous streaming chat on Slot 0 and Slot 1 inside a single bare-metal VM with decode jitter `<= 35 ms` (`NFR-05`).

## M4 — Bare-Metal Subsystem D (Phase 2: Ring-0 Paged KV & Prefix Sharing)
- **Scope**:
  - Port `00-engine/runtime/scheduler/scheduler.asm` (`sb_create`, `sb_plan`, `sb_complete`, 16-token KV pages, FNV-1a radix prefix cache) to static ring-0 per-slot arenas.
  - Multi-request continuous batching within each `EndpointSlot`.
- **Exit Gate**: `>= 3x` concurrent SSE throughput on shared system prompts with zero dynamic host heap fragmentation.

---

## Phase 2: Embedded Agent OS (M5–M8)

> **Optional extension** — slots without agents continue working as pure inference endpoints.
> See [`EMBEDDED_AGENT_OS.md`](./EMBEDDED_AGENT_OS.md) for full specification.

## M5 — VRAM Filesystem & File Tools
- **Scope**:
  - Implement VRAM-backed filesystem (`os/vfs.inc`) with inodes, directories, and 4 KiB blocks.
  - Copy-on-write semantics for workspace forking (< 100 µs).
  - File tool handlers: `read_file`, `write_file`, `edit_file`, `list_dir`, `glob`, `grep`.
  - Per-slot filesystem isolation via tagged allocator ownership.
- **Exit Gate**: 10,000 file operations/sec on a single slot with zero host involvement.

## M6 — GPU Shell & Tool Runtime
- **Scope**:
  - POSIX-ish shell interpreter (`os/shell.inc`): pipelines, redirections, variables, conditionals, loops.
  - GPU builtins: `cat`, `ls`, `grep`, `sed`, `awk`, `jq`, `diff`, `sort`, `wc`, etc.
  - Python3 interpreter via RISC-V soft-core with zygote snapshots (`os/python_vm.inc`).
  - Tool dispatcher with capability policy enforcement before execution.
  - Regex engine (Pike VM) for grep/sed pattern matching.
- **Exit Gate**: 95%+ output compatibility with bash 5.0 on GCPU's shell fuzz corpus.

## M7 — Host Jail Escape Hatch (Optional)
- **Scope**:
  - Ring protocol for GPU→Host tool requests (`os/jail_ring.inc`).
  - Minimal host jail worker (`jail/jail_worker.py`) with bwrap + seccomp + rlimits.
  - Workspace snapshot/diff for file synchronization.
  - Egress proxy with domain allowlist for network tools.
  - Tools: `git clone/push`, `cargo build`, `pip install`, `curl`.
- **Exit Gate**: 0 escapes on GCPU's 72-attack red-team suite.

## M8 — Agent Lifecycle & Multi-Agent Coordination
- **Scope**:
  - Agent context management (`os/agent_ctx.inc`): state, budgets, history, fork lineage.
  - Agent API endpoints: `/admin/slots/{id}/agents/*` CRUD, fork, park, resume.
  - Agentic turn loop: inference → tool detection → policy → execution → tokenize → resume.
  - COW forking of agents (workspace + KV cache prefix sharing).
  - Prefix cache integration for multi-turn conversations.
- **Exit Gate**: Fork 128 agents, parallel patch-and-verify workload in < 1s.

---

## Milestone Dependencies

```
M0 ──► M1 ──► M2 ──► M3 ──► M4 ──┬──► M5 ──► M6 ──► M8
                                 │              │
                                 │              ▼
                                 │             M7 (optional)
                                 │              │
                                 └──────────────┘
                                   (M7 can be skipped
                                    for gpu-only mode)
```

## Target Performance (M5–M8)

| Metric | Target | GCPU Reference |
|--------|--------|----------------|
| File read latency | < 50 µs | — |
| Shell builtin | < 500 µs | 372 µs median |
| VFS fork | < 100 µs | 15 µs |
| Agent resume (KV warm) | < 50 ms | 37.5 ms |
| Jail round-trip | < 100 ms | 90 ms |
| 1,000 tool turns | < 1 s | 0.72 s |

---

## Estado real (2026-12-26) y siguientes iteraciones

Lo de arriba es el plan original M0-M8; esto es lo que hay hoy, probado en HW
(RTX 3090, <test-vm>), y que sigue. Detalle operativo: `docs/ARCH_RUNBOOK.md`.

**Probado en hardware**
- 3 endpoints READY simultaneos + chats concurrentes correctos (slot_mux M1).
- 2 modelos distintos simultaneos: Granite (texto) + Qwen3.5 alternando por
  switch con reparse (P2b) y blobs residentes en VRAM (P2c); Cohere Transcribe
  2.0 por HTTP (`/v1/audio/transcriptions`, ventanas de audio largo con
  `X-Audio-Reset`); Granite-Docling vision ejecuta el pipeline completo por
  HTTP (OCR semantico diverge del ground-truth host: pendiente, ver abajo).
- Batched decode en kernels SASS seq-mode: correcto en smoke/boot y en pair
  HTTP (boot F25C: wall 5.5s, ambos 200). Gate +392 default OFF en producto:
  la latencia del pair legacy-dinamico es no deterministica por boot
  (flushes con primer-fetch stale en contexto HTTP; ver
  `docs/issues/batched-r22-bisect-verdicts.md`).

**Siguientes iteraciones (rankeadas)**
1. **Coresid: merge + HW simultaneo chat+audio.** La rama
   `feat/coresid-reconciled` (base d6c2a9b, 13 commits: cohere Q4_K
   co-residente slot5, fixes de setup/splitk/signmask, rotacion de slots
   pushbuffer) esta pronta y no mergeada. Trabajo: resolver conflictos con
   la saga batched (submit path), regenerar GGUFs Q4, rebuild ISO coresid,
   validar en <test-vm> chat 200 + audio 200 en simultaneo. Cierra el goal de
   "3 modelos residentes" sin switch. Esfuerzo medio, riesgo bajo (diff
   chico: 9 archivos, +798/-253).
2. **Vision OCR: dumps VP/IMGFEAT vs numpy** (protocolo paso 5 en
   `docs/issues/vision-semantic-hw-2026-12-21.md`). El path ejecuta; la
   divergencia semantica no esta localizada (patchify/conector/inyeccion).
   Esfuerzo bajo-medio, desbloquea el claim completo de Granite-Docling.
3. **Port manual de piezas SM86 upstream** (no cherry-pick: el CB core
   depende de `host_slots.inc` nunca vendorizado y hay renames
   `S_LDG_E->Q6K_LDG_X`, `kq_->q4k_`): scheduler/trace, Q6K pair-rows,
   warp router, GEMV_Q5K 3-arg, fix 1-linea 59a1a82. Valor: kernels mas
   rapidos para MoE/Qwen4 futuros; no bloquea nada actual.
4. **Latencia pair batched por boot**: primera pasada de contenido recien
   streameado fetch stale en contexto HTTP (mecanismo SKED sin cerrar);
   el resubmit de flush_graph lo absorbe casi siempre. Si vuelve, dump de
   canal (DB2DMP ya cableado) antes de mas rondas de bisect.

**Deuda / QoL**
- Tests rojos pre-existentes en main: `test_tcp`, `native_http_sec`,
  `native_http_mux` (harnesses legacy sin stubs `seqb_defer`/`llm_hal_*`):
  arreglar stubs o borrarlos; hoy ensucian todo gate.
- Ramas `feat/batched-stall-fix*` (x20+) y clones sandbox de trabajo:
  evidencia archivada en brain; las ramas remotas pueden borrarse.
- `docs/MULTI_MODEL_BATCHING.md` quedo parcial (era run6): actualizar
  inventario de templates ISO y estado P1b al cerrar la iteracion 1.
- Disco sandbox al 100% por co-tenants (1.3G libre): limpiar clones
  muertos antes de builds grandes; GGUFs de build son regenerables.
- Deferred conocidos: boot USB GPT (falta .asmbin), xHCI HID en QEMU
  (solo PCH Intel real), retest bmnet en LAN fisica.

## Actualizacion 2026-12-30 (cierre de iteraciones 1, 2 y suites legacy)

- **Iteracion 1 CERRADA (3 modelos co-residentes en 2.9 GiB ISO)**: `ibm-granite/granite-docling-v2-2b` + `Qwen3.5-0.8B` + `CohereLabs/cohere-transcribe-2.0` corriendo simultaneamente en una RTX 3090 (`BOOT HEALTH_OK = 28–30 s`, chat `0.11–0.15 s`, ASR `2.24 s` 1 ventana / `19.98 s` 8 ventanas con `r0_delta = 0`, D7 multi-chunk `X-Audio-Reset: 1 -> 0 -> 0 -> 1` exacto, 3 endpoints en paralelo `200/200/200`, `free_pages_2mb = 11904` constante).
- **Iteracion 2 CERRADA (Vision OCR semantico)**: `ed7d75a` corrige inyeccion en chunks de prefill (`BM_PREFILL_STEP = 128`), persistencia de `imgpos` y budget `poll_cell_short` (`100 ms`), leyendo `HELLO` (`3.4 s`) y `<strong>HELLO WORLD</strong>` (`3.7 s`) en hardware.
- **Deuda / QoL CERRADA**: `gpumux-verify`, `test-net`, `bmnet`, `fuzz-replay` (`http_shim.asm` sincronizado con stubs P1/P2), `test_q4k_spec.py`, `test_audio_parse.py` y `unittest discover` todos en verde; template ISO unico `<= 2.9 GiB`.

