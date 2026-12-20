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
