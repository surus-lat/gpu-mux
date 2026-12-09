# GPU Lease & Best-Fit Bin-Packing Scheduler Specification

This specification defines the control-plane scheduling model implemented in `src/gpu_mux/contracts.py` and `src/gpu_mux/planner.py`, replacing `RuntimePlanner.select()`'s single-endpoint Worst-Fit heuristic in `nubecita`.

---

## 1. Domain Entities

### 1.1 `GpuHostLease` (Physical GPU Ownership)
A `GpuHostLease` represents a booted compute runtime (a bare-metal UEFI/Multiboot VM via VFIO passthrough, a Linux microVM, or an OCI mux runtime) that holds exclusive PCIe ownership of `1..K` physical GPUs on a cluster node:

- `lease_id`: Globally unique lease identifier (`lease-<uuid8>`).
- `node_id`: Host node identifier matching `NodeRuntimeView.node_id`.
- `engine_id`: Multi-endpoint capable engine (`llm-asm-uefi-mux`, `vllm-mux-container`, `llamacpp-mux-vm`, etc.).
- `accelerators`: Tuple of `AcceleratorSpec` exclusively bound to this lease (`pcie_addr` locked on `node_id`).
- `total_vram_mb`: Sum of physical VRAM across `accelerators`.
- `system_reserve_mb`: Fixed once-per-lease VRAM overhead (GSP-RM firmware heap, FWSEC-FRTS, GMMU root page tables, shared SASS kernel blob `m3_vram_code`, command ring buffers; default `768 MiB` on bare-metal GA10x, `1024 MiB` on CUDA/ROCm userland).
- `max_slots`: Upper bound on concurrent `EndpointSlot` instances (`8` on bare-metal `llm.asm`).
- `state`: `"BOOTING" | "READY" | "DRAINING" | "RELEASED"`.
- `slots`: Tuple of active `EndpointSlot` allocations.
- `idle_since_epoch`: Monotonic/UTC timestamp set when `len(slots)` drops to `0`.

Derived invariants:
$$\text{allocatable\_vram\_mb} = \max\left(0,\; \text{total\_vram\_mb} - \text{system\_reserve\_mb}\right)$$
$$\text{used\_slot\_vram\_mb} = \sum_{s \in \text{slots}} s.\text{quota.total\_mb}$$
$$\text{free\_allocatable\_vram\_mb} = \text{allocatable\_vram\_mb} - \text{used\_slot\_vram\_mb}$$

### 1.2 `SlotQuota` & 2 MiB Alignment
Every endpoint slot receives a deterministic VRAM budget rounded up to 2 MiB (`PAGE_SIZE_MB = 2`) boundaries:

$$\text{weights\_mb} = \left\lceil \frac{\max(\text{size\_bytes} / 1048576,\; \text{estimated\_vram\_mb} \times 0.82)}{2} \right\rceil \times 2$$
$$\text{kv\_cache\_mb} = \left\lceil \frac{\text{kv\_estimate\_mb}(\text{model}, \text{target\_ctx})}{2} \right\rceil \times 2$$
$$\text{scratch\_mb} = \text{align}_2(\text{activation\_scratch\_mb}), \quad \text{gmmu\_guard\_mb} = 4\text{ MiB}$$
$$\text{SlotQuota.total\_mb} = \text{weights\_mb} + \text{kv\_cache\_mb} + \text{scratch\_mb} + \text{gmmu\_guard\_mb}$$

When `model.estimated_vram_mb` already includes default context KV overhead (as emitted by `nubecita` catalog estimators), `compute_slot_quota()` guarantees `SlotQuota.total_mb >= align_2mb(model.estimated_vram_mb)`.

### 1.3 `EndpointSlot` (Logical Tenant Inside a Lease)
- `slot_id`: Integer `0 .. max_slots - 1` inside the owning `GpuHostLease`.
- `endpoint_id`: Logical `nubecita` endpoint identifier (`ep-...`).
- `model_id`: Canonical `ModelManifest.model_id`.
- `quota`: `SlotQuota` locked in the lease's GDDR6X page table.
- `context_length`: Effective context cap enforced in `slot_ctx_t`.
- `state`: `"ALLOCATED" | "LOADING" | "READY" | "ERROR" | "RELEASING"`.

---

## 2. Three-Stage Placement Algorithm (`BestFitLeasePlanner`)

Given `(endpoint_id, model, nodes, active_leases, requested_engine, required_tier)`:

### Stage 1 — CPU-First Offload Gate (`FR-02`)
Evaluated when all of the following hold:
1. `requested_engine == "auto"` (caller did not force a GPU engine).
2. `model.min_gpus <= 1` and `not model.requires_mmproj`.
3. `slot_quota.weights_mb <= policy.cpu_first_max_mb` (default `2048 MiB`) and `model.estimated_vram_mb <= policy.cpu_first_max_mb`.

The planner filters CPU-backed engines (`vendor == "cpu"`, e.g. `llm-asm-cpu-os` at priority `80`, or `llamacpp-microvm` on CPU) on online nodes where `free_cpu >= engine.overhead_cpu` and `free_ram_mb >= engine.overhead_ram_mb + slot_quota.total_mb`.
- **Scoring (CPU)**: Prefer highest engine priority, local node (`is_local`), and tightest RAM fit above minimum headroom.
- **Outcome**: Emits `LeaseAllocationPlan(action="boot_cpu_standalone", ...)` without touching any physical GPU.

### Stage 2 — Active `GpuHostLease` Reuse via Best-Fit (`FR-03`)
If Stage 1 does not apply (or no CPU node is eligible), inspect all `active_leases` with:
- `lease.state == "READY"` and `not lease.exclusive`
- `len(lease.slots) < lease.max_slots`
- Underlying node is online (`not node.owner_active`)
- Lease's `engine_id` supports `model` (`supports_model(model) == True`) and satisfies `required_tier`
- `lease.free_allocatable_vram_mb >= slot_quota.total_mb`

Candidate leases are ranked by **ascending residual VRAM** (tightest pack first):
$$\text{key}_{\text{reuse}}(\ell) = \Big(\ell.\text{free\_allocatable\_vram\_mb} - Q,\; -\mathbb{I}[\text{node.is\_local}],\; -|\ell.\text{slots}|\Big)$$
where $Q = \text{slot\_quota.total\_mb}$.
- Choosing smaller `free_allocatable_vram_mb - Q` packs small/medium endpoints onto partially filled GPUs first.
- Tie-breaking by `-len(lease.slots)` consolidates endpoints onto fewer active GPUs so completely idle leases can drain and release VFIO devices.
- **Outcome**: Assigns the lowest free `slot_id` in `[0, lease.max_slots)` and emits `LeaseAllocationPlan(action="reuse_lease", lease=..., slot=...)`.

### Stage 3 — New `GpuHostLease` Provisioning via Best-Fit (`FR-04`)
If no active lease can accommodate $Q$:
1. Build the set of **claimed PCIe addresses** `(lease.node_id, acc.pcie_addr)` across all active leases (`state != "RELEASED"`).
2. Filter `node.accelerators` to **unclaimed** GPUs (plus optional **reclaimable idle leases** when `allow_idle_reclaim=True` and direct unclaimed placement fails).
3. For each candidate GPU engine in `registry.ordered(requested_engine)`:
   - Check `eng.supports_model(model)` and node CPU/RAM/disk overhead.
   - Evaluate every compatible unclaimed GPU (or multi-GPU group when `model.min_gpus > 1`) with `allocatable_vram_mb >= Q` where `allocatable_vram_mb = acc.vram_mb - reserve_mb(eng)`.
   - Rank candidates by **Best-Fit ascending residual VRAM**:
     $$\text{key}_{\text{new}}(n, a) = \Big(\text{allocatable\_vram\_mb}(a) - Q,\; -\mathbb{I}[n.\text{is\_local}],\; -n.\text{free\_ram\_mb}\Big)$$

#### Why Best-Fit Beats Worst-Fit Here
Suppose a host has `GPU0 = 8192 MiB` (`allocatable = 7424 MiB`) and `GPU1 = 24576 MiB` (`allocatable = 23808 MiB`):
- Request 1: `Qwen3-4B-Q4_K_M` ($Q = 3200\text{ MiB}$).
  - *Old Worst-Fit*: Picks `GPU1` (`23808 - 3200 = 20608` > `4224`). Now `GPU1` is locked!
  - *`gpu-mux` Best-Fit*: Picks `GPU0` (`residual = 4224 MiB` < `20608 MiB`). `GPU1` (`24 GiB`) stays completely untouched for a `32B-Q4` (`20 GiB`) model.
- Request 2: `BGE-M3` embedding model ($Q = 1400\text{ MiB}$).
  - *`gpu-mux` Stage 2*: Reuses `GPU0`'s active lease (`4224 >= 1400`, `residual = 2824 MiB`), assigning `slot_id = 1` in milliseconds with zero VM boot.

---

## 3. Idle Lease Reclamation & Preemption (`FR-07`)

1. **Passive TTL Garbage Collection**:
   `planner.reclaimable_leases(active_leases, now_epoch)` returns all leases with `len(slots) == 0`, `state == "READY"`, and `now_epoch - idle_since_epoch >= policy.idle_ttl_seconds`.
2. **On-Demand Idle Eviction for New Leases**:
   If Stage 3 finds zero unclaimed GPUs for a large model, `BestFitLeasePlanner` re-runs Stage 3 treating **zero-slot idle leases** (`len(lease.slots) == 0`) as evictable, returning `evict_lease_ids=(idle_lease.lease_id,)` in `LeaseAllocationPlan` so `nubecita` tears down the idle VM before launching the new `ComputeLaunchSpec`.

---

## 4. Lease & Slot State Machines

```
GpuHostLease:
  [PROVISIONING] ──probe OK──► [READY] ──drain/evict──► [DRAINING] ──VM stop──► [RELEASED]

EndpointSlot:
  [ALLOCATED] ──PUT weights──► [LOADING] ──SHA256+init OK──► [READY] ──DELETE──► [RELEASING]
                     │                                           │
                     └───────────hash/OOM/reset fail─────────────┴──► [ERROR] ──► free_slot()
```
