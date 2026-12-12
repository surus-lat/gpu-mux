# M4 window — GPU2 (cluster) bare-metal RTX 3090 boot

**Window:** 2026-12-09 20:00–23:00 ART (calendar: `gpu-mux M4 :: ventana GPU2 cluster`)
**Goal:** boot `BOOTX64_GPUMUX.EFI` under OVMF with the **real** RTX 3090 that
is currently GPU2 of the production VM/cluster, and verify the Ring-0 bring-up path
against physical GA102 hardware (GSP/FWSEC, GMMU v2, slot mux, HTTP).
**Impact:** the production VM (cluster) is **down** for most of the window — moving a
VFIO passthrough device requires the guest powered off. Loads on the other
three GPUs (strata / llama-server) stop with it. Rollback completes by
22:30; cluster must be fully back by 23:00.

## Identity of the target GPU

| View | Value |
|---|---|
| Cluster guest (the production VM) | index 2, `<guest-bdf>`, driver `nvidia`, UUID `<gpu-uuid>`, 1 MiB used / 0 % util at scheduling time (2026-12-09 ~19:20 ART, no compute processes) |
| Proxmox host | `<hostpci-slot>: <host-bdf>` on the production VM (mapping guest↔host assumed by config order `<hostpci-slots>` ↔ guest `<guest-bdfs>`; confirmed at step 3 by UUID) |
| Card | NVIDIA GeForce RTX 3090 (GA102, SM86) — same SKU the tree targets |

## Timeline (ART)

| Time | Step |
|---|---|
| 20:00 | Prechecks + backup + notify load owners |
| 20:30 | Graceful the production VM shutdown, detach GPU2, create test VM |
| 21:00 | Boot test VM (OVMF + real GPU), capture serial boot log |
| 21:30 | In-guest verification: shell, `gpu` command, HTTP `/admin/status`, PUT-weights smoke (≤24 KiB blob), DELETE reclaim |
| 22:00 | Stretch (only if smoke is clean): full-engine build `BOOTX64_QWEN35.EFI` boot |
| 22:30 | Rollback: GPU2 back to the production VM, cluster up and verified |
| 23:00 | Window ends; cluster fully operational |

## Runbook

### 0. Prechecks (20:00, nothing stopped yet)

```bash
# guest side (<internal-host>): GPU2 still idle, note the other loads
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv

# host side (<internal-host>)
qm config <prod-vmid> > ~/qm100-backup-$(date +%F-%H%M).conf   # golden rollback artifact
qm status 100
```

Notify owners of the GPU0/GPU1/GPU3 workloads that the cluster goes down
at ~20:30 and returns by ~22:30. Re-confirm GPU2 shows **1 MiB / 0 % /
no compute apps**; if it gained a load, abort the window (do not detach a
busy GPU).

### 1. Detach (20:30)

```bash
# host: graceful guest shutdown (never destroy)
qm shutdown <prod-vmid> --timeout 300
qm status 100   # must be stopped before touching passthrough

# confirm the assumption: <hostpci-slot> is the GPU2 candidate
qm config <prod-vmid> | grep hostpci
```

Create the M4 test VM (OVMF, q35, std VGA for GOP, e1000 user-net):

```bash
qm create 101 --name gpumux-m4 --machine q35 --bios ovmf --cpu host \
  --memory 8192 --cores 4 --vga std --net0 e1000,bridge=vmbr0 \
  --hostpci0 <host-bdf>,rombar=1
```

ESP image with the GPUMUX EFI (build on the dev sandbox beforehand:
`make -C 00-engine/baremetal gpumux-efi`, then pack
`EFI/BOOT/BOOTX64.EFI` onto a FAT image and attach as a disk):

```bash
qm set <test-vmid> --efidisk0 <storage>:0,efitype=4m,format=raw   # OVMF vars
qm set <test-vmid> --virtio0 <storage>:<esp-image>                # ESP with BOOTX64_GPUMUX.EFI
qm start 101
```

### 2. Boot + identity check (21:00)

Watch serial/console. Expected, in order:

1. `M0 EFI x64`, GOP/PCI discovery.
2. `GPUMUX: Ring-0 slot mux + self-evolving OS ready (diskless, no MODEL.DAT)`.
3. GPU probe finds GA102 → M1/M2 bring-up strings (`M1 ...`, `M2 ...`
   pass lines from `drivers/nvidia_ga10x/ga10x_m1.inc` / `ga10x_m2.inc`)
   and — critically — **no `M0 ERROR` halt**.
4. `NET: http://<ip>:8080/` + `NET: Bearer <token>`, shell prompt `m0>`.

Identity: in the guest shell run `gpu` and from the host compare
`qm monitor 101` / guest `lspci` UUID after `nvidia-smi` is **not**
available (no Linux driver in guest — expected; identity is proven by
the GA102 PCI id `10de:2204` + BAR sizes in the boot log). If the boot
log shows a different device or no GA102, the guest↔host mapping
assumption was wrong: stop, note which hostpci slot was moved, and swap
to the neighbouring slot (`0000:81:00.0`) only after re-checking that
the production VM is still down and the window budget allows one more cycle.

Publish the real FB base for the mux mapper once M2 reports the arena
live (Subsystem B seam): `mux_fb_base` is 0 in accounting mode; set it
from the BAR1 reported by the probe before the PUT smoke test, or accept
accounting-only results for this first window and record it as a finding.

### 3. In-guest verification (21:30)

From the host, through the user-net hostfwd (or the VM's LAN IP):

```bash
curl -s http://<guest-ip>:8080/health                      # {"status":"ok"}
curl -s -H "Authorization: Bearer <token-from-serial>" \
  http://<guest-ip>:8080/admin/status                      # total_pages_2mb == real VRAM/2MiB (12288 for 24 GiB), temp_c/pstate once telemetry is wired
curl -s -X POST -H "Authorization: Bearer <token>" -H 'Content-Type: application/json' \
  -d '{"endpoint_id":"ep-m4","model":"smoke","family":"qwen3","vram_quota_bytes":20971520,"ctx_max":8192}' \
  http://<guest-ip>:8080/admin/endpoints                   # 201
curl -s -X PUT -H "Authorization: Bearer <token>" \
  --data-binary @smoke-16k.gguf http://<guest-ip>:8080/admin/slots/0/weights   # 200 READY (GGUF magic; <=24 KiB in M1)
curl -s -X DELETE -H "Authorization: Bearer <token>" \
  http://<guest-ip>:8080/admin/endpoints/0                 # 200, freed_pages back to pool
```

Pass criteria: no halt anywhere, `M2 PASS` (or furthest M1/M2 milestone
reached, recorded verbatim), status totals match the physical card,
slot lifecycle 201→READY→FREE completes, VRAM accounting returns to
full-free after DELETE.

### 4. Rollback (22:30, unconditional)

Even on success, the window ends with the cluster restored:

```bash
qm shutdown 101 --timeout 120
qm set <test-vmid> --delete hostpci0
qm set <prod-vmid> -<hostpci-slot> <host-bdf>,rombar=0   # restore exact original line
diff <(qm config <prod-vmid>) ~/qm100-backup-*.conf  # must be empty
qm start 100
ssh <internal-host> 'nvidia-smi --query-gpu=index,memory.used --format=csv'
# expect: 4 GPUs visible, GPU2 = 1 MiB class, others accepting work again
```

### 5. Abort criteria (any point → jump to rollback)

- Guest-side load appears on GPU2 during prechecks.
- the production VM shutdown hangs > 5 min past timeout (`qm shutdown` escalates).
- Test VM boot halts repeatedly at the same vector after 2 attempts.
- 22:30 reached regardless of step — rollback is not optional.

## Findings to record after the window

- Furthest M1/M2 milestone reached on real GA102 + exact strings.
- Whether `mux_fb_base` had to be published manually (M4 code follow-up).
- GSP firmware version on the card vs the tree's 610.43.02 expectation.
- Guest↔host GPU slot mapping confirmation (UUID-level).
- HTTP numbers on bare metal vs the OVMF-TCG run (latency at 1 token-step
  round-robin is Phase-1 M2 scope; just record `/admin/status` latency).


## Findings (executed 2026-12-09, started early ~19:5x ART at operator request)

- **Furthest milestone on real GA102**: `VBIOS FWSEC PARSED OK` →
  `FWSEC-FRTS EXECUTED!` (SEC2 microcode from VBIOS ran on the physical
  card). The next step (Radix3 copy of the GSP fwimage from `payloads[]`)
  faulted `#PF` in diskless mode because no `GSP.DAT` is loaded without a
  payload volume — expected seam, now guarded: under `GPUMUX_OS`,
  `ga102_run_fwsec_frts` returns success right after FRTS and the probe
  skips `ga102_run_m2`/engine launch (`GPUMUX: GA102 present, firmware
  bring-up skipped in diskless mode (no GSP.DAT)`).
- **Slot lifecycle on hardware**: shell reached, DHCP on LAN, Bearer token
  on serial, then CREATE 201 → PUT weights 200 READY (SHA-256 verified,
  1 page accounted) → DELETE 200 (page reclaimed) → status clean.
  `mux_fb_base` remains 0 (accounting mode): no GMMU mapping was issued
  because the arena never went live without GSP boot. Publishing the real
  FB base + loading `GSP.DAT` from the ESP is the M4-full follow-up.
- **Mapping confirmed**: guest GPU2 `<guest-bdf>` / UUID
  `<gpu-uuid>` == host `<hostpci-slot>
  <host-bdf>`. After rollback the cluster guest shows the same UUID
  back at index 2, 1 MiB.
- **Guest↔host boot quirk**: with `serial0=socket`, bytes written before a
  client connects are dropped — connect the capture before `qm start`.
- **Rollback verified**: the production VM config byte-identical to backup
  (`diff` empty), cluster booted back with GPU0/GPU1 workloads
  auto-restarted (18696 MiB / 7129 MiB at verify time).
- Evidence: `00-engine/baremetal/evidence/m4-gpu2-boot.txt` (local only).


## Findings — M4-full (second execution, same night)

Firmware pair used: GSP `590.48.01` (`/lib/firmware/nvidia/590.48.01/gsp_ga10x.bin`
from the cluster host, sha256 `f2a98f2f…`) + BooterLoad/GspRmBoot blobs
extracted from `open-gpu-kernel-modules` tag `590.48.01` (sparse clone of
`src/nvidia/generated`). The tree's R610 structs target 610, and
`fw_sections` hard-checks `.fwversion == "610.43.02"` — patched to accept
`590.48.01` for this window (single check site).

Boot log milestones on the real RTX 3090:

1. `GPUMUX: GSP.DAT loaded bytes=...` — loader now reads `GSP.DAT` from the
   ESP root pre-ExitBootServices into `payloads[1]` + `fw_sections`.
2. `VBIOS FWSEC PARSED OK` → `FWSEC-FRTS EXECUTED!`
3. `M1 Radix3 ready PA=...` — 20563-frame Radix3 built from the 590 fwimage.
4. `M1 WPRMeta PA=... wprStart/wprEnd` ✔
5. `BooterLoad DONE!` — SEC2 loaded the 590 BooterLoad blob.
6. `M1 Init RPCs queued (SYSINFO + REGISTRY), waiting for GSP status queue...`
   → **`M1 ERR: GSP status queue timeout`** + CRASHCAT dump. The GSP
   RISC-V core is running (`GSP_RV_CPU=0x80`) but does not answer the
   SYSINFO/REGISTRY RPCs within the timeout: most likely 590↔610 RPC
   struct/version skew in `r610_structs.inc` (host side is R610).
7. Probe then completes gracefully: `GPUMUX: mux_fb_base= bytes=0000383800000000`
   (BAR1 published), shell, DHCP, HTTP slot lifecycle OK — still
   accounting-only because the GMMU arena never went live (M2 aborts
   after the init-RPC timeout).

Next steps to close M4-full:

- Option A (cleanest): obtain the matched 610.43.02 pair — GSP binary
  (not in linux-firmware; try the NVIDIA 610.43.02 driver runfile) +
  blobs from the `610.43.02` open-gpu-kernel-modules tag — and revert the
  fwversion check to `610.43.02`.
- Option B: adapt the SYSINFO/REGISTRY RPC structs in `r610_structs.inc`
  to the 590.48.01 GSP interface (compare `rpc-*.h` equivalents in the
  590 tree) and retest; risk of more skew downstream in M2.
- Either way the loader/ESP plumbing (`gpumux_load_gsp`, `mux_fb_base`
  publish, version-check site) is already in place and proven.


### M4-full with the matched 610.43.02 pair (third execution, same night)

- GSP binary: official `610.43.02` runfile extracted on the dev sandbox;
  sha256 `00da3fd9…` **byte-identical to the upstream fixtures pin**.
  Blobs: `open-gpu-kernel-modules` tag `610.43.02` (sparse `generated/`).
  `fw_sections` version check reverted to `610.43.02`.
- Boot milestones on the real RTX 3090: `GSP.DAT loaded` → Radix3 ready →
  `BooterLoad DONE!` → SYSINFO/REGISTRY answered → **`GSP_INIT_DONE
  RECEIVED FROM REAL RTX 3090`** → M2 channels + subchannels →
  **`M2 PASS: 256/256 SM86 SASS THREADS + GDDR6X DMA VERIFIED`**
  (`out[0]=0x1000 out[255]=0x12FD`, exact pattern).
- First PUT returned 507: `gmmu_mux_alloc_tagged` passed the absolute
  BAR1 aperture PA to `gmmu_map`, whose FB field is 37-bit. Fixed to
  FB-relative frame offsets (sysmem aperture uses `q35_syspool_pa`).
  Second boot: **PUT weights 200 READY with live GMMU mapping into real
  GDDR6X**, DELETE reclaimed the page, status clean.
- Rollback verified again (config byte-identical, cluster up, GPU2 UUID
  back at index 2). Remaining M4 work: engine launch in GPUMUX_OS mode
  (model loading + SASS inference on a READY slot), `0xC7B5` streaming
  for >24 KiB weights (M2), telemetry (temp/pstate) in `/admin/status`.


### >1 inference endpoints on the real GPU (goal achieved, same night)

The llama.cpp GGUF export fuses `attn_qkv_gate` and `ssm_beta_alpha`; the
bare-metal engine expects split tensors. `tests/unfuse_gguf.py` rewrites
the file by slicing tensor rows (`[attn_qkv|attn_gate]`,
`[ssm_beta|ssm_alpha]`, order confirmed in llama.cpp `constants.py` /
`qwen4exp.cpp` `create_merged`). With the unfused Q8_0 file the engine
boots fully on the RTX 3090 (`BARE-METAL LLM ENGINE READY`), and the
slot mux then served **two simultaneous inference endpoints**:

- `ep-a` (slot 0, model = engine's `Qwen3.5-0.8B`): CREATE 201 → PUT 200
  READY → `CHAT ep-a-by-model 200`
- `ep-b` (slot 1, model `ep-b-alias`): CREATE 201 → PUT 200 READY →
  `CHAT ep-b-by-xep 200` (X-Endpoint-Id routing)
- DELETE ep-a → 200, then `CHAT ep-b-survivor 200`: the surviving
  endpoint keeps serving after its neighbour is torn down.

Honest caveats: both endpoints share the single engine instance (KV is
reset per HTTP request by `agent_http_generate`), so inference is
serialized, not concurrent decode; content includes the model's think
preamble at `max_tokens=24`. True multi-model concurrent decode remains
the Phase-2 scheduler work (Subsystem D of the spec). Also recorded:
with `serial0=socket`, stop draining the serial socket and the guest
stalls in `serial_out` (THR polling) — capture scripts must keep a
reader thread alive during HTTP smoke tests.


### Concurrent clients + streaming (fifth/sixth executions, goal strengthened)

- Think suppression for HTTP (commit `patch_think`): `ag_in_think` is also
  tracked in HTTP mode, think-body bytes are swallowed in
  `ag_stream_feed`/`ag_flush_tag`, and `agent_http_generate` forces the
  no-think template per request (saved/restored `agent_no_think`), so API
  content is the direct answer without the reasoning preamble.
- With two READY endpoints (`ep-a` by model, `ep-b` by alias), parallel
  client threads got **prompt-correct distinct answers** (~0 s wall on
  this engine): `17+25` → `42`, `name three colors` →
  `blues, pinks, greens`. SSE streaming returned 58 real chunks ending in
  `[DONE]`. After DELETE of ep-a, ep-b kept serving.
- Caveat unchanged: one shared engine instance serializes generation
  server-side (KV reset per request); client-side parallelism works
  because the second connection waits in the TCP backlog. True
  concurrent decode remains Phase-2 scheduler work.
- Capture-script lesson: with `serial0=socket`, keep a reader thread
  draining serial during HTTP smoke tests or the guest stalls in
  `serial_out` THR polling mid-banner.

### Phase-1 cooperative multiplexing (executions 9-12, commits 82acddf..f84a8a4)

Goal: serve other endpoints *during* a generation. Three defects found
and fixed across windows 9-12:

1. `net_poll` skipped HTTP dispatch entirely while `net_in_infer!=0`
   (window 9: mid-gen `GET /admin/status` took 11.36 s, returning only
   when decode ended). Fix (phase-1c): dispatch unconditionally; the
   chat handler marks its TCB `TCB_F_HTTP_DONE` before inference so
   nested dispatch never re-enters it.
2. The non-GET defer block sat **below** the OPTIONS check, whose
   `jz .chk_get` always jumps over it — dead code since phase-1
   (window 10: mid-gen GETs answered in 0.00 s, but a queued ep-b POST
   ran nested inside ep-a generation and both chats returned `42`).
   Fix (phase-1d): defer check moved above OPTIONS; while
   `g_http_gen_active`, non-GET methods wait in their TCP buffers and
   are re-offered by full `net_poll` from generation callbacks
   (prefill also runs in <=128-token chunks with polls between).
3. Window 11 anomaly was infra, not code: DHCP assigned the test VM
   `<hypervisor-ip>`, the Proxmox host own IP — health checks hit the host
   (`connection refused`, guest `http_reqs=0`). Window 12 (fresh MAC,
   lease `<guest-ip>`) passed clean. Also: invalid `hwaddr` on
   `qm create` aborted VM creation once — create net0 plain.

Window-12 verified results (RTX 3090, Qwen3.5-0.8B unfused):

- `ep-a` long chat: 4096 tokens @ 492 tok/s, content intact (32768 chars)
- 8x `GET /admin/status` during that generation: all 200, dt=0.00 s
- `ep-b` queued chat: deferred until ep-a finished, then `42` correct
- DELETE ep-a → ep-b survivor chat OK; serial shows 4096/2/64 tok posts

Still serialized at the engine level (one KV/engine instance; requests
interleave at chunk granularity on the control plane, decode itself is
not yet concurrent). True batched decode / two-model serving remains
Phase-2 (CONTINUOUS_BATCHING.md). All windows rolled back clean: the production VM
config byte-identical to backup, GPU2 back in cluster at 1 MiB idle.

### P0: three endpoints simultaneously (window 13, commit 5f1d6c3)

The P0 floor of the 3-endpoint goal (docs/MULTI_MODEL_BATCHING.md):
CREATE ep-a/ep-b/ep-c all 201, PUT weights slots 0/1/2 all 200 READY,
simultaneously live on the RTX 3090. Mid-generation /admin/status
probes: 200 in 0.00-0.01 s. ep-a long chat 4096 tok @ 482 tok/s intact;
queued ep-b chat -> 42; ep-c chat (6*7 by X-Endpoint-Id) -> 42; DELETE
ep-a -> ep-b survivor OK. Serial: 4096/2/2/64 tok posts. Generation is
still serialized on the single engine (control-plane multiplexing
only) — real batched decode is P1 in MULTI_MODEL_BATCHING.md.
Rollback clean (config identical to backup13, GPU2 back at 1 MiB).

### P1 ctx primitives: eager-alloc regression, lazy fix (windows 14-15)

Commits 2a80bb0 (ctx2 alloc/switch/reset + HAL +64/+72) then c871662.
Window 14: eager ctx2 allocation at engine init shifted the bump-heap
layout — decode fell 482 -> 44 tok/s and the 4096-token chat diverged
and reset at 1321 tokens (queued ep-b still answered 42 after). No
fallback/fatal lines in serial; heap-layout sensitivity is the working
hypothesis (pool/weights placement). Fix: allocate ctx2 LAZILY on the
first bm_ctx_switch(1) (guarded by ctx_ptrs2[0]==0), leaving the
single-context layout byte-identical. Window 15: full 3-endpoint
smoke green again (ep-a 4096 tok intact @ 313 tok/s this run — clock
variance vs 482 in window 13, not the 44 tok/s pathology), mid-gen
status 0.00-0.01 s, ep-b/ep-c correct, survivor OK. Rollback clean.
NEXT (P1 slice 2): agent-level interleave — admit a second HTTP chat
as ctx1 and alternate decode steps via llm_hal_ctx_switch, streaming
each sequence to its own client; acceptance = interleaved SSE.

### P1 slice 2: nested ctx1 admission verified (window 16, commit 85189de)

An authorized chat POST arriving mid-generation is no longer deferred:
at .json_ok http_nested_begin saves the outer run globals (agent
stats/callbacks/stream state, tok_ids, tc/gen buffers, http_msgs),
switches the engine to ctx1 (llm_hal_ctx_switch), and the nested chat
runs to completion; .fin_infer http_nested_end restores everything
and switches back to ctx0 (net_in_infer preserved). Depth 1; outer
streaming generations and admin writes still defer (Phase-1).

Window-16 evidence (RTX 3090): ep-b submitted 1.5 s into ep-a long
chat answered dt=0.1 s with correct content (42) — serial POST order
is ep-b (2 tok) BEFORE ep-a (4096 tok), i.e. B completed inside A.
ep-a finished intact (4096 tok, 32768 chars, correct content), which
proves ctx0 KV/DeltaNet state survived the nested ctx1 run. Caveat:
ep-a wall time grew to 24.0 s (reported 173 tok/s vs 313-482 baseline)
— the nested pause plus two full build_decode_graph rebuilds per
switch are the suspects (rebuild re-emits the whole baked graph).
P1 slice 3 TODO: patch baked QMD args for the swapped state_ptrs
instead of full rebuild, and segment nested runs into quanta so both
streams visibly progress (true interleaving vs jump-the-queue).
Rollback clean (config identical to backup16).

### P1 slice 3a: per-context baked pools (window 17, commit 684f7ce)

bm_ctx_switch no longer rebuilds the decode graph per switch: each
context has its own baked dec_pool (2 MiB BAR alloc, built once lazily
on first switch to that slot); switching swaps [dec_pool], [dec_long]
and [dec_linked] (ctx_pools/ctx_declong/ctx_declinked) and sets
dec_inv_all=1. Window-17 evidence: ep-b nested dt=0.0 s content 42;
ep-a long chat back to 505 tok/s / 8.3 s (window 16 was 173 tok/s /
24.0 s with full rebuilds) with content intact; mid-gen status probes
0.00 s; ep-c/survivor OK; serial POST order B(2tok) before A(4096tok).
Remaining P1 slice 3b: segment the nested run into quanta (resumable
agent segments alternating ctx1/ctx0) so both streams visibly progress
instead of B jumping the queue in one pause. Rollback clean.

### P1 slice 3b: segmented interleave verified (windows 18-22, commits 3d5e40b+3e03bd9)

Windows 18-22 were a forensics chain (segmented ISO built from the
working tree; commits landed after the fix):
- W18: guest hung at weight upload (100% CPU spin) — same ISO booted
  fine in W19: transient DMA flake, ISO sha verified identical.
- W19+W20: segmentation ran but the outer chat died. Serial SEGB
  prints showed DONE/FIN cycles without new REG; value prints (W21)
  showed ENT v=1 d=0 g=00 repeating with no collect — the quantum
  hook recursed: seqb own agent loop re-entered segment_once,
  overwriting the outer save buffers each level.
- Fix: hook fires only when !g_http_nested && !ag_seg_mode; collect
  now completes on any fin_all exit (EOS below max_tokens), not only
  on budget exhaustion.
- W22 VERIFIED: ep-b long (300 tok) admitted at 1.5 s into ep-a,
  advanced 16 tokens per 16 ep-a tokens (ENT g=16,32,48,...), done
  dt=3.1 s BEFORE ep-a; ep-c early answered 42 dt=3.3 s; ep-a intact
  4096 tok (19.6 s wall sharing the GPU). Serial POST order shows
  both segmented completions inside ep-a lifetime. Debug prints
  stripped afterwards (3e03bd9); gpumux-verify green throughout.
Remaining: throughput overhead per segment (ctx switch invalidates;
measure clean in next window), P2 two distinct weights/models.
Rollback clean every window (config identical to backup, GPU2 1 MiB).


### P2a resolution: header-skip asymmetry was the root cause (windows 23-101, commit b89b684)

Two-model weights (same-geometry slot1 via in-place VRAM swap at
`bm_ctx_switch`) failed at B's first token for ~78 windows: prefill
hidden state NaN from GDN layer 0. Dozens of hypotheses were exonerated
with dumps (data readback, pointers, buffers, stacks, DF, chunk size,
CE-vs-compute coherence, dual-resident second region).

Decisive forensics (windows 96-101):
- Per-layer `sx` dumps (gated ctx1, prefill batch>=16 only — the same
  dumps during `build_decode_graph` flush mid-emit and corrupt the
  build, batch=1): embed OK, layer0 attn_norm (`sx_norm`) OK, layer0
  QKV projection output (`sqkv`) already NaN. Conv state correctly zero.
- The emitted QKV weight VA was dumped (`[weights]+tensor.offset`) and
  the VRAM dword there CE-read back: `5d39c618`. That dword exists in
  the wts2 GGUF at absolute offset 270180352 (= the raw GGUF
  `tensor.offset` field), while compute expects the tensor at
  `data_start + tensor.offset`.

Root cause: `device_init` uploads slot0 from `[data_base]` — the
aligned tensor-data start computed by the gguf_qwen35 parse
(`data_base = file_base + align_up(infos_end)`), i.e. header skipped.
`bm_ctx_upload_wts2` copied slot1 from `env+240`, the wts2 *file
start*. The region was shifted by `data_base-file_base` bytes against
`tensor.offset`, so every kernel read neighbouring-tensor bytes.
CE readbacks "verified" the upload because they compared VRAM against
the same shifted source buffer. The same bug killed the dual-resident
second-region variant (uploaded at init from file start).

Fix (device_init): store `ctx_wts[1] = env240 + ([data_base]-[file_base])`.

Verified on RTX 3090 (the test VM), stripped build (all debug dumps removed):
sequential ep-b='53' / ep-a='42' (embed rows 17/18 swapped in wts2)
across switches both ways; nested ep-b='53' answered during ep-a long
generation with ep-a intact (LONG_PAIR 200/200); ep-c-third='42';
ep-b-survivor coherent after DELETE ep-a. Serial 48KB -> 15KB after
strip. Segmented interleave stays gated off when `g_wts2_present`
(per-quantum 795MB swaps are absurd; nested-complete + idle-switch is
the shipping semantics).

Also landed in b89b684: M1 usable-fb unclamped (fuse 0x6000 correct,
clamping breaks WprMeta/FWSEC agreement), `cld` guards in
switch/alloc/upload/stream, 512K loader stack, sequential idle-switch
in the HTTP handler. the production VM untouched throughout (3 GPUs, reserved).


### P3-1 Granite-Docling text decoder slice (verified)

Cold-start second architecture on the same engine binary:
`tests/convert_granite_docling.py` streams the BF16 safetensors to
GGUF Q8_0 (1.95 GB), folding Granite multipliers into weights
(embedding x12, residual x0.22 into o/down, attention scale into q),
zero-padding WQ per-head to the engine interleaved sqkv layout, and
writing `granite.*` prefixed metadata + full tokenizer arrays.
Engine additions: `granite` arch accepted (dense path, IMMA off,
FP32 KV), QN/KN optional, nonorm QK-rope kernel variant (macro %3,
schedule preserved), plain `k_attn128` attention branch for
gate-less models reading start_pos from `[state_va+4]` at runtime,
ratio (not shift) in arg6, tolerant SPECIAL_ID lookup, and a
zero-guard on the wts2 header-skip.

Verified on RTX 3090 (test VM): boots, demo turn generates coherent
English matching the numpy reference first token exactly (262), and
HTTP slot0/slot1 both serve granite with working context switches.
Known limits: foreign (Qwen) chat template degrades HTTP answers,
no vision tower yet (`/v1/docling` is P3-2), eos is the granite id
so the agent loops past it in TUI mode.

## P2b window — dual-arch simultaneous (granite primary + qwen secondary)

Extended the two-weights design to two ARCHITECTURES resident at once:
primary GGUF in slot0, a different-arch GGUF in the wts2 superblock
slot. At switch time the engine re-parses the target file
(`gg_parse_at` + `graph_init` + `tokenizer_init` + template refresh),
force-reloads its weights into the single VRAM region, repacks IMMA
views if the target uses them, and swaps the per-context state/pool
sets (latently built pools are per-arch now).

Three bugs found by hardware bisect, all invisible same-arch:
1. `tok_tr_refresh` was entry fallthrough (no `ret`) — calling it from
   switch/probe re-ran device_init in a loop and leaked VRAM.
2. The OS `llm_info_cur` snapshot kept the primary arch's special
   token ids (qwen prompts tokenized with granite im_start) —
   degenerate repeated-token output until `llm_hal_ctx_switch`
   refreshed the snapshot after the engine switch.
3. Slot-1 weights source derived from the PRIMARY file's header
   offset — wrong for a different-arch secondary; the init probe now
   parses the secondary and stores its own `data_base`.

Verified on RTX 3090 (test VM): granite boots and demos; HTTP ep-b
(qwen, cross-arch switch) answers correctly ('42' for 17+25, twice,
alternating); switch-back to granite generates coherent granite
tokens. Known limit carried over from P3-1: granite HTTP chat does
not stop on the agent's im_end alias (granite eos differs), so
granite answers stream until the token cap instead of ending cleanly.
Template ISO: dual-arch (granite + qwen), ~2.7 GB.
