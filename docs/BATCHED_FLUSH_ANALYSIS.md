# Batched flush stalls — static analysis (2026-12-20/21)

## Path facts (file:line)
- stream_to_gpu: host_device.asm:160 — NT-stores + sfence, no queue (CPU-side only).
- launch_ex: host_device.asm:203 — QMD at qmd_host+pending*1024, DEP0 chain, inc [pending].
- submit_and_wait: host_device.asm:285 — pre-arm [ctrl]+0x2010; methods at [ctrl]+0x1000; gpu_submit_compute(8); gpu_wait_u64([ctrl]+0x2010,[sequence]); returns m2_wait_u64 status, callers ignore it.
- flush_graph: host_device.asm:313 — REL0 -> [ctrl]+0x2010, target [sequence] (post-inc); streams pending QMDs; submit_and_wait.
- run_decode_pool / bake_decode_pool / run_static_pool: REL0 -> [ctrl]+0x2000 (host_device.asm:355,428,455); stamp [rbx+104]=[sequence].
- submit_decode_and_wait: host_device.asm:494 — pre-arm [ctrl]+0x2000=0; methods at [ctrl]+0x1000; gpu_submit_compute(8); spin cmp [ctrl]+0x2000 >= [sequence], 3M iters; on expiry falls to .tw_done and RETS WITH NO STATUS, graph in flight.
- m2_submit_comp: ga10x_m2.inc:455 — GPFIFO entry (1<<41)|pb_va; m2_comp_put++; USERD GPPUT; doorbell [m2_tok_comp] -> BAR0.
- m2_wait_u64: ga10x_m2.inc:491 — TSC budget 45e9 (~21s); eax=0 on timeout.
- Wrappers gpu_submit_compute / gpu_wait_u64: bm_qwen35_main.asm:48230/48234.

## Hypothesis (winner)
Nested-context flushes stall because an in-flight dec_pool graph is abandoned silently and the flush then shares the same channel/semaphore cell:
1. submit_decode_and_wait's 3M-iter spin has NO timeout signal (host_device.asm:494+): it can return with the graph in flight. The agent loop keeps submitting.
2. The next flush enters the same M2_H_CH_COMP path and waits on the shared semaphore cell ([ctrl]+0x2000 before a9f28c9, +0x2010 after). Probe data: expired flushes had GPFIFO put==get (no FIFO backlog) and the semaphore slot held ASCII garbage instead of the [sequence] counter -> the wait died on a stale/corrupted sync cell, not on queued work.
3. a9f28c9 tested slot collision + cache visibility on HW: dedicated slot + pre-arm and wbinvd had NO effect; releases fire late, occasionally corrupted. So the stall is serialization/stale-cell around in-flight decode work, not FIFO backlog nor cache visibility.

Falsifiable prediction: making the decode timeout observable and draining it before any nested flush enqueue should stop the ~20s grazes on affected boots.

## Fix (this branch)
- submit_decode_and_wait: returns eax=1/0 and records dec_stale + dec_stale_seq on expiry (no silent abandon).
- flush_graph / submit_and_wait / run_decode_pool: drain any stale in-flight submit (gpu_wait_u64 on its stamped slot/seq) before enrolling new work; clear on success.
- Single-seq path unchanged (flags stay 0); dedicated slot +0x2010 + pre-arm kept from a9f28c9.
## 2026-12-21 HW validation (post-fix cc8151e; test EFIs: env+392=1, RX cap 96K variant, +384 dbg variant; <test-vm> granite-batched ISO)

- Boot A (dbg EFI): SINGLE_A 250tok wall 3.7s (guest @69.2). PAIR BMAX=250: B 200 wall 1.0s (guest "250 tok @293.9"), A 200 wall 4.1s (guest @81.0), PAIR wall 4.1s, SINGLE_C 200. No flush hangs this boot (pre-fix boot had B dt=215s + A timeout; that boot was also net-wedged, so confounded).
- Boot B (solos): SOLO_B 200 wall 3.44s, completion_tokens=250 but only 323 chars (degenerate short tokens; completion_tokens alone is NOT a reliable token counter — always check CHARS). SOLO_A 200 wall 5.1s, 425 chars.
- Boot C (pair by curl): A 200 wall 0.55s / 1336 chars (finished BEFORE B was dispatched at +1.2s — fast-path solo decode, batching not involved), B 200 wall 0.56s / 1525 chars; guest rates @567/@555 tok/s; guest alive after pair.
- Boot-variant decode speed is an uncontrolled confounder: same EFI gave 49..81 tok/s (CPU/emit-bound) on boots A/B and ~455 tok/s wall (GPU-bandwidth-bound, baked-graph replay) on boot C. Do not attribute pair timings to batching until the fast/slow decode-path selector is understood.
- DB2BAT never appears in the HTTP path (db2_dbg is only set around bm_seq_smoke, host_graph.asm:4523/4538) -> HTTP engagement of bm_decode_batch2 is still marker-unproven. Boot A asymmetry (B fast, A slow) is consistent with batched-drain at a segment boundary or with registration fallback; cannot distinguish today.
- Post-pair solo B on boot A: empty HTTP reply at 14.27s, then guest wedged at idle prompt (RIP 0x180005129, ARP dead). The idle wedge also happens with no pairs on ~50% of boots within minutes (host load ~10); treat as environment/guest-idle issue, not batched-specific, until proven otherwise.
- Token race (harness lesson): /health is unauthenticated; grab the Bearer token only AFTER ping success and verify with /v1/models 200, else a previous boot token yields 401 on real endpoints. serial_drain.py already uses buffering=0.

DECISION: env+392 (batched gate) stays default OFF. Pairs complete without hangs post-fix on 2/2 tested boots, but lifting the gate needs (1) db2_dbg driven from env+384 inside bm_decode_batch2 for engagement proof, (2) root-causing the boot-variant fast/slow decode path, (3) 2-3 clean BMAX=250 boots.
