section .rodata
bad_gpu: db 'GPU selection, initialization or VRAM allocation failed',10,0
bad_seq_head: db 'VRAM allocation failed: the attention cache for --max-seq ',0
bad_seq_mid: db ' does not fit in free GPU memory. Try --max-seq ',0
bad_seq_tail: db ' or lower.',10,0
section .bss
ctrl: resq 1
qmd_pool: resq 1
dec_pool: resq 1
sequence: resq 1
pending: resq 1
dec_long: resb 1
dec_ready: resb 1
dec_linked: resb 1
dec_inv_all: resb 1
alignb 8
dec_fwd_cnt: resq 1
dec_tot_cnt: resq 1
batch_pool: resq 1         ; round21: dedicated 2 MiB baked batched chain
batch_tot_cnt: resq 1
batch_baked: resb 1        ; round21: batched chain baked (1) / legacy (0)
bake_variant: resb 1       ; round22: bisect knob mirror (env +400)
resb 6
alignb 64
qmd_host: resb 4096*1024
program: resq 1
stage: resq 1
weights: resq 1
args: resq 32
grid_y: resd 1
grid_z: resd 1
k_block_x: resd 1
k_regs: resd 1
k_shmem: resd 1
k_smem_cfg: resd 1
k_prefetch: resd 1
section .text
; gpu_init already ranks NVRM CARD_INFO entries by PCI domain/bus/device/function.
device_init:
    call gpu_init
    test rax,rax
    js fail_gpu
    mov edi,1048576
    mov esi,1|2|8
    call alloc_checked
    mov [ctrl],rax
    ; round11: 4 x 2 MiB coherent sysmem QMD regions (flag 2 -> syspool).
    ; Syspool budget (64 MiB): ctrl 1 + pools 8 + dec 2 + main's blob_win 32
    ; + g_ppm_buf 8 + vis 4+4.5+0.03 ~= 59.5 worst case -> the 4 pools are
    ; net zero vs the old 2x4 MiB, and the 4 MiB evict buffer fits (~63.5).
    mov edi,2<<20
    mov esi,2|8|16
    call alloc_checked
    mov [qmd_pool],rax
    mov [pool_ptrs],rax
    mov edi,2<<20
    mov esi,2|8|16
    call alloc_checked
    mov [qmd_pool2],rax
    mov [pool_ptrs+8],rax
    mov edi,2<<20
    mov esi,2|8|16
    call alloc_checked
    mov [qmd_pool3],rax
    mov [pool_ptrs+16],rax
    mov edi,2<<20
    mov esi,2|8|16
    call alloc_checked
    mov [qmd_pool4],rax
    mov [pool_ptrs+24],rax
    ; round14: 8 MiB evict buffer (syspool budget 43/64, fits without
    ; trimming). Hypothesis: GA102 L2 = 6 MiB > the 4 MiB churn of fix11,
    ; which left the pool's hot lines resident; 8 MiB > L2 forces turnover.
    mov edi,8<<20
    mov esi,2|8|16
    call alloc_checked
    mov [evict_buf],rax
    ; round15: 16 rotating VA slots per pool (64 total), SAME PA, distinct
    ; VA. Base 0x400000000 (2^34): above the 8 GiB identity RAM map (no
    ; CPU PTE collision) and < 2^40 so the DEP0 link (VA>>8, 32-bit)
    ; stays representable. GPU: m2_map_pages_4k (COH_SYS, volatile) once
    ; at init; CPU: map_pages (cacheable) once. Per flush the rotation is
    ; a pure pointer choice; the existing per-flush gpu_tlb_invalidate
    ; covers the new slot VA. 32768 gmmu_map calls at boot (~50-150 ms).
    push rbx
    push rbp
    push r13
    push r14
    push r15
    lea rbp,[pool_ptrs]
    mov rbx,0x400000000
    xor r15d,r15d               ; k: pool 0..3
.slk:
    mov rax,[rbp+r15*8]
    mov r13,rax                 ; r13 = pool VA (== PA, identity syspool)
    xor r14d,r14d               ; j: slot 0..15
.slj:
    mov rcx,r15
    shl rcx,4                   ; k*16
    add rcx,r14
    shl rcx,21
    add rcx,rbx
    mov r12,rcx                 ; r12 = slot VA
    call map_slot
    inc r14
    cmp r14,16
    jb .slj
    inc r15
    cmp r15,4
    jb .slk
    pop r15
    pop r14
    pop r13
    pop rbp
    pop rbx
    ; round19: sample proof after the pre-map. 'W' markers: ok byte +
    ; resolved PA (lo,hi). Expected: slot0 -> [qmd_pool] PA, ctrl -> [ctrl].
    mov rsi,0x400000000
    lea rdx,[wk_slot]
    call gpu_gmmu_walk
    mov [wk_ok0],al
    mov al,0x57
    call bm_emit_ser
    movzx eax,byte [wk_ok0]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov rax,[wk_slot]
    mov eax,eax
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    shr rax,32
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov rsi,[ctrl]
    lea rdx,[wk_ctrl]
    call gpu_gmmu_walk
    mov [wk_ok1],al
    mov al,0x57
    call bm_emit_ser
    movzx eax,byte [wk_ok1]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov rax,[wk_ctrl]
    mov eax,eax
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    shr rax,32
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov qword [fls_cell_off],0x2010
    mov edi,2<<20
    mov esi,2|8|16                   ; BAR-mapped VRAM for persistent decode QMD graph
    call alloc_checked
    mov [dec_pool],rax
    mov edi,2<<20                    ; round21: dedicated baked batched pool
    mov esi,2|8|16
    call alloc_checked
    mov [batch_pool],rax
    mov edi,sass_end
    sub edi,sass_begin
    add edi,4096
    mov esi,2|16
    call alloc_checked
    mov [program],rax
    mov rdi,rax
    mov esi,sass_begin
    mov ecx,sass_end
    sub ecx,esi
    rep movsb
    sfence
    mov edi,16<<20
    mov esi,2|16                     ; 16 MiB BAR window, then VRAM-to-VRAM DMA
    call alloc_checked
    mov [stage],rax
    cmp byte [vram_blob],0
    jne .dev_vram
    mov rdi,[data_bytes]
    xor esi,esi
    call alloc_checked
    mov [weights],rax
    mov [wts_base],rax
    mov [ctx_wts_base+0],rax
    mov r12,rax
    jmp .dev_ram_up
.dev_vram:
    mov rdi,[data_bytes]
    xor esi,esi
    call alloc_checked
    mov [weights],rax
    mov [wts_base],rax
    mov [ctx_wts_base+0],rax
    mov [ctx_wts],rax
    mov r12,rax
    jmp .dev_ram_up
.dev_ram_up:
    mov rax,[data_base]
    sub rax,[file_base]
    mov [blob_hdr],rax
    cmp byte [blob_mode],0
    jne .upload_boot
    mov r13,[data_base]
    jmp .upload_r14
.upload_boot:
    mov r13,rax
.upload_r14:
    mov r14,[data_bytes]
.upload:
    mov r15d,16<<20
    cmp r14,r15
    cmovb r15,r14
    cmp byte [blob_mode],0
    jne .upload_rd
    mov rdi,[stage]
    mov rsi,r13
    mov rdx,r15
    call stream_to_gpu
    jmp .upload_dma
.upload_rd:
    xor edi,edi
    mov rsi,r13
    mov rdx,[stage]
    mov rcx,r15
    call bm_blob_read
.upload_dma:
    mov rdi,r12
    mov rsi,[stage]
    mov rdx,r15
    call gpu_dma_copy
    add r12,r15
    add r13,r15
    sub r14,r15
    jnz .upload
    ; gpu-mux P2a: remember per-slot weights RAM sources for in-place
    ; DMA swap at ctx switch (second VRAM region broke compute reads).
    cmp byte [vram_blob],0
    jne .dev_skipwts0
    mov rax,[data_base]
    mov [ctx_wts+0],rax
.dev_skipwts0:
    mov qword [ctx_wts_loaded],0
    cmp byte [vram_blob],0
    jne .wts2_done
    cmp byte [blob_mode],0
    jne .wts2_done
    cmp byte [is_qwen4],0
    jne .wts2_done
    mov rax,[bm_env_ptr]
    mov rax,[rax+240]
    test rax,rax
    jz .wts2_absent
    mov rcx,[data_base]
    sub rcx,[file_base]
    add rax,rcx
.wts2_absent:
    mov [ctx_wts+8],rax
.wts2_done:
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],64
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov byte [dec_ready],0
    mov byte [dec_linked],0
    ret
; Copy to a CPU-visible GPU mapping. Non-temporal stores coalesce the
; write-combined PCIe transactions for both weights and QMDs.
stream_to_gpu:
    cld
    mov rcx,rdx
    shr rcx,6
    jz .tail
.stream:
    movdqu xmm0,[rsi]
    movdqu xmm1,[rsi+16]
    movdqu xmm2,[rsi+32]
    movdqu xmm3,[rsi+48]
    movntdq [rdi],xmm0
    movntdq [rdi+16],xmm1
    movntdq [rdi+32],xmm2
    movntdq [rdi+48],xmm3
    add rsi,64
    add rdi,64
    dec rcx
    jnz .stream
.tail:
    mov rcx,rdx
    and ecx,63
    rep movsb
    sfence
    ret

; gpu-mux round8: bounded stale drain. m2_wait_u64 burns a full ~21s budget;
; draining a dead graph with it costs 21s per stale flush (the 42s/flush
; grind). One bounded attempt (~1s; TSC ~2.1e9 ticks/s): if the release
; lands the graph was merely slow -> proceed; if not, abandon it (its cell
; is rotated out of use, a late release there is ignored). Caller clears
; the stale flag either way, so one timed-out flush costs ~1s + its own
; wait, never a second full drain.
drain_bounded:
    push rcx
    push rdx
    rdtsc
    shl rdx,32
    or rax,rdx
    mov rcx,rax
    add rcx,2000000000
.lp:
    mov rax,[rdi]
    cmp rax,rsi
    jae .ok
    pause
    rdtsc
    shl rdx,32
    or rax,rdx
    cmp rax,rcx
    jb .lp
    xor eax,eax
    pop rdx
    pop rcx
    ret
.ok:
    lfence
    mov eax,1
    pop rdx
    pop rcx
    ret

; gpu-mux round10: short poll (rdi=cell, rsi=target) -> eax=1 signaled / 0 miss.
; ~100ms budget at TSC ~2.1e9 ticks/s. A miss means the first pass over freshly
; streamed content fetched stale (probe R, fix9 HW): resubmit, do not wait.
poll_cell_short:
    push rcx
    push rdx
    rdtsc
    shl rdx,32
    or rax,rdx
    mov rcx,rax
    mov rax,210000000          ; ~100 ms: >5 ms legitimate kernels must not resubmit
    add rcx,rax
.ps_lp:
    mov rax,[rdi]
    cmp rax,rsi
    jae .ps_ok
    pause
    rdtsc
    shl rdx,32
    or rax,rdx
    cmp rax,rcx
    jb .ps_lp
    xor eax,eax
    pop rdx
    pop rcx
    ret
.ps_ok:
    lfence
    mov eax,1
    pop rdx
    pop rcx
    ret

; gpu-mux round8: cacheable-store copy for the per-flush QMD pool stream.
; The flush re-streams 48-265KB every flush with NT stores (movntdq) and the
; GPU released garbage (cell=0xcc0690e3) while the CPU readback (T2) saw the
; right data: what the GPU fetches is not what the WC combine path shows.
; dec's in-place 8B patching uses plain stores and never fails, so mirror
; it: plain movdqu stores + sfence (the submit doorbell is an MMIO write,
; ordered after the sfence). Weights keep NT: one-shot upload, throughput.
stream_pool_to_gpu:
    cld
    mov rcx,rdx
    shr rcx,6
    jz .spt
.spl:
    movdqu xmm0,[rsi]
    movdqu xmm1,[rsi+16]
    movdqu xmm2,[rsi+32]
    movdqu xmm3,[rsi+48]
    movdqu [rdi],xmm0
    movdqu [rdi+16],xmm1
    movdqu [rdi+32],xmm2
    movdqu [rdi+48],xmm3
    add rsi,64
    add rdi,64
    dec rcx
    jnz .spl
.spt:
    mov rcx,rdx
    and ecx,63
    rep movsb
    sfence
    ret
alloc_checked:
    call gpu_alloc
    test rax,rax
    jz fail_gpu
    ret
fail_gpu:
    lea rdi,[bad_gpu]
    jmp fatal

; pool_begin: start one dynamic QMD chain: resolve the ping-pong region once
; per chain so queue-time self-VA/links (target_pool) and the flush-time copy
; destination (pool_cur) are the SAME region.
pool_begin:
    cmp byte [pool_open],0
    jne .pb_cur
    ; round15/17: VA rotation. pool_cur = base + (win & 63)*2MiB: a
    ; virgin VA per window (reuse distance 64). The SKED fetch cache is
    ; keyed by VA, so a fresh VA forces a miss -> the fetch reads DRAM.
    ; round17: [qmd_pool] = the current window, so the 627 idiom sites
    ; (mov rax,[qmd_pool]) stamp the window without any call - pool_begin
    ; clobbers ONLY rax, matching the idiom's register contract (fix16's
    ; call also clobbered rcx/ecx and broke downstream sites).
    movzx eax,byte [pool_sel]
    and eax,63                   ; 64 windows = all 4 pools' 16 slots
    shl eax,21
    add rax,[win_base]
.pbst:
    mov [pool_cur],rax
    mov [qmd_pool],rax           ; round17: [qmd_pool] tracks the window
    inc byte [pool_sel]
    mov byte [pool_open],1
.pb_cur:
    mov rax,[pool_cur]
    mov [target_pool],rax
    ret

; map_slot: r12 = slot VA, r13 = pool VA (== PA). One 2 MiB slot:
; GPU GMMU (COH_SYS, volatile) + CPU page table (cacheable). Both
; preserve r12-r15, so the caller's loops survive.
map_slot:
    mov rdi,r12
    mov rsi,r13
    mov edx,512
    mov ecx,2
    mov r8d,1
    call gpu_map_4k
    test eax,eax
    jz fail_gpu
    mov rdi,r12
    mov rsi,r13
    mov r8,512
    xor r9d,r9d
    call gpu_cpu_map
    ret

; Legacy 32-thread launch wrapper (used by fallback kernels).
launch:
    mov dword [k_block_x],32
    mov dword [k_regs],64
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
; Configurable launch: EDI = linked SASS symbol, ESI = grid_x.
; Caller fills args, grid_y, grid_z, k_block_x, k_regs, k_shmem, k_smem_cfg, k_prefetch.
; Targets [qmd_pool] unless building persistent decode graph ([build_target_pool]).
launch_ex:
    ; round18: every dynamic chain's first QMD resolves the flush window
    ; HERE (pending==0 and target == [qmd_pool]), so emit-time link stamps
    ; and the flush stream target ([pool_cur]) are the same window whichever
    ; path opened the chain. Static bakes (dec_pool / mtp pools) keep fixed
    ; VAs. pool_begin clobbers ONLY rax (dead on entry; edi preserved).
    cmp qword [pending],0
    jne .win_ok
    mov rax,[target_pool]
    cmp rax,[qmd_pool]
    jne .win_ok
    call pool_begin
.win_ok:
%ifdef PROFILE_QMD
    mov rax,[pending]
    cmp eax,4096
    jae bad_shape
    mov edx,edi
    or edx,[profile_group]
    mov [profile_ids+rax*4],edx
%endif
    push rbx
    push rsi
    sub edi,sass_begin
    mov rsi,[program]
    add rsi,rdi
    mov ebx,[pending]
    cmp ebx,4096
    jae bad_shape
    shl ebx,10
    add rbx,qmd_host
    mov rdi,rbx
    mov edx,[k_prefetch]
    lea rcx,[rbx+0x100]
    mov r8d,[k_regs]
    mov r9d,[k_shmem]
    call gpu_fill_qmd_base
    ; Override smem_cfg if != 9 (e.g., 17 = 64KB SMEM for HMMA prefill)
    mov eax,[k_smem_cfg]
    cmp eax,9
    je .cfg_ok
    mov ecx,[rbx+17*4]
    and ecx,~(0x3f<<18)
    mov edx,eax
    shl edx,18
    or ecx,edx
    mov [rbx+17*4],ecx
    mov ecx,[rbx+20*4]
    and ecx,~(0x3f<<17)
    shl eax,17
    or ecx,eax
    mov [rbx+20*4],ecx
.cfg_ok:
    mov rax,rbx
    sub rax,qmd_host
    add rax,[target_pool]
    cmp qword [pending],0
    je .root
    mov rdx,rax
    shr rdx,8
    mov [rbx-1024+QMD_DEP0_PTR_OFF],edx
    or dword [rbx-1024+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
.root:
    add rax,256
    mov [rbx+32*4],eax
    shr rax,32
    or eax,(0x30<<19)
    mov rdx,[target_pool]
    cmp rdx,[pool_cur]
    jne .cbuf_noinv
    or eax,(1<<18)
.cbuf_noinv:
    mov [rbx+33*4],eax
    pop rax
    mov [rbx+48],eax
    mov eax,[grid_y]
    mov [rbx+52],eax
    mov eax,[grid_z]
    mov [rbx+56],eax
    mov ax,[k_block_x]
    mov [rbx+74],ax
    lea rdi,[rbx+0x260]
    lea rsi,[args]
    mov ecx,32
    rep movsq
    inc qword [pending]
    pop rbx
    ret

section .bss
target_pool: resq 1
dec_stale: resb 1          ; decode submit timed out: graph may be in flight
dec_dump: resb 1           ; round25: one-shot DEC stale channel dump latch
sub_resub: resb 1          ; round25: 1 = short-poll+resubmit for this submit
dec_tail_ptr: resq 1       ; round25: tail QMD VA for resubmit re-patch
resb 7
dec_stale_seq: resq 1      ; sequence stamped on that decode submit
fls_stale: resb 1          ; flush/submit_and_wait timed out
fls_stale_seq: resq 1      ; sequence stamped on that flush submit
pb_put: resq 1            ; pushbuffer slot counter: every submit rotates
tmo_dump: resb 1           ; one-shot timeout dump latch
tmo_buf: resb 64           ; channel-state dump staging (from ENV_GPU_STATE_DUMP)
fls_pending: resq 1        ; T1: pending count at flush_graph entry (pre-zeroing)
fls_last_qmd: resq 1       ; T1: CPU ptr of the patched last QMD (qmd_host side)
stream_retries: resb 1     ; T2/T3: tail-verify re-stream counter (global cap 4)
resb 7
bsp_cnt:        resq 1         ; round24: bake_static_pool verify count
qmd_pool2: resq 1          ; round11: 4-pool rotation, reuse distance 4
qmd_pool3: resq 1
qmd_pool4: resq 1
pool_sel: resb 1           ; round11: next-pool selector (masked 0..3 on read)
pool_ptrs: resq 4          ; round15: the 4 pool VAs, for the slot pre-map
wk_slot: resq 3            ; round19: gmmu_walk out (PA, aperture, bytes)
wk_ctrl: resq 3
wk_ok0: resb 1
wk_ok1: resb 1
evict_buf: resq 1          ; round11: 4 MiB self-copy churn buffer (L2 eviction)
resub_r: resb 1            ; round11: resubmit result byte for the R marker
pool_cur: resq 1           ; ping-pong: region of the current flush
pool_open: resb 1          ; ping-pong: chain already resolved this flush
fls_cell_off: resq 1       ; rotating flush semaphore cell offset
fls_stale_off: resq 1      ; cell offset of the stale flush (drain target)
fls_tmo_cnt: resq 1       ; round8/10: FIRST-ATTEMPT timed-out flushes (T1 field 45)
section .text

; Submit pushbuffer pointing to RDI = root QMD VRAM VA and wait for [sequence].
submit_and_wait:
    push rbx
    mov rbx,rdi
    cmp byte [fls_stale],0
    je .nodrain
    mov rdi,[ctrl]
    add rdi,[fls_stale_off]
    mov rsi,[fls_stale_seq]
    call drain_bounded
    mov byte [fls_stale],0
.nodrain:
    mov rax,[ctrl]
    add rax,[fls_cell_off]
    mov qword [rax],0
    mov rdi,[ctrl]
    add rdi,0x1000
    ; Rotate the pushbuffer: a timed-out graph may still be fetching
    ; the methods at the previous slot while this submit overwrites
    ; them, and both GPFIFO entries point at the same VA. 8 x 64B.
    mov eax,[pb_put]
    and eax,7
    shl eax,6
    add rdi,rax
    inc qword [pb_put]
    mov dword [rdi],NVM_HDR(1,NVC7C0_INV_SHADER_CACHES_NO_WFI,1)
    mov dword [rdi+4],NVC7C0_INV_ALL_CACHES_VAL
    mov dword [rdi+8],NVM_HDR(1,NVC7C0_INVALIDATE_SKED_CACHES,1)
    mov dword [rdi+12],0
    mov dword [rdi+16],NVM_HDR(1,NVC7C0_SEND_PCAS_A,1)
    mov rax,rbx
    shr rax,8
    mov [rdi+20],eax
    mov dword [rdi+24],NVM_HDR(1,NVC7C0_SEND_SIGNALING_PCAS2_B,1)
    mov dword [rdi+28],NVC7C0_PCAS_PREFETCH_SCHEDULE
    sfence
    mov esi,8
    call gpu_submit_compute
    ; round10: short poll (~5ms TSC), on miss re-submit the SAME graph.
    ; Probe R (fix9 HW) proved it: the first pass over freshly streamed
    ; content fetches stale; a second read of the same DRAM signals. The
    ; resubmit re-patches the release (seq+1, host+pool), zeroes the cell
    ; and takes a fresh pb slot; the second pass consumes the same args
    ; (sx/KV rewritten correctly - readback OK) and its writes are pure
    ; copies, so running the graph twice is idempotent. Bounded: 1 resubmit
    ; per flush; a second miss is absorbed as before. Cost ceiling: one
    ; extra graph execution per timed-out flush vs the 21s full wait it
    ; replaces. Item 2: no per-range L2 invalidate exists in the GA102
    ; driver (NVC7C0 0x1698/0x1011/0x298 are global bitmasks, already in
    ; every pb; the GMMU TLB is global ALL_VA and ruled out in HW) ->
    ; the double-submit is the fix, not a fallback.
    mov rdi,[ctrl]
    add rdi,[fls_cell_off]
    mov rsi,[sequence]
    call poll_cell_short
    test eax,eax
    jnz .sw_ok
    inc qword [fls_tmo_cnt]          ; T1 field 45: first-attempt timeouts
    mov rax,[fls_cell_off]
    mov [fls_stale_off],rax
    mov rsi,[sequence]
    mov [fls_stale_seq],rsi
    cmp byte [tmo_dump],0
    jne .resub
    mov byte [tmo_dump],1
    lea rdi,[tmo_buf]
    mov rax,[bm_env_ptr]
    call [rax+ENV_GPU_STATE_DUMP]
    mov al,0x54
    call bm_emit_ser
    mov al,0x31
    call bm_emit_ser
    mov al,0x20
    call bm_emit_ser
    ; T1 fixed order, all fields 8-hex space-separated:
    ; 1 GPGET 2 GPPUT 3 comp_put lo32 4 token 5 hud_wait_tot lo32
    ; 6 hud_wait_busy lo32 7 GR busy word 8 ctrl VA lo 9 ctrl VA hi
    ; 10 pool_cur VA lo 11 pool_cur VA hi 12 fls_pending 13 lastQMD+96
    ; 14 lastQMD+100 15 lastQMD+104 16 ctrl+0x2000 17 ctrl+0x2010
    ; 18 sequence 19 dec_stale 20 dec_stale_seq 21 fls_stale_seq
    ; 22..37 ctrl+0x2000..0x2038 qwords (lo,hi)  38..40 pool-tail
    ; +96/+100/+104 readback AFTER the timeout
    ; 41 pool_sel 42 pool_open 43 tail-256B host-vs-pool mismatch count
    ; 44 fls_cell_off (rotating flush cell: 0x2010/0x2020/0x2030/0x2040)
; 45 fls_tmo_cnt (first-attempt timed-out flushes this boot)
; 46 window index (pool_sel & 63) of the dumped flush
; 47 g_http_nested (nested-context byte of the dumped flush)
; 48 batch_baked (round21: 1 = batched chain baked, 0 = legacy)
    mov eax,[tmo_buf]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[tmo_buf+4]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[tmo_buf+8]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[tmo_buf+16]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[tmo_buf+20]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[tmo_buf+28]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[tmo_buf+36]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov rax,[ctrl]
    mov eax,eax
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    shr rax,32
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov rax,[pool_cur]
    mov eax,eax
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    shr rax,32
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[fls_pending]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov rdi,[fls_last_qmd]
    test rdi,rdi
    jz .t1_noqmd
    mov eax,[rdi+96]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[rdi+100]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[rdi+104]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    jmp .t1_cells
.t1_noqmd:
    xor eax,eax
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    xor eax,eax
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    xor eax,eax
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
.t1_cells:
    mov rax,[ctrl]
    mov eax,[rax+0x2000]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[rax+0x2010]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[sequence]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    movzx eax,byte [dec_stale]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[dec_stale_seq]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[fls_stale_seq]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov rax,[ctrl]
    add rax,0x2000
    mov ecx,8
.tnb_lp:
    mov eax,[rax]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[rax+4]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    add rax,8
    dec ecx
    jnz .tnb_lp
    mov rdi,[pool_cur]
    mov rax,[fls_pending]
    dec rax
    shl rax,10
    add rdi,rax
    mov eax,[rdi+96]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[rdi+100]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[rdi+104]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    movzx eax,byte [pool_sel]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    movzx eax,byte [pool_open]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov rsi,[fls_last_qmd]
    mov rdi,[pool_cur]
    mov rax,[fls_pending]
    dec rax
    shl rax,10
    add rdi,rax
    xor edx,edx
    mov ecx,64
.tcb_lp:
    mov eax,[rsi]
    cmp eax,[rdi]
    jne .tcb_ne
.tcb_ok:
    add rsi,4
    add rdi,4
    dec ecx
    jnz .tcb_lp
    jmp .tcb_pr
.tcb_ne:
    inc edx
    jmp .tcb_ok
.tcb_pr:
    mov eax,edx
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[fls_cell_off]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[fls_tmo_cnt]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    movzx eax,byte [pool_sel]
    and eax,63
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    ; round20 field 47: nested-context byte of the dumped flush
    ; (1 = inside http_nested_begin/end; 0 = outer/boundary submit)
    mov rax,[bm_env_ptr]
    movzx eax,byte [rax+ENV_NESTED_BYTE]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    ; round21 field 48: batch_baked (1 = batched chain baked in batch_pool)
    movzx eax,byte [batch_baked]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    ; round9 item 3: one-shot dump of every migrated QMD's release fields
    ; (+96..+112, host side = what was streamed). 'U' marker. If 0xcc0690e3 /
    ; 0x00ba0023 shows up as some QMD's +104, the walk is off by one.
    mov rsi,[fls_last_qmd]
    mov rax,[fls_pending]
    dec rax
    shl rax,10
    sub rsi,rax
    mov al,0x55
    call bm_emit_ser
    mov r9d,[fls_pending]
.udq_lp:
    mov ecx,4
.udq_w:
    mov eax,[rsi+96]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    add rsi,4
    dec ecx
    jnz .udq_w
    mov al,10
    call bm_emit_ser
    dec r9d
    jnz .udq_lp
    jmp .resub
.resub:
    ; round10: normal-path re-submit of the same graph (probe R promoted).
    ; Max 1 per flush; a second miss is absorbed (fls_stale, drain next).
    ; round11 item 2: force L2 turnover of the just-streamed pool lines
    ; BEFORE the re-submit. gpu_dma_copy (m2_dma_copy, env 24) is a
    ; blocking COPY-engine launch with its OWN semaphore (m2_sem_seq, not
    ; the fls cell): no side effect on the flush channel state. 8 MiB
    ; self-copy ~1-2 ms per stale flush (round14: the 4 MiB churn of
    ; fix11 did not rotate the hot lines in HW; 4 MiB < 6 MiB L2).
    ; Deterministic rotation beats a grace poll: waiting costs ~50-100x
    ; more and only rotates if LRU ages the lines; the DMA churn rotates
    ; them unconditionally.
    mov rdi,[evict_buf]
    mov rsi,[evict_buf]
    mov rdx,8<<20
    call gpu_dma_copy
    inc qword [sequence]
    mov rsi,[fls_last_qmd]
    mov rax,[ctrl]
    add rax,[fls_cell_off]
    mov [rsi+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rsi+100],eax
    mov rax,[sequence]
    mov [rsi+104],rax
    mov rdx,[fls_last_qmd]
    sub rdx,qmd_host
    mov rsi,[pool_cur]
    add rsi,rdx
    mov rax,[ctrl]
    add rax,[fls_cell_off]
    mov [rsi+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rsi+100],eax
    mov rax,[sequence]
    mov [rsi+104],rax
    sfence
    mov rax,[ctrl]
    add rax,[fls_cell_off]
    mov qword [rax],0
    mov rdi,[ctrl]
    add rdi,0x1000
    mov eax,[pb_put]
    and eax,7
    shl eax,6
    add rdi,rax
    inc qword [pb_put]
    mov dword [rdi],NVM_HDR(1,NVC7C0_INV_SHADER_CACHES_NO_WFI,1)
    mov dword [rdi+4],NVC7C0_INV_ALL_CACHES_VAL
    mov dword [rdi+8],NVM_HDR(1,NVC7C0_INVALIDATE_SKED_CACHES,1)
    mov dword [rdi+12],0
    mov dword [rdi+16],NVM_HDR(1,NVC7C0_SEND_PCAS_A,1)
    mov rax,[pool_cur]
    shr rax,8
    mov [rdi+20],eax
    mov dword [rdi+24],NVM_HDR(1,NVC7C0_SEND_SIGNALING_PCAS2_B,1)
    mov dword [rdi+28],NVC7C0_PCAS_PREFETCH_SCHEDULE
    sfence
    mov esi,8
    call gpu_submit_compute
    mov rdi,[ctrl]
    add rdi,[fls_cell_off]
    mov rsi,[sequence]
    call gpu_wait_u64
    ; round11: keep the R marker as signal: 0 = resubmit signaled,
    ; 1 = resubmit also stale (absorbed). Stored in bss so the emitters
    ; cannot clobber the result.
    mov [resub_r],al
    mov al,0x52
    call bm_emit_ser
    xor byte [resub_r],1
    and byte [resub_r],1
    movzx eax,byte [resub_r]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    cmp byte [resub_r],0
    jne .absorb
    mov byte [fls_stale],0
    pop rbx
    ret
.absorb:
    mov byte [fls_stale],1          ; both attempts stale: absorb
    mov rsi,[sequence]
    mov [fls_stale_seq],rsi
.tdone:
    pop rbx
    ret
.sw_ok:
    mov byte [fls_stale],0
    pop rbx
    ret

; Submit a complete linked dynamic device graph from qmd_host -> qmd_pool.
flush_graph:
    push rbx
    cmp byte [dec_stale],0
    je .nodrain
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[dec_stale_seq]
    call drain_bounded
    mov byte [dec_stale],0
.nodrain:
    mov rbx,[pending]
    test rbx,rbx
    jz .done
%ifdef PROFILE_QMD
    call profile_prepare
%endif
    mov byte [stream_retries],0   ; round18: per-flush verify budget
    mov [fls_pending],rbx
    dec rbx
    shl rbx,10
    add rbx,qmd_host
    mov [fls_last_qmd],rbx
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    inc qword [sequence]
    mov rax,[ctrl]
    add rax,[fls_cell_off]
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov rax,[sequence]
    mov [rbx+104],rax
    mov rax,[fls_cell_off]
    add rax,16
    cmp rax,0x2050
    jae .rot_ok
    mov rax,0x2010
.rot_ok:
    mov [fls_cell_off],rax
    mov rdx,[pending]
    shl rdx,10
    mov rdi,[pool_cur]
    mov esi,qmd_host
.vf_lp:
    call stream_pool_to_gpu
    ; T2: verify the tail slot landed (CPU_VA==GPU_VA==PA) before the doorbell.
    movzx eax,byte [stream_retries]
    cmp eax,4
    jae .vf_give
    mov rbx,[fls_last_qmd]
    mov rdi,[pool_cur]
    add rdi,rbx
    sub rdi,qmd_host
    mov eax,[rdi+96]
    cmp eax,[rbx+96]
    jne .vf_bad
    mov eax,[rdi+100]
    cmp eax,[rbx+100]
    jne .vf_bad
    mov eax,[rdi+104]
    cmp eax,[rbx+104]
    jne .vf_bad
.vf_done:
    mov qword [pending],0
    mov byte [pool_open],0
    ; round9: GMMU TLB invalidate after the stream, before the doorbell.
    ; GA102 data-cache invalidation is bitmask-global only (NVC7C0 0x1698
    ; NO_WFI, 0x1011 ALL, 0x298 SKED - all already in every submit pb) and
    ; every QMD carries DW5=0x20000000 SHADER_DATA (per-QMD). The only
    ; range-capable unit is the GMMU TLB; this driver exposes it global
    ; (ALL_VA). Cost: one BAR0 trigger + ack poll (~ms) per flush.
    call gpu_tlb_invalidate
    mov rdi,[pool_cur]
    call submit_and_wait
    jmp .vf_ret
.vf_bad:
    inc byte [stream_retries]
    mov al,0x54
    call bm_emit_ser
    mov al,0x32
    call bm_emit_ser
    mov al,0x20
    call bm_emit_ser
    mov rdx,[pending]
    shl rdx,10
    mov rdi,[pool_cur]
    mov esi,qmd_host
    jmp .vf_lp
.vf_give:
    mov al,0x54
    call bm_emit_ser
    mov al,0x33
    call bm_emit_ser
    mov al,0x20
    call bm_emit_ser
    jmp .vf_done                 ; round18: give-up is a SIGNAL, not a gate:
                                 ; still zero pending/pool_open, TLB-inval,
                                 ; submit. Falling past .vf_done left the
                                 ; chain unsubmitted and pending dirty.
.vf_ret:
%ifdef PROFILE_QMD
    call profile_dump
%endif
.done:
    pop rbx
    ret

; Finalize & upload the pre-baked persistent decode QMD graph once into dec_pool.
; Expects [pending] = dec_tot_cnt and [dec_fwd_cnt] already recorded.
; Linked end-to-end by default (dec_linked = 1); slot (dec_fwd_cnt-1) has REL0_EN=0.
bake_decode_pool:
    ; round16: bake verify gets a fresh counter — the shared global
    ; stream_retries saturating in the dynamic path made every later
    ; bake give up (T3) without a real mismatch.
    mov byte [stream_retries],0
    push rbx
    mov rax,[pending]
    mov [dec_tot_cnt],rax
    mov rbx,[dec_tot_cnt]
    dec rbx
    shl rbx,10
    add rbx,qmd_host
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov qword [rbx+104],0
    ; Upload entire decode graph to BAR-mapped VRAM ONCE!
    mov rdx,[dec_tot_cnt]
    shl rdx,10
    mov rdi,[dec_pool]
    mov esi,qmd_host
.vb_lp:
    call stream_to_gpu
    movzx eax,byte [stream_retries]
    cmp eax,4
    jae .vb_give
    mov rdi,[dec_pool]
    add rdi,rbx
    sub rdi,qmd_host
    mov eax,[rdi+96]
    cmp eax,[rbx+96]
    jne .vb_bad
    mov eax,[rdi+100]
    cmp eax,[rbx+100]
    jne .vb_bad
    mov eax,[rdi+104]
    cmp eax,[rbx+104]
    jne .vb_bad
.vb_done:
    mov qword [pending],0
    mov byte [dec_ready],1
    jmp .vb_ret
.vb_bad:
    inc byte [stream_retries]
    mov al,0x54
    call bm_emit_ser
    mov al,0x32
    call bm_emit_ser
    mov al,0x20
    call bm_emit_ser
    mov rdx,[dec_tot_cnt]
    shl rdx,10
    mov rdi,[dec_pool]
    mov esi,qmd_host
    jmp .vb_lp
.vb_give:
    mov al,0x54
    call bm_emit_ser
    mov al,0x33
    call bm_emit_ser
    mov al,0x20
    call bm_emit_ser
    jmp .vb_done                 ; round18: signal, not gate: finalize too.
.vb_ret:
    mov byte [dec_linked],1
    mov byte [dec_inv_all],1
    pop rbx
    ret

; Execute pre-baked persistent decode graph in ONE BAR0 doorbell ring!
; EDI = run_head (1 = full forward+head+argmax, 0 = forward only).
; round21: finalize & upload the pre-baked BATCHED seq-mode chain into
; batch_pool (fixed VA) once. Same protocol as bake_decode_pool: the tail
; QMD gets REL0 -> ctrl+0x2000, payload patched per step by the caller.
; Capacity guard: 2 MiB = 2048 QMDs; on overflow pending is cleared and
; batch_baked stays 0 -> the caller falls back to the legacy per-step path.
bake_batched_pool:
    mov byte [stream_retries],0
    push rbx
    mov rax,[pending]
    cmp rax,2048
    jae .bk_over
    mov [batch_tot_cnt],rax
    mov rbx,[batch_tot_cnt]
    dec rbx
    shl rbx,10
    add rbx,qmd_host
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov qword [rbx+104],0
    mov rdx,[batch_tot_cnt]
    shl rdx,10
    mov rdi,[dec_pool]
    mov esi,qmd_host
.bklp:
    call stream_to_gpu
    movzx eax,byte [stream_retries]
    cmp eax,4
    jae .bkgive
    mov rdi,[dec_pool]
    add rdi,rbx
    sub rdi,qmd_host
    mov eax,[rdi+96]
    cmp eax,[rbx+96]
    jne .bkbad
    mov eax,[rdi+100]
    cmp eax,[rbx+100]
    jne .bkbad
    mov eax,[rdi+104]
    cmp eax,[rbx+104]
    jne .bkbad
.bkdone:
    mov qword [pending],0
    mov byte [batch_baked],1
    push rbx
    mov rax,[bm_env_ptr]
    cmp qword [rax+384],0
    je .bdw_nodbg
    lea rdi,[k_db2_bdw]
    call sys_write_str
    mov rax,[dec_pool]
    call eng_hex32
    mov rax,[dec_pool]
    mov eax,[rax+128]
    call eng_hex32
    mov rax,[dec_pool]
    mov eax,[rax+1024+60]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.bdw_nodbg:
    pop rbx
    mov byte [dec_long],2
    jmp .bkret
.bkbad:
    inc byte [stream_retries]
    mov rdx,[batch_tot_cnt]
    shl rdx,10
    mov rdi,[dec_pool]
    mov esi,qmd_host
    jmp .bklp
.bkgive:
    jmp .bkdone                    ; signal, not gate: finalize too
.bkret:
    mov byte [dec_inv_all],1
    pop rbx
    ret
.bk_over:
    mov qword [pending],0
    pop rbx
    ret

run_decode_pool:
    push rbx
    push r12
    mov byte [sub_resub],0
    cmp byte [fls_stale],0
    je .nodrain
    mov rdi,[ctrl]
    add rdi,[fls_stale_off]
    mov rsi,[fls_stale_seq]
    call drain_bounded
    mov byte [fls_stale],0
.nodrain:
    mov r12d,edi
    cmp qword [position],1024
    setae al
    cmp al,[dec_long]
    je .geometry_ready
    call build_decode_graph
.geometry_ready:
    inc qword [sequence]
    mov rbx,[dec_fwd_cnt]
    dec rbx
    shl rbx,10
    add rbx,[dec_pool]
    test r12d,r12d
    jz .fwd_only
    ; Full forward + head + argmax
    cmp byte [dec_linked],1
    je .patch_tot_seq
    ; Relink dec_fwd_cnt-1 -> dec_fwd_cnt and disable its release0 (DW25=0!)
    mov dword [rbx+100],0
    mov dword [rbx+44],QMD_DW11_FLAGS
    mov eax,[rbx+QMD_DEP0_CTRL_OFF]
    or eax,QMD_DEP0_LINK
    mov [rbx+QMD_DEP0_CTRL_OFF],eax
    mov byte [dec_linked],1
.patch_tot_seq:
    mov rbx,[dec_tot_cnt]
    dec rbx
    shl rbx,10
    add rbx,[dec_pool]
    mov rax,[sequence]
    mov [rbx+104],rax
    mov [dec_tail_ptr],rbx
    sfence
    mov rdi,[dec_pool]
    call submit_decode_and_wait
    pop r12
    pop rbx
    ret
.fwd_only:
    ; Forward only: unlink dec_fwd_cnt-1 and enable its release0 (DW24..27!)
    cmp byte [dec_linked],0
    je .patch_fwd_seq
    mov eax,[rbx+QMD_DEP0_CTRL_OFF]
    and eax,~QMD_DEP0_LINK
    mov [rbx+QMD_DEP0_CTRL_OFF],eax
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov byte [dec_linked],0
.patch_fwd_seq:
    mov rax,[sequence]
    mov [rbx+104],rax
    mov [dec_tail_ptr],rbx
    sfence
    mov rdi,[dec_pool]
    call submit_decode_and_wait
    pop r12
    pop rbx
    ret

; Bake pending QMDs in qmd_host into static BAR-mapped pool RDI. Returns RAX = QMD count.
bake_static_pool:
    ; round24: verify+retry like bake_decode_pool (first stream to a
    ; fresh pool VA can land corrupt; unverified streams wedge the
    ; channel at the tail QMD -> submit stale forever)
    mov byte [stream_retries],0
    push rbx
    push r12
    mov r12,rdi
    mov rax,[pending]
    mov [bsp_cnt],rax
    mov rbx,rax
    dec rbx
    shl rbx,10
    add rbx,qmd_host
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    mov rcx,[ctrl]
    add rcx,0x2000
    mov [rbx+96],ecx
    shr rcx,32
    or ecx,QMD_REL0_FLAGS_64B
    mov [rbx+100],ecx
    mov qword [rbx+104],0
.bsp_lp:
    mov rdx,[bsp_cnt]
    shl rdx,10
    mov rdi,r12
    mov esi,qmd_host
    call stream_to_gpu
    movzx eax,byte [stream_retries]
    cmp eax,4
    jae .bsp_done
    mov rdi,r12
    add rdi,rbx
    sub rdi,qmd_host
    mov eax,[rdi+96]
    cmp eax,[rbx+96]
    jne .bsp_bad
    mov eax,[rdi+100]
    cmp eax,[rbx+100]
    jne .bsp_bad
    mov eax,[rdi+104]
    cmp eax,[rbx+104]
    jne .bsp_bad
    jmp .bsp_done
.bsp_bad:
    inc byte [stream_retries]
    jmp .bsp_lp
.bsp_done:
    mov rax,[bsp_cnt]
    mov qword [pending],0
    mov byte [dec_inv_all],1
    pop r12
    pop rbx
    ret

; Execute static BAR-mapped pool RDI with QMD count RSI in ONE BAR0 doorbell ring!
run_static_pool:
    push rbx
    mov byte [sub_resub],1
    inc qword [sequence]
    lea rbx,[rsi-1]
    shl rbx,10
    add rbx,rdi
    mov rax,[sequence]
    mov [rbx+104],rax
    mov [dec_tail_ptr],rbx
    sfence
    call submit_decode_and_wait
    pop rbx
    ret

; Fast pushbuffer submit for persistent decode pool (INV_GLOBAL_DATA + INV_SKED)
submit_decode_and_wait:
    push rbx
    mov rbx,rdi
.sdw_build:
    mov rax,[ctrl]
    mov qword [rax+0x2000],0
    mov rdi,[ctrl]
    add rdi,0x1000
    mov eax,[pb_put]
    and eax,7
    shl eax,6
    add rdi,rax
    inc qword [pb_put]
    mov dword [rdi],NVM_HDR(1,NVC7C0_INV_SHADER_CACHES_NO_WFI,1)
    mov eax,NVC7C0_INV_GLOBAL_DATA_VAL
    cmp byte [dec_inv_all],0
    je .inv_ok
    mov byte [dec_inv_all],0
    mov eax,NVC7C0_INV_ALL_CACHES_VAL
.inv_ok:
    mov [rdi+4],eax
    mov dword [rdi+8],NVM_HDR(1,NVC7C0_INVALIDATE_SKED_CACHES,1)
    mov dword [rdi+12],0
    mov dword [rdi+16],NVM_HDR(1,NVC7C0_SEND_PCAS_A,1)
    mov rax,rbx
    shr rax,8
    mov [rdi+20],eax
    mov dword [rdi+24],NVM_HDR(1,NVC7C0_SEND_SIGNALING_PCAS2_B,1)
    mov dword [rdi+28],NVC7C0_PCAS_PREFETCH_SCHEDULE
    sfence
    mov esi,8
    call gpu_submit_compute
    cmp byte [sub_resub],0
    je .sdw_longpoll
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    call poll_cell_short
    test eax,eax
    jnz .sdw_ok
    ; round25: first-fetch-stale resubmit (fix9/10 pattern from
    ; submit_and_wait): seq+1, re-patch tail release, fresh pb slot.
    inc qword [sequence]
    mov rax,[dec_tail_ptr]
    mov rcx,[sequence]
    mov [rax+104],rcx
    sfence
    mov byte [sub_resub],0
    jmp .sdw_build
.sdw_longpoll:
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    push rcx
    xor ecx,ecx
.tw_lp:
    cmp qword [rdi],rsi
    jae .tw_ok
    pause
    inc ecx
    cmp ecx,3000000
    jb .tw_lp
    mov byte [dec_stale],1
    mov [dec_stale_seq],rsi
    cmp byte [dec_dump],0
    jne .tw_ret0
    mov byte [dec_dump],1
    lea rdi,[tmo_buf]
    mov rax,[bm_env_ptr]
    call [rax+ENV_GPU_STATE_DUMP]
    lea rdi,[k_db2_dmp]
    call sys_write_str
    mov eax,[tmo_buf]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[tmo_buf+4]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[tmo_buf+8]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[tmo_buf+16]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[tmo_buf+28]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[tmo_buf+36]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov rax,[ctrl]
    mov eax,[rax+0x2000]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.tw_ret0:
    xor eax,eax
    jmp .tw_done
.sdw_ok:
    mov byte [dec_stale],0
    mov eax,1
    pop rbx
    ret
.tw_ok:
    mov byte [dec_stale],0
    mov eax,1
.tw_done:
    pop rcx
    pop rbx
    ret

%ifdef PROFILE_QMD
section .bss
profile_group: resd 1
profile_ids: resd 4096
profile_count: resq 1
section .text
; REL0 format 4 writes a 32-bit payload and the 64-bit GPU end timestamp.
; Append a marker to carry the normal completion semaphore.
profile_prepare:
%ifdef PROFILE_SINGLE
    cmp dword [profile_ids],k_profile_marker
    jne .skip
%else
    cmp qword [batch],1
    jbe .skip
%endif
    mov [profile_count],rbx
    mov edi,k_profile_marker
    mov esi,1
    call launch
    mov rdx,[ctrl]
    add rdx,0x10000
    mov rdi,qmd_host
    xor ecx,ecx
.stamp:
    mov rax,rdx
    mov [rdi+96],eax
    shr rax,32
    or eax,0x00880000
    mov [rdi+100],eax
    mov eax,[profile_ids+rcx*4]
    mov [rdi+104],eax
    add rdx,16
    add rdi,1024
    inc ecx
    cmp rcx,rbx
    jb .stamp
    inc rbx
.skip:
    ret
profile_dump:
    mov rdx,[profile_count]
    test rdx,rdx
    jz .done
    shl rdx,4
    mov edi,2
    mov rsi,[ctrl]
    add rsi,0x10000
    call sys_write_all
    mov qword [profile_count],0
.done:
    ret
%endif

section .data
win_base: dq 0x400000000   ; round17: VA slot window base
k_tmo_desc: dd 0,4,8,16,20,28,36,40   ; GPGET GPPUT put tok hud_tot hud_busy GRbusy USERD+0x44
