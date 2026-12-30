; ============================================================================
; gpu/ga102_qwen35.inc - Zero-Linux Bare-Metal Qwen3.5 (0.8B / 35B-A3B) Bridge
;
; Included only when assembling with -DQWEN35_ENGINE.
; 1. Pre-ExitBootServices: loads GSP.DAT from ESP + >4 GiB GGUF via UEFI
;    EFI_BLOCK_IO_PROTOCOL (scanning fixed 104 MiB "ASMLGGUF" superblock).
; 2. Post-M2: copies 337 KB qwen35_bm.bin to mapped VA 0x400000 and provides
;    the bare-metal gpu_alloc / gpu_dma_copy / gpu_submit_compute / GOP UI ABI.
; ============================================================================

%define Q35_SUPER_OFF       0x06800000          ; 104 MiB fixed superblock offset in ISO/USB
%define Q35_ARENA_PAGES     8192                ; 32 MiB CPU arena mapped at VA 0x400000
%define Q35_SYSPOOL_PAGES   49152               ; 192 MiB identity-mapped coherent sysmem pool
%define Q35_READ_CHUNK      (2 * 1024 * 1024)   ; 2 MiB BlockIO chunks (safe for real UEFI USB xHCI)

; ----------------------------------------------------------------------------
; load_qwen35_payloads() - called BEFORE ExitBootServices (replaces M0 MODEL.DAT)
; Loads GSP.DAT from FAT ESP, allocates 32 MiB engine arena + 32 MiB sysmem
; pool, and streams arbitrary-size (>4 GiB) GGUF from BlockIO into RAM!
; ----------------------------------------------------------------------------
load_qwen35_payloads:
    ; 1. Load GSP.DAT (manifest entry #1) into payloads[1] using existing load_file
    lea r12,[manifest]
    ; Skip entry #0 (MODEL.DAT)
    lea r12,[r12+16]
.sk0:
    add r12,2
    cmp word [r12-2],0
    jne .sk0
    add r12,7
    and r12,-8
    lea r13,[payloads+16]
    call load_file

    ; Close FAT volume handle
    mov rdi,[volume]
    mov rax,[rdi+16]
    call efi_call
    checked

    ; 2. Allocate 32 MiB engine arena (mapped to VA 0x400000 in build_tables)
    xor edi,edi                         ; AllocateAnyPages
    mov esi,2                           ; EfiLoaderData
    mov edx,Q35_ARENA_PAGES
    lea rcx,[q35_arena_pa]
    boot_call 40
    checked

    ; 3. Allocate 32 MiB identity-mapped coherent sysmem pool (<40-bit PA == GPU VA!)
    xor edi,edi
    mov esi,2
    mov edx,Q35_SYSPOOL_PAGES
    lea rcx,[q35_syspool_pa]
    boot_call 40
    checked

    ; 4. Scan all EFI_BLOCK_IO_PROTOCOL handles for our "ASMLGGUF" superblock at 104 MiB
    mov edi,2                           ; ByProtocol
    lea rsi,[block_io_guid]
    xor edx,edx
    lea rcx,[q35_bio_cnt]
    lea r8,[q35_bio_handles]
    boot_call 312                       ; LocateHandleBuffer
    checked

    xor ebx,ebx
.bio_lp:
    cmp rbx,[q35_bio_cnt]
    jae fail
    mov rax,[q35_bio_handles]
    mov rdi,[rax+rbx*8]
    lea rsi,[block_io_guid]
    lea rdx,[protocol]
    boot_call 152                       ; HandleProtocol
    test rax,rax
    js .bio_next
    mov r12,[protocol]                  ; r12 = EFI_BLOCK_IO_PROTOCOL*
    mov r13,[r12+8]                     ; r13 = EFI_BLOCK_IO_MEDIA*
    cmp byte [r13+5],0                  ; MediaPresent == 0?
    je .bio_next
    cmp byte [r13+6],0                  ; LogicalPartition != 0? (want whole ISO/disk!)
    jne .bio_next
    mov eax,[r13+12]                    ; BlockSize
    test eax,eax
    jz .bio_next
    mov r14d,eax                        ; r14 = BlockSize (e.g. 2048 or 512)
    ; Check total capacity > Q35_SUPER_OFF + 4096
    mov rax,[r13+24]                    ; LastBlock
    inc rax
    mul r14
    mov rcx,Q35_SUPER_OFF + 8192
    cmp rax,rcx
    jb .bio_next

    ; Read 4096 bytes at Q35_SUPER_OFF
    mov rax,Q35_SUPER_OFF
    xor edx,edx
    div r14                             ; rax = LBA
    mov rdi,r12                         ; This
    mov esi,[r13+0]                     ; MediaId
    mov rdx,rax                         ; LBA
    mov ecx,4096                        ; BufferSize
    lea r8,[q35_sb_buf]                 ; Buffer
    mov rax,[r12+24]                    ; ReadBlocks
    call efi_call
    test rax,rax
    js .bio_next

    ; Check magic "ASMLGGUF"
    mov rax,'ASMLGGUF'
    cmp [q35_sb_buf+0],rax
    je .bio_found

.bio_next:
    inc rbx
    jmp .bio_lp

.bio_found:
    mov rax,[q35_sb_buf+8]
    mov [q35_gguf_size],rax
    mov rax,[q35_sb_buf+16]
    mov [q35_gguf_off],rax
    mov rax,[q35_sb_buf+24]
    mov [q35_ple_size],rax
    mov rax,[q35_sb_buf+32]
    mov [q35_ple_off],rax
    mov rax,[q35_sb_buf+40]
    mov [q35_wts2_size],rax
    mov rax,[q35_sb_buf+48]
    mov [q35_wts2_off],rax
    mov rax,[q35_sb_buf+56]
    mov [q35_vis_size],rax
    mov rax,[q35_sb_buf+64]
    mov [q35_vis_off],rax
    mov rax,[q35_sb_buf+72]
    mov [q35_coh_size],rax
    mov rax,[q35_sb_buf+80]
    mov [q35_coh_off],rax
    mov qword [q35_ple_pa],0
    mov qword [q35_wts2_pa],0
    mov qword [q35_vis_pa],0
    mov qword [q35_coh_pa],0

    say k_q35_loading
    mov rax,[q35_gguf_size]
    shr rax,20
    call print_dec
    say k_q35_mib

    ; Allocate (gguf_size + 65535) >> 12 pages of contiguous UEFI RAM
    mov rdx,[q35_gguf_size]
    add rdx,65535
    shr rdx,12
    xor edi,edi
    mov esi,2
    lea rcx,[q35_gguf_pa]
    boot_call 40
    checked

    ; Stream primary GGUF shard in 16 MiB chunks via BlockIo->ReadBlocks!
    mov r15,[q35_gguf_pa]
    mov rbx,[q35_gguf_size]
    mov rdx,[q35_gguf_off]
    call .stream_bio_region
    call nl
    ; Verify GGUF v3 magic ("GGUF")
    mov rax,[q35_gguf_pa]
    cmp dword [rax],0x46554747
    jne fail
    say k_q35_loaded
    call q35_gguf_name_to_http          ; GET /v1/models names this file, GPU or not

    ; Optional secondary PLE N-gram GGUF shard (Qwen4-35B-A3B 11 GiB RAM table!)
    cmp qword [q35_ple_size],0
    je .bio_all_done
    say k_q35_ple_load
    mov rax,[q35_ple_size]
    shr rax,20
    call print_dec
    say k_q35_mib

    mov rdx,[q35_ple_size]
    add rdx,65535
    shr rdx,12
    xor edi,edi
    mov esi,2
    lea rcx,[q35_ple_pa]
    boot_call 40
    checked

    mov r15,[q35_ple_pa]
    mov rbx,[q35_ple_size]
    mov rdx,[q35_ple_off]
    call .stream_bio_region
    call nl
    mov rax,[q35_ple_pa]
    cmp dword [rax],0x46554747
    jne fail
    say k_q35_ple_ok
.bio_all_done:
    ; Optional third superblock blob (gpu-mux weights2 for ctx1 models):
    ; loaded via the same proven GGUF streaming path, passed at env+240.
    cmp qword [q35_wts2_size],0
    je .wts2_done
    mov rdx,[q35_wts2_size]
    add rdx,65535
    shr rdx,12
    xor edi,edi
    mov esi,2
    lea rcx,[q35_wts2_pa]
    boot_call 40
    checked
    mov r15,[q35_wts2_pa]
    mov rbx,[q35_wts2_size]
    mov rdx,[q35_wts2_off]
    call .stream_bio_region
    call nl
    mov rax,[q35_wts2_pa]
    cmp dword [rax],0x46554747
    jne fail
.wts2_done:
    ; Optional fourth superblock blob (vision tower GGUF), env+256.
    cmp qword [q35_vis_size],0
    je .vis_done
    mov rdx,[q35_vis_size]
    add rdx,65535
    shr rdx,12
    xor edi,edi
    mov esi,2
    lea rcx,[q35_vis_pa]
    boot_call 40
    checked
    mov r15,[q35_vis_pa]
    mov rbx,[q35_vis_size]
    mov rdx,[q35_vis_off]
    call .stream_bio_region
    call nl
    mov rax,[q35_vis_pa]
    ; vis slot is a generic blob (vision GGUF or WAV test blob): no magic check here,
    ; consumers validate their own format (engine GGUF parser / RIFF walk).
.vis_done:
    ; Optional fifth superblock slot (Cohere co-residence): env+384 wcache gate + env+400/+408.
    ; Old ISOs carry zeros here -> size 0 -> skipped (retrocompatible).
    cmp qword [q35_coh_size],0
    je .coh_done
    mov rdx,[q35_coh_size]
    add rdx,65535
    shr rdx,12
    xor edi,edi
    mov esi,2
    lea rcx,[q35_coh_pa]
    boot_call 40
    checked
    mov r15,[q35_coh_pa]
    mov rbx,[q35_coh_size]
    mov rdx,[q35_coh_off]
    call .stream_bio_region
    call nl
    mov rax,[q35_coh_pa]
    cmp dword [rax],0x46554747
    jne fail
.coh_done:
    ret

; Stream RBX bytes from ISO byte offset RDX -> RAM R15 using BlockIO R12/R13/R14.
.stream_bio_region:
    push rbp
    mov rbp,rbx                         ; total bytes for progress
    mov rax,rdx
    xor edx,edx
    div r14                             ; rax = cur LBA
    mov [q35_cur_lba],rax
    mov qword [q35_done_mb],0
.rd_lp:
    test rbx,rbx
    jz .rd_done
    mov rcx,Q35_READ_CHUNK
    cmp rbx,rcx
    cmovb rcx,rbx
    mov [q35_chunk_act],rcx
    lea rax,[rcx+r14-1]
    xor edx,edx
    div r14
    mov [q35_chunk_blks],rax
    mov rcx,rax
    imul rcx,r14

    mov rdi,r12
    mov esi,[r13+0]
    mov rdx,[q35_cur_lba]
    mov r8,r15
    mov rax,[r12+24]
    call efi_call
    checked

    mov rax,[q35_chunk_blks]
    add [q35_cur_lba],rax
    mov rax,[q35_chunk_act]
    add r15,rax
    sub rbx,rax

    mov rax,rbp
    sub rax,rbx
    shr rax,20
    mov rcx,rax
    sub rcx,[q35_done_mb]
    cmp rcx,256
    jb .rd_lp
    mov [q35_done_mb],rax
    mov al,'.'
    call emit
    jmp .rd_lp
.rd_done:
    pop rbp
    ret

; ----------------------------------------------------------------------------
; bm_blob_read(rdi=blob_id, rsi=offset_in_blob, rdx=dst_ram, rcx=len) -> rax
;   0 = ok, 1 = error. IDs: 0 primary, 1 PLE, 2 wts2, 3 vision.
;   Reads from the ISO via BlockIO (handles captured at superblock scan;
;   this loader never calls ExitBootServices). Preserves callee-saved.
;   Head/tail partial blocks go through q35_bio_bounce; bulk is direct.
; ----------------------------------------------------------------------------


; ----------------------------------------------------------------------------
; bm_gpu_alloc(rdi=size, rsi=flags) -> rax=gpu_va (0 on failure)
;   flags & 2 (GPU_ALLOC_CPU): identity-mapped coherent sysmem (<40-bit VA==PA)
;   else:                      sub-2 MiB bump allocator backed by 2 MiB GDDR6X!
; ----------------------------------------------------------------------------
bm_gpu_alloc:
    push rbx
    push r12
    push r13
    push r14
    test esi,2
    jnz .alloc_sys

    ; Pure GDDR6X VRAM bump allocation (256-byte aligned, backed by 2 MiB huge pages)
    lea r12,[rdi+255]
    and r12,-256
    test r12,r12
    jnz .vsz_ok
    mov r12d,256
.vsz_ok:
    mov rbx,[bm_vram_va_cur]
    lea r13,[rbx+r12]                   ; new_cur
    cmp r13,[bm_vram_va_mapped]
    jbe .vram_ok

    ; Need to map additional 2 MiB GDDR6X pages
    mov rax,r13
    sub rax,[bm_vram_va_mapped]
    add rax,0x1fffff
    shr rax,21                          ; n2m pages
    mov r14,rax
    shl rax,21
    mov rcx,[m2_vram_cur]
    add rcx,rax
    cmp rcx,[m2_vram_limit]
    ja .oom

    mov rdi,[bm_vram_va_mapped]
    mov rsi,[m2_vram_cur]
    mov rdx,r14
    xor ecx,ecx                         ; aperture=0 (GDDR6X VIDMEM)
    xor r8d,r8d                         ; vol=0 (GPU L2 cacheable!)
    call m2_map_pages_2m
    test eax,eax
    jz .oom
    shl r14,21
    add [bm_vram_va_mapped],r14
    add [m2_vram_cur],r14
    call m2_tlb_invalidate

.vram_ok:
    mov [bm_vram_va_cur],r13
    mov rax,rbx
    jmp .out

.alloc_sys:
    ; Coherent sysmem pool (CPU_VA == GPU_VA == PA, <40-bit!)
    lea r12,[rdi+4095]
    and r12,-4096
    test r12,r12
    jnz .ssz_ok
    mov r12d,4096
.ssz_ok:
    mov rbx,[bm_sys_cur]
    lea r13,[rbx+r12]
    cmp r13,[bm_sys_end]
    ja .oom

    ; Zero newly allocated sysmem
    mov rdi,rbx
    mov rcx,r12
    shr rcx,3
    xor eax,eax
    rep stosq
    sfence

    ; Map identity GPU_VA == PA in Ampere GMMU v2 (aperture=2 COH_SYS, vol=1)
    mov rdi,rbx
    mov rsi,rbx
    mov rdx,r12
    shr rdx,12
    mov ecx,2
    mov r8d,1
    call m2_map_pages_4k
    test eax,eax
    jz .oom
    call m2_tlb_invalidate

    mov [bm_sys_cur],r13
    mov rax,rbx
    jmp .out

.oom:
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; ga102_run_qwen35() -> copies 337 KB qwen35_bm.bin to mapped VA 0x400000,
;                       initializes bm_env, and launches Qwen3.5 bare-metal!
; ----------------------------------------------------------------------------
; q35_dump_gpu_state(rdi=cpu buf >=44B): channel-side state for one-shot timeout triage.
; buf[0]=GPGET [4]=GPPUT [8]=comp_put [16]=tok [20]=hud_wait_tot [28]=hud_wait_busy
; [36]=GR busy dword (0x400700) [40]=USERD+0x44. Clobbers rax/rcx/rsi only.
q35_dump_gpu_state:
    lea rsi,[m2_userd_comp]
    mov eax,[rsi+M2_USERD_GPGET]
    mov [rdi],eax
    mov eax,[rsi+M2_USERD_GPPUT]
    mov [rdi+4],eax
    mov eax,[rsi+0x44]
    mov [rdi+40],eax
    mov rax,[m2_comp_put]
    mov [rdi+8],rax
    mov eax,[m2_tok_comp]
    mov [rdi+16],eax
    mov rax,[hud_wait_tot]
    mov [rdi+20],rax
    mov rax,[hud_wait_busy]
    mov [rdi+28],rax
    mov rcx,[gpu_bar0]
    xor eax,eax
    test rcx,rcx
    jz .q35ds_nobusy
    mov eax,[rcx+0x400700]
.q35ds_nobusy:
    mov [rdi+36],eax
    ret

ga102_run_qwen35:
    push rbx
    push r12
    push r13

    ; Initialize sysmem & VRAM allocators
    mov rax,[q35_syspool_pa]
    mov [bm_sys_cur],rax
    add rax,Q35_SYSPOOL_PAGES * 4096
    mov [bm_sys_end],rax

    mov rax,0x0000002100000000
    mov [bm_vram_va_cur],rax
    mov [bm_vram_va_mapped],rax

    ; Zero 32 MiB mapped engine arena at VA 0x400000..0x2400000
    mov edi,0x400000
    mov ecx,(Q35_ARENA_PAGES * 4096) / 8
    xor eax,eax
    rep stosq

    ; Copy embedded qwen35_bm.bin straight to VA 0x400000
    mov edi,0x400000
    lea rsi,[q35_engine_bin]
    mov ecx,Q35_ENGINE_BIN_SIZE
    rep movsb
    sfence

    ; Zero shared HUD metrics, llm_ops_table, and llm_info_cur
    lea rdi,[q35_hud_metrics]
    xor eax,eax
    mov ecx,128/8
    rep stosq
    lea rdi,[llm_ops_table]
    mov ecx,10
    rep stosq
    lea rdi,[llm_info_cur]
    mov ecx,128/8
    rep stosq

    ; Populate bm_env struct
    lea rbx,[q35_env]
    mov qword [rbx+384],0               ; db2 diag markers (opt-in temp=1 builds)
    mov qword [rbx+392],0
    lea rax,[q35_dump_gpu_state]
    mov [rbx+304],rax                   ; ENV_GPU_STATE_DUMP: channel-state dump for timeout triage
    lea rax,[m2_tlb_invalidate]
    mov [rbx+312],rax                   ; ENV_TLB_INVALIDATE: GMMU TLB global invalidate (round9)
    lea rax,[m2_map_pages_4k]
    mov [rbx+320],rax                   ; ENV_GPU_MAP_4K: GMMU 4K-page map (round15 VA rotation)
    lea rax,[map_pages]
    mov [rbx+328],rax                   ; ENV_CPU_MAP_PAGES: CPU page-table map (round15 VA rotation)
    lea rax,[gmmu_walk_ctx]
    mov [rbx+336],rax                   ; ENV_GMMU_WALK: resolve VA -> {PA,aperture,bytes} (round19 proof)
    mov qword [rbx+352],0               ; ENV_NESTED_BYTE: nested-context flag, T1 field 47
    mov qword [rbx+400],0
    mov qword [rbx+408],0
    ; dedicated audio contract block +432..+504 (see state.inc)
    mov qword [rbx+432],0
    mov qword [rbx+440],0
    mov qword [rbx+448],0
    mov qword [rbx+456],0
    mov qword [rbx+464],0
    mov qword [rbx+472],0
    mov qword [rbx+480],0
    mov qword [rbx+488],0
    mov qword [rbx+496],0
    mov qword [rbx+504],0
    cmp qword [q35_coh_size],0
    je .coh_absent
    mov rax,[q35_coh_pa]
    mov [rbx+400],rax
    mov rax,[q35_coh_size]
    mov [rbx+408],rax
.coh_absent:
    mov rax,[q35_gguf_pa]
    mov [rbx+0],rax
    mov rax,[q35_gguf_size]
    mov [rbx+8],rax
    lea rax,[bm_gpu_alloc]
    mov [rbx+16],rax
    lea rax,[m2_dma_copy]
    mov [rbx+24],rax
    lea rax,[m2_submit_comp]
    mov [rbx+32],rax
    lea rax,[m2_wait_u64]
    mov [rbx+40],rax
    lea rax,[m2_fill_qmd_base]
    mov [rbx+48],rax
    lea rax,[emit]
    mov [rbx+56],rax
    lea rax,[emit_serial_only]
    mov [rbx+64],rax
    lea rax,[ui_enter_chat_hdr]
    mov [rbx+72],rax
    lea rax,[read_line_dual]
    mov [rbx+80],rax
    lea rax,[ui_set_fg]
    mov [rbx+88],rax
    lea rax,[reboot]
    mov [rbx+96],rax
    lea rax,[poweroff]
    mov [rbx+104],rax
    movzx eax,word [timer_port]
    mov [rbx+112],rax
    lea rax,[tui_draw_chrome]
    mov [rbx+120],rax
    lea rax,[tui_clear_chat]
    mov [rbx+128],rax
    lea rax,[tui_hud_refresh]
    mov [rbx+136],rax
    lea rax,[q35_hud_metrics]
    mov [rbx+144],rax
    mov rax,[m2_vram_limit]
    sub rax,[m2_vram_cur]
    mov [rbx+152],rax                   ; ENV_VRAM_FREE: exact usable GDDR6X bytes!
    lea rax,[net_poll]
    mov [rbx+160],rax                   ; ENV_NET_POLL
    lea rax,[http_register_engine]
    mov [rbx+168],rax                   ; ENV_NET_REGISTER
    lea rax,[net_print_status]
    mov [rbx+176],rax                   ; ENV_NET_INFO
    lea rax,[net_poll_rx_only]
    mov [rbx+184],rax                   ; ENV_NET_POLL_RX
    lea rax,[net_arp_announce]
    mov [rbx+192],rax                   ; ENV_NET_ANNOUNCE
    lea rax,[net_stack_init]
    mov [rbx+200],rax                   ; ENV_NET_INIT
    lea rax,[llm_ops_table]
    mov [rbx+208],rax                   ; ENV_LLM_OPS
    lea rax,[os_main_run]
    mov [rbx+216],rax                   ; ENV_OS_RUN
    mov rax,[q35_ple_pa]
    mov [rbx+224],rax                   ; ENV_PLE_BASE (0 if no PLE shard)
    mov rax,[q35_ple_size]
    mov [rbx+232],rax                   ; ENV_PLE_SIZE
    mov rax,[q35_wts2_pa]
    mov [rbx+240],rax                   ; ENV_WTS2_BASE (gpu-mux ctx1 weights)
    mov rax,[q35_wts2_size]
    mov [rbx+248],rax                   ; ENV_WTS2_SIZE
    mov rax,[q35_vis_pa]
    mov [rbx+256],rax                   ; ENV_VIS_BASE (0 if no vision shard)
    mov rax,[q35_vis_size]
    mov [rbx+264],rax                   ; ENV_VIS_SIZE
    cmp qword [q35_wts2_size],0
    je .wts2_absent
    mov byte [g_wts2_present],1
.wts2_absent:

    ; Jump into Qwen3.5 bare-metal engine at VA 0x400000!
    mov rdi,rbx
    mov eax,0x400000
    call rax

    ; Unregister HTTP inference callback & restore the log font
    mov qword [http_gen_fn],0
    mov byte [tui_active],0
    mov byte [font_scale],0
    mov dword [scroll_top],0
    mov dword [background],0x000a0f18
    mov dword [foreground],0x00ffffff
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; q35_gguf_name_to_http: read general.name from the GGUF in RAM and hand a
; printable copy to http_set_model_name, so GET /v1/models (and the "model"
; field of completions) names the loaded file even when no engine is running.
; Every read is bounded by q35_gguf_size; a malformed or unusual header (nested
; arrays, unknown types) just leaves the existing fallback in place.
; '"' and '\' become '_' because the name is emitted inside a JSON string.
; Clobbers nothing.
; ============================================================================
q35_gguf_name_to_http:
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    mov rsi,[q35_gguf_pa]
    mov r11,[q35_gguf_size]
    cmp r11,24
    jb .out
    add r11,rsi                         ; r11 = end of file in RAM
    jc .out
    cmp dword [rsi],0x46554747          ; "GGUF"
    jne .out
    mov r9,[rsi+16]                     ; metadata KV count
    lea rdi,[rsi+24]
.kv:
    test r9,r9
    jz .out
    dec r9
    lea rax,[rdi+8]                     ; key: u64 length + bytes
    cmp rax,r11
    ja .out
    mov rcx,[rdi]
    mov rdx,r11
    sub rdx,rax
    cmp rcx,rdx
    ja .out
    mov r8,rax                          ; key bytes
    lea rdi,[rax+rcx]
    lea rax,[rdi+4]                     ; value type: u32
    cmp rax,r11
    ja .out
    mov ebx,[rdi]
    mov rdi,rax
    cmp rcx,12
    jne .skip
    cmp ebx,8                           ; GGUF_TYPE_STRING
    jne .skip
    mov rax,'general.'
    cmp [r8],rax
    jne .skip
    cmp dword [r8+8],'name'
    jne .skip
    lea rax,[rdi+8]                     ; string value: u64 length + bytes
    cmp rax,r11
    ja .out
    mov rcx,[rdi]
    mov rdx,r11
    sub rdx,rax
    cmp rcx,rdx
    ja .out
    cmp rcx,Q35_MODEL_NAME_MAX
    jbe .len_ok
    mov ecx,Q35_MODEL_NAME_MAX
.len_ok:
    mov rsi,rax
    lea rdi,[q35_model_name]
    xor edx,edx
.cp:
    cmp rdx,rcx
    jae .cp_end
    mov al,[rsi+rdx]
    cmp al,32
    jb .cp_end
    cmp al,126
    ja .cp_end
    cmp al,'"'
    je .cp_sub
    cmp al,'\'
    jne .cp_put
.cp_sub:
    mov al,'_'
.cp_put:
    mov [rdi+rdx],al
    inc rdx
    jmp .cp
.cp_end:
    mov byte [rdi+rdx],0
    test rdx,rdx
    jz .out
    call http_set_model_name            ; rdi = q35_model_name
    jmp .out
.skip:
    mov eax,ebx
    call q35_gguf_skip_value
    jnc .kv
.out:
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

; rdi = value, eax = GGUF type, r11 = end -> rdi past the value, CF=1 if it
; runs past r11 or is not skippable (nested array, unknown type).
; Clobbers rax, rcx, rdx, r8, r10.
q35_gguf_skip_value:
    cmp eax,8
    je .str
    cmp eax,9
    je .arr
    call q35_gguf_scalar_size
    test ecx,ecx
    jz .bad
    lea rax,[rdi+rcx]
    cmp rax,r11
    ja .bad
    mov rdi,rax
    clc
    ret
.str:
    lea rax,[rdi+8]
    cmp rax,r11
    ja .bad
    mov rcx,[rdi]
    mov rdx,r11
    sub rdx,rax
    cmp rcx,rdx
    ja .bad
    lea rdi,[rax+rcx]
    clc
    ret
.arr:
    lea rax,[rdi+12]                    ; u32 element type + u64 count
    cmp rax,r11
    ja .bad
    mov r10d,[rdi]
    mov r8,[rdi+4]
    mov rdi,rax
    cmp r10d,8
    je .arr_str
    mov eax,r10d
    call q35_gguf_scalar_size
    test ecx,ecx
    jz .bad
    mov rax,r11
    sub rax,rdi
    xor edx,edx
    div rcx                             ; rax = elements that still fit
    cmp r8,rax
    ja .bad
    imul r8,rcx
    add rdi,r8
    clc
    ret
.arr_str:
    test r8,r8
    jz .arr_done
    lea rax,[rdi+8]
    cmp rax,r11
    ja .bad
    mov rcx,[rdi]
    mov rdx,r11
    sub rdx,rax
    cmp rcx,rdx
    ja .bad
    lea rdi,[rax+rcx]
    dec r8
    jmp .arr_str
.arr_done:
    clc
    ret
.bad:
    stc
    ret

; eax = GGUF scalar type -> ecx = byte size, 0 if not a scalar.
q35_gguf_scalar_size:
    xor ecx,ecx
    cmp eax,12
    ja .done
    mov ecx,eax
    push rdx
    lea rdx,[rel q35_gguf_tsize]        ; [table+rcx] would be a disp32 absolute: wrong above 4 GiB
    movzx ecx,byte [rdx+rcx]
    pop rdx
.done:
    ret
