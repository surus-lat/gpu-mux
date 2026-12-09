; ============================================================================
; os/gpumux_main.inc - gpu-mux Ring-0 OS init for GPUMUX_OS diskless mode.
; Called from loader entry (after ExitBootServices, before gpu_probe) when
; built with -DGPUMUX_OS: no MODEL.DAT/ASMLGGUF BlockIO scan at boot, the
; 64 MiB q35_syspool DMA staging pool is left for the M2 streaming loader,
; and slot weights arrive at runtime via the authenticated control plane.
; ============================================================================

gpumux_os_init:
    push rbx
    ; Tagged 2 MiB GDDR6X page allocator + 8 endpoint slots (24 GiB window
    ; accounting until M4 physical VRAM sizing replaces the default).
    mov edi,12288
    call slot_table_init
    ; Delegate per-page mapping to GMMU v2 once M2 brings the arena up.
    ; mux_fb_base stays 0 in accounting mode; the allocator only calls the
    ; mapper when mux_gmmu_ctx describes a live arena (capacity != 0), and
    ; the M4 bring-up must publish the real FB base here before first PUT.
    lea rax,[gmmu_map]
    mov [mux_map_fn],rax
    lea rax,[m2_gmmu_ctx]
    mov [mux_gmmu_ctx],rax
    mov qword [mux_fb_base],0
    ; RAM-FS app registry (tiny-C starter app + lang=asm uasm slots) so
    ; agent tool uasm_mount hot-reloads work from the first boot minute.
    call gpumux_arena_init
    call app_fs_init
    say k_gpumux_banner
    pop rbx
    ret

k_gpumux_nofw: db `GPUMUX: GA102 present, GSP bring-up done, engine launch skipped in GPUMUX_OS (no model)\r\n`,0
; ----------------------------------------------------------------------------
; gpumux_load_gsp() - pre-ExitBootServices: load GSP.DAT from the boot
; volume ESP root into payloads[1] and parse its ELF sections via
; fw_sections (same contract as load_file's ELF path in loader.asm).
; Fails hard (jmp fail) if the file is missing: firmware bring-up needs it.
; ----------------------------------------------------------------------------
gpumux_load_gsp:
    mov rdi,[volume]
    lea rsi,[file_handle]
    lea rdx,[k_gsp_name]
    mov ecx,1
    xor r8d,r8d
    mov rax,[rdi+8]
    call efi_call
    test rax,rax
    js .fail
    mov qword [io_len],512
    mov rdi,[file_handle]
    lea rsi,[file_info_guid]
    lea rdx,[io_len]
    lea rcx,[file_info]
    mov rax,[rdi+64]
    call efi_call
    test rax,rax
    js .fail
    mov r14,[file_info+8]
    test r14,r14
    jz .fail
    mov rdx,r14
    add rdx,4095
    jc .fail
    shr rdx,12
    xor edi,edi
    mov esi,2
    lea rcx,[payloads+16]
    boot_call 40
    checked
    mov [payloads+24],r14
    mov r15,[payloads+16]
    add r14,r15
    jc .fail
.read:
    mov rcx,r14
    sub rcx,r15
    jz .read_done
    mov eax,1048576
    cmp rcx,rax
    cmova rcx,rax
    mov [io_len],rcx
    mov [requested],rcx
    mov rdi,[file_handle]
    lea rsi,[io_len]
    mov rdx,r15
    mov rax,[rdi+32]
    call efi_call
    checked
    mov rax,[io_len]
    test rax,rax
    jz .fail
    cmp rax,[requested]
    ja .fail
    add r15,rax
    jmp .read
.read_done:
    mov rdi,[file_handle]
    mov rax,[rdi+16]
    call efi_call
    checked
    mov rdi,[payloads+16]
    mov rsi,[payloads+24]
    lea rdx,[fw_ranges]
    call fw_sections
    test eax,eax
    jz .fail
    say k_gpumux_gspok
    field k_bytes,[payloads+24]
    call nl
    ret
.fail:
    jmp fail

; ----------------------------------------------------------------------------
; gpumux_publish_fb() - post-gpu_probe: publish the real FB aperture base
; (BAR1) so the slot mux mapper translates into actual GDDR6X.
; ----------------------------------------------------------------------------
gpumux_publish_fb:
    mov rax,[gpu_bar1]
    test rax,rax
    jz .done
    mov [mux_fb_base],rax
    say k_gpumux_fb
    field k_bytes,[mux_fb_base]
    call nl
.done:
    ret

k_gsp_name: dw __utf16__(`GSP.DAT`),0
k_gpumux_gspok: db `GPUMUX: GSP.DAT loaded`,0
k_gpumux_fb: db `GPUMUX: mux_fb_base=`,0
k_gpumux_banner: db `GPUMUX: Ring-0 slot mux + self-evolving OS ready\r\n`,0

; ----------------------------------------------------------------------------
; gpumux_arena_init() - continuous-batching KV arena in GDDR6X (SYSTEM owner)
; + host-side scheduler metadata in bm_arena_mem. Stride 49152 B/token is
; the Qwen3.5-0.8B FP16 KV size (24 layers x 2 KV heads x 256 dim x 2 x 2B);
; recompute when the served geometry changes. Failure leaves the arena
; NULL and the HTTP layer falls back to the legacy single-sequence path.
; ----------------------------------------------------------------------------
gpumux_arena_init:
    push rbx
    mov edi,805306368
    xor esi,esi
    mov edx,OWNER_SYSTEM
    call gmmu_mux_alloc_tagged
    test rax,rax
    jz .done
    mov [bm_kv_base],rax
    mov rbx,rax
    mov edi,1024
    mov esi,8
    mov edx,8192
    mov ecx,49152
    mov r8d,8192
    lea r9,[bm_arena_mem]
    mov r10,rbx
    call sb_create
    test rax,rax
    jz .done
    mov [bm_arena_ptr],rax
.done:
    pop rbx
    ret
