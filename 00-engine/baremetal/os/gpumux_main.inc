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
    call app_fs_init
    say k_gpumux_banner
    pop rbx
    ret

k_gpumux_nofw: db `GPUMUX: GA102 present, firmware bring-up skipped in diskless mode (no GSP.DAT)\r\n`,0
k_gpumux_banner: db `GPUMUX: Ring-0 slot mux + self-evolving OS ready (diskless, no MODEL.DAT)\r\n`,0
