; ============================================================================
; hal/slot_mux.inc - gpu-mux M1: tagged 2 MiB GDDR6X page allocator + slots.
; Pure x86-64 NASM, PIC-safe (default rel). No libc, no Linux syscalls.
; State lives in state.inc BSS: vram_page_bitmap, vram_page_owner,
; slot_vram_used_pg, slot_vram_quota_pg, slot_va_off, endpoint_slots[].
; GMMU mapping is delegated to mux_map_fn (gmmu_map on real hardware) when
; mux_gmmu_ctx points at an initialized arena; otherwise accounting only,
; which is how the native ELF64 harnesses exercise this file.
; ============================================================================

%define MAX_SLOTS            8
%define MAX_2MB_PAGES        32768
%define MUX_PAGE_BYTES       2097152
%define MUX_PAGE_SHIFT       21
%define OWNER_FREE           0x00
%define OWNER_SYSTEM         0xFE
%define OWNER_RESERVED       0xFF
%define SLOT_VA_BASE         0x100000000000
%define SLOT_VA_WINDOW       0x1000000000
%define SYS_VA_BASE          0x080000000000

; slot_ctx_t offsets (320 bytes per slot, endpoint_slots[slot])
%define SLOT_CTX_SZ          320
%define SLOT_ID              0x00
%define SLOT_STATE           0x04
%define SLOT_ENDPOINT        0x08
%define SLOT_MODEL           0x48
%define SLOT_FAMILY          0xC8
%define SLOT_QUOTA_BYTES     0xE8
%define SLOT_USED_BYTES      0xF0
%define SLOT_WEIGHTS_VA      0xF8
%define SLOT_KV_VA           0x100
%define SLOT_SCRATCH_VA      0x108
%define SLOT_CBUF0           0x110
%define SLOT_CTX_POS         0x118
%define SLOT_CTX_MAX         0x120
%define SLOT_OPS_PTR         0x128
%define SLOT_QUEUE_HEAD      0x130

%define SLOT_ST_FREE         0
%define SLOT_ST_ALLOCATED    1
%define SLOT_ST_LOADING      2
%define SLOT_ST_READY        3
%define SLOT_ST_ERROR        4

; slot_load_weights result codes (eax): 1 ok, 0 bad magic,
; -1 slot not ALLOCATED, -2 empty or over quota, -3 sha mismatch/format,
; -4 tagged allocation failed.
; slot_alloc result codes (rax): slot_id >= 0, -1 no free slot,
; -2 insufficient free 2 MiB pages, -3 bad quota/args, -4 duplicate endpoint.

%include "hal/sha256.inc"

; ---------------------------------------------------------------------------
; mux_zlen(rdi=zstr) -> rax = length, capped at 255
; ---------------------------------------------------------------------------
mux_zlen:
    xor eax,eax
.lp:
    cmp eax,255
    jae .done
    cmp byte [rdi+rax],0
    je .done
    inc eax
    jmp .lp
.done:
    ret

; ---------------------------------------------------------------------------
; mux_slice_eq(rdi=ptr, esi=len, rdx=zstr) -> eax = 1/0
; ---------------------------------------------------------------------------
mux_slice_eq:
    push rdi
    push rdx
    xor ecx,ecx
.lp:
    mov al,[rdx+rcx]
    test al,al
    jz .end_z
    cmp ecx,esi
    jae .no
    cmp [rdi+rcx],al
    jne .no
    inc ecx
    jmp .lp
.end_z:
    cmp ecx,esi
    jne .no
    mov eax,1
    pop rdx
    pop rdi
    ret
.no:
    xor eax,eax
    pop rdx
    pop rdi
    ret

; ---------------------------------------------------------------------------
; mux_zstr_eq(rdi=zstr_a, rsi=zstr_b) -> eax = 1/0
; ---------------------------------------------------------------------------
mux_zstr_eq:
    xor ecx,ecx
.lp:
    mov al,[rdi+rcx]
    mov dl,[rsi+rcx]
    cmp al,dl
    jne .no
    test al,al
    jz .yes
    inc ecx
    cmp ecx,255
    jb .lp
.no:
    xor eax,eax
    ret
.yes:
    mov eax,1
    ret

; ---------------------------------------------------------------------------
; mux_copy_zstr(rdi=dst, rsi=src_zstr, edx=cap) - bounded copy incl NUL
; mux_copy_slice(rdi=dst, rsi=src, edx=len, ecx=cap)
; ---------------------------------------------------------------------------
mux_copy_zstr:
    push rbx
    xor ebx,ebx
    test edx,edx
    jz .done
.lp:
    cmp ebx,edx
    jae .term
    mov al,[rsi+rbx]
    mov [rdi+rbx],al
    test al,al
    jz .done
    inc ebx
    jmp .lp
.term:
    mov byte [rdi+rdx-1],0
.done:
    pop rbx
    ret

mux_copy_slice:
    push rdi
    push rsi
    push rcx
    test ecx,ecx
    jz .done
    dec ecx
    cmp edx,ecx
    cmova edx,ecx
    xor ecx,ecx
.lp:
    cmp rcx,rdx
    jae .term
    mov al,[rsi+rcx]
    mov [rdi+rcx],al
    inc rcx
    jmp .lp
.term:
    mov byte [rdi+rdx],0
.done:
    pop rcx
    pop rsi
    pop rdi
    ret

; ---------------------------------------------------------------------------
; slot_ctx_ptr(edi=slot) -> rax = ctx ptr or 0
; slot_sync_used_bytes(edi=slot): ctx.vram_used_bytes = used_pg << 21
; ---------------------------------------------------------------------------
slot_ctx_ptr:
    cmp edi,MAX_SLOTS
    jae .none
    mov eax,edi
    imul rax,rax,SLOT_CTX_SZ
    lea rcx,[rel endpoint_slots]
    add rax,rcx
    ret
.none:
    xor eax,eax
    ret

slot_sync_used_bytes:
    push rbx
    mov ebx,edi
    mov edi,ebx
    call slot_ctx_ptr
    test rax,rax
    jz .done
    lea rcx,[rel slot_vram_used_pg]
    mov edx,[rcx+rbx*4]
    shl rdx,MUX_PAGE_SHIFT
    mov [rax+SLOT_USED_BYTES],rdx
.done:
    pop rbx
    ret

; ---------------------------------------------------------------------------
; slot_table_init(rdi=total_pages) - zeroes all mux state, marks slots FREE.
; total_pages 0 -> 12288 (24 GiB). Clamped to MAX_2MB_PAGES.
; ---------------------------------------------------------------------------
slot_table_init:
    push rbx
    push r12
    mov rbx,rdi
    test rbx,rbx
    jnz .have
    mov ebx,12288
.have:
    cmp rbx,MAX_2MB_PAGES
    jbe .store
    mov ebx,MAX_2MB_PAGES
.store:
    mov [rel mux_total_pages],rbx
    lea rdi,[rel vram_page_bitmap]
    xor eax,eax
    mov ecx,512
    rep stosq
    lea rdi,[rel vram_page_owner]
    xor eax,eax
    mov ecx,MAX_2MB_PAGES
    rep stosb
    lea rdi,[rel slot_vram_used_pg]
    xor eax,eax
    mov ecx,16
    rep stosd
    lea rdi,[rel slot_va_off]
    xor eax,eax
    mov ecx,8
    rep stosq
    lea rdi,[rel endpoint_slots]
    xor eax,eax
    mov ecx,(MAX_SLOTS * SLOT_CTX_SZ) / 8
    rep stosq
    mov qword [rel mux_sys_va_off],0
    mov dword [rel mux_route_published_slot],-1
    xor r12d,r12d
.lp:
    cmp r12d,MAX_SLOTS
    jae .done
    mov edi,r12d
    call slot_ctx_ptr
    mov [rax+SLOT_ID],r12d
    mov dword [rax+SLOT_STATE],SLOT_ST_FREE
    inc r12d
    jmp .lp
.done:
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; mux_count_owner(esi=tag) -> rax = pages with owner == tag
; mux_free_pages() -> rax = pages with owner == FREE
; mux_system_pages() -> rax = pages with owner == SYSTEM
; ---------------------------------------------------------------------------
mux_count_owner:
    push rbx
    push rcx
    mov rcx,[rel mux_total_pages]
    lea rdx,[rel vram_page_owner]
    xor r8d,r8d
    xor ebx,ebx
.lp:
    cmp rbx,rcx
    jae .done
    mov al,[rdx+rbx]
    cmp al,sil
    jne .nxt
    inc r8d
.nxt:
    inc rbx
    jmp .lp
.done:
    mov rax,r8
    pop rcx
    pop rbx
    ret

mux_free_pages:
    xor esi,esi
    jmp mux_count_owner

mux_system_pages:
    mov esi,OWNER_SYSTEM
    jmp mux_count_owner

; ---------------------------------------------------------------------------
; gmmu_mux_alloc_tagged(rdi=bytes, esi=flags, edx=owner_tag) -> rax = VA/0
; Rounds bytes up to 2 MiB pages. Slot owners (1..8) are quota-checked
; against slot_vram_quota_pg. Frames are scattered physically but mapped
; contiguously into the per-slot 64 GiB VA window at slot_va_off[slot]
; (monotonic bump: free_owner intentionally does not rewind VA so stale
; GMMU leaves from a previous tenancy can never alias new mappings).
; When mux_map_fn is set and mux_gmmu_ctx describes a live arena, each
; frame is mapped with gmmu_map(ctx, va, fb_base + frame*2MiB, 21, ap, 0)
; where ap = (flags & 2) ? 2 : 0. Any map failure rolls back all marks.
; Locals: [rsp+0]=bytes [rsp+8]=flags [rsp+16]=owner [rsp+24]=slot/-1
;         [rsp+32]=used_before
; ---------------------------------------------------------------------------
gmmu_mux_alloc_tagged:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    mov [rsp+0],rdi
    mov [rsp+8],rsi
    mov [rsp+16],rdx
    mov qword [rsp+24],-1
    mov qword [rsp+32],0
    test rdi,rdi
    jz .fail
    cmp edx,8
    jbe .owner_slot
    cmp edx,OWNER_SYSTEM
    je .owner_sys
    jmp .fail
.owner_slot:
    test edx,edx
    jz .fail
    mov eax,edx
    dec eax
    mov [rsp+24],rax
    lea rcx,[rel slot_vram_used_pg]
    mov eax,[rcx+rax*4]
    mov [rsp+32],rax
.owner_sys:
    mov rax,[rsp+0]
    add rax,MUX_PAGE_BYTES-1
    jc .fail
    shr rax,MUX_PAGE_SHIFT
    mov r14,rax
    test r14,r14
    jz .fail
    cmp qword [rsp+24],-1
    je .count_free
    mov rax,[rsp+32]
    add rax,r14
    jc .fail
    mov rdx,[rsp+24]
    lea rcx,[rel slot_vram_quota_pg]
    mov ecx,[rcx+rdx*4]
    cmp rax,rcx
    ja .fail
.count_free:
    lea rsi,[rel vram_page_owner]
    xor r8d,r8d
    xor ecx,ecx
    mov r9,[rel mux_total_pages]
.cnt_lp:
    cmp rcx,r9
    jae .cnt_done
    cmp byte [rsi+rcx],0
    jne .cnt_nxt
    inc r8
.cnt_nxt:
    inc rcx
    jmp .cnt_lp
.cnt_done:
    cmp r8,r14
    jb .fail
    mov ebx,[rsp+16]
    xor r12d,r12d
    xor r13d,r13d
    mov r15,[rel mux_total_pages]
.assign:
    cmp r13,r14
    jae .assign_done
    cmp r12,r15
    jae .fail
    lea rsi,[rel vram_page_owner]
    cmp byte [rsi+r12],0
    jne .assign_nxt
    mov [rsi+r12],bl
    lea rax,[rel mux_assign_scratch]
    mov [rax+r13*2],r12w
    lea rax,[rel vram_page_bitmap]
    mov r10,r12
    shr r10,6
    mov ecx,r12d
    and ecx,63
    mov r11d,1
    shl r11,cl
    or [rax+r10*8],r11
    inc r13
.assign_nxt:
    inc r12
    jmp .assign
.assign_done:
    push rax
    push rcx
    push r11
    mov eax,1
    mov edi,1
    lea rsi,[dbg_A]
    mov edx,2
    syscall
    pop r11
    pop rcx
    pop rax
    cmp qword [rsp+24],-1
    je .va_system
    mov rcx,[rsp+24]
    lea rdx,[rel slot_va_off]
    mov r10,[rdx+rcx*8]
    mov rax,SLOT_VA_BASE
    push rcx
    shl rcx,36
    add rax,rcx
    pop rcx
    add rax,r10
    mov rbp,rax
    mov rax,r14
    shl rax,MUX_PAGE_SHIFT
    lea rdx,[rel slot_va_off]
    add [rdx+rcx*8],rax
    jmp .va_done
.va_system:
    mov rbp,SYS_VA_BASE
    add rbp,[rel mux_sys_va_off]
    mov rax,r14
    shl rax,MUX_PAGE_SHIFT
    add [rel mux_sys_va_off],rax
.va_done:
    push rax
    push rcx
    push r11
    mov eax,1
    mov edi,1
    lea rsi,[dbg_V]
    mov edx,2
    syscall
    pop r11
    pop rcx
    pop rax
    cmp qword [rsp+24],-1
    je .no_used
    mov rcx,[rsp+24]
    lea rdx,[rel slot_vram_used_pg]
    mov eax,[rdx+rcx*4]
    mov edx,r14d
    add eax,edx
    mov [rdx+rcx*4],eax
.no_used:
    cmp qword [rel mux_map_fn],0
    je .map_skip
    mov r12,[rel mux_gmmu_ctx]
    test r12,r12
    jz .map_skip
    cmp qword [r12+16],0
    je .map_skip
    cmp qword [r12+24],0
    je .map_skip
    xor r13d,r13d
.map_lp:
    cmp r13,r14
    jae .map_done
    mov rdi,r12
    mov rax,rbp
    mov rcx,r13
    shl rcx,MUX_PAGE_SHIFT
    add rax,rcx
    mov rsi,rax
    lea rax,[rel mux_assign_scratch]
    movzx eax,word [rax+r13*2]
    shl rax,MUX_PAGE_SHIFT
    add rax,[rel mux_fb_base]
    mov rdx,rax
    mov ecx,21
    mov r8,[rsp+8]
    and r8d,2
    jz .map_ap0
    mov r8d,2
    jmp .map_ap1
.map_ap0:
    xor r8d,r8d
.map_ap1:
    xor r9d,r9d
    call [rel mux_map_fn]
    test eax,eax
    jz .rollback
    inc r13
    jmp .map_lp
.map_done:
.map_skip:
    push rax
    push rcx
    push r11
    mov eax,1
    mov edi,1
    lea rsi,[dbg_P]
    mov edx,2
    syscall
    pop r11
    pop rcx
    pop rax
    cmp qword [rsp+24],-1
    je .ret_va
    mov edi,[rsp+24]
    call slot_sync_used_bytes
.ret_va:
    mov rax,rbp
    jmp .out
.rollback:
    xor r8d,r8d
    lea rsi,[rel vram_page_owner]
    lea rdi,[rel vram_page_bitmap]
.rlb_lp:
    cmp r8,r14
    jae .rlb_used
    lea rax,[rel mux_assign_scratch]
    movzx eax,word [rax+r8*2]
    mov byte [rsi+rax],0
    mov r10,rax
    shr r10,6
    mov edx,eax
    and edx,63
    mov r11d,1
    mov ecx,edx
    shl r11,cl
    not r11
    and [rdi+r10*8],r11
    inc r8
    jmp .rlb_lp
.rlb_used:
    cmp qword [rsp+24],-1
    je .rlb_sys
    mov rcx,[rsp+24]
    lea rdx,[rel slot_vram_used_pg]
    mov eax,[rdx+rcx*4]
    mov edx,r14d
    sub eax,edx
    mov [rdx+rcx*4],eax
    mov rax,r14
    shl rax,MUX_PAGE_SHIFT
    lea rdx,[rel slot_va_off]
    sub [rdx+rcx*8],rax
    jmp .fail
.rlb_sys:
    mov rax,r14
    shl rax,MUX_PAGE_SHIFT
    sub [rel mux_sys_va_off],rax
.fail:
    xor eax,eax
.out:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; gmmu_mux_free_owner(edi=owner_tag) -> rax = freed pages (slot owners only)
; ---------------------------------------------------------------------------
gmmu_mux_free_owner:
    push rbx
    push r12
    push r13
    mov ebx,edi
    test ebx,ebx
    jz .inval
    cmp ebx,8
    ja .inval
    lea rsi,[rel vram_page_owner]
    lea rdi,[rel vram_page_bitmap]
    mov r13,[rel mux_total_pages]
    xor ecx,ecx
    xor r12d,r12d
.lp:
    cmp rcx,r13
    jae .done
    cmp [rsi+rcx],bl
    jne .nxt
    mov byte [rsi+rcx],0
    mov r10,rcx
    shr r10,6
    mov edx,ecx
    and edx,63
    mov r11d,1
    mov ecx,edx
    shl r11,cl
    not r11
    and [rdi+r10*8],r11
    mov ecx,edx
    mov rcx,r10
    shl rcx,6
    add rcx,rdx
    inc r12
.nxt:
    inc rcx
    jmp .lp
.done:
    dec ebx
    lea rax,[rel slot_vram_used_pg]
    mov dword [rax+rbx*4],0
    mov edi,ebx
    call slot_sync_used_bytes
    mov rax,r12
    pop r13
    pop r12
    pop rbx
    ret
.inval:
    xor eax,eax
    pop r13
    pop r12
    pop rbx
    ret

; gpu_ops vtable entries +64/+72 (see hal/gpu_ops.inc contracts).
gpu_ops_alloc_tagged:
    jmp gmmu_mux_alloc_tagged
gpu_ops_free_owner:
    jmp gmmu_mux_free_owner

; ---------------------------------------------------------------------------
; slot_alloc(rdi=endpoint_id, rsi=model, rdx=family_or_0, rcx=quota_bytes,
;            r8=ctx_max, r9=preferred_slot_or_-1) -> rax slot or -err
; Locals: [rsp+0]=endpoint [rsp+8]=model [rsp+16]=family
;         [rsp+24]=quota [rsp+32]=ctx_max [rsp+40]=preferred
; ---------------------------------------------------------------------------
slot_alloc:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,64
    mov [rsp+0],rdi
    mov [rsp+8],rsi
    mov [rsp+16],rdx
    mov [rsp+24],rcx
    mov [rsp+32],r8
    mov [rsp+40],r9
    mov rax,rcx
    test rax,rax
    jz .badquota
    mov rdx,rax
    and edx,MUX_PAGE_BYTES-1
    jnz .badquota
    test rdi,rdi
    jz .badquota
    cmp byte [rdi],0
    je .badquota
    test rsi,rsi
    jz .badquota
    cmp byte [rsi],0
    je .badquota
    xor r12d,r12d
.dup_lp:
    cmp r12d,MAX_SLOTS
    jae .dup_done
    mov edi,r12d
    call slot_ctx_ptr
    cmp dword [rax+SLOT_STATE],SLOT_ST_FREE
    je .dup_nxt
    mov rdi,[rsp+0]
    lea rsi,[rax+SLOT_ENDPOINT]
    call mux_zstr_eq
    test eax,eax
    jnz .dup_found
.dup_nxt:
    inc r12d
    jmp .dup_lp
.dup_done:
    mov r12,-1
    mov rax,[rsp+40]
    cmp rax,0
    jl .pick_first
    cmp rax,MAX_SLOTS-1
    ja .noslot
    mov r12,rax
    mov edi,r12d
    call slot_ctx_ptr
    cmp dword [rax+SLOT_STATE],SLOT_ST_FREE
    jne .noslot
    jmp .have_slot
.pick_first:
    xor r12d,r12d
.pick_lp:
    cmp r12d,MAX_SLOTS
    jae .noslot
    mov edi,r12d
    call slot_ctx_ptr
    cmp dword [rax+SLOT_STATE],SLOT_ST_FREE
    je .have_slot
    inc r12d
    jmp .pick_lp
.have_slot:
    mov rax,[rsp+24]
    shr rax,MUX_PAGE_SHIFT
    mov r13,rax
    call mux_free_pages
    cmp rax,r13
    jb .insufficient
    mov r14,[rsp+0]
    mov r15,[rsp+8]
    mov edi,r12d
    call slot_ctx_ptr
    mov rbx,rax
    mov [rbx+SLOT_ID],r12d
    mov dword [rbx+SLOT_STATE],SLOT_ST_ALLOCATED
    mov rdi,rbx
    mov rsi,r14
    mov edx,63
    call mux_copy_zstr
    mov rdi,rbx
    add rdi,SLOT_MODEL
    mov rsi,r15
    mov edx,127
    call mux_copy_zstr
    mov rdi,rbx
    add rdi,SLOT_FAMILY
    mov byte [rdi],0
    cmp qword [rsp+16],0
    je .fam_done
    mov rsi,[rsp+16]
    mov edx,31
    call mux_copy_zstr
.fam_done:
    mov rax,[rsp+24]
    mov [rbx+SLOT_QUOTA_BYTES],rax
    mov qword [rbx+SLOT_USED_BYTES],0
    mov qword [rbx+SLOT_WEIGHTS_VA],0
    mov qword [rbx+SLOT_KV_VA],0
    mov qword [rbx+SLOT_SCRATCH_VA],0
    mov qword [rbx+SLOT_CBUF0],0
    mov qword [rbx+SLOT_CTX_POS],0
    mov rax,[rsp+32]
    test rax,rax
    jnz .ctx_have
    mov eax,8192
.ctx_have:
    mov [rbx+SLOT_CTX_MAX],rax
    mov qword [rbx+SLOT_OPS_PTR],0
    mov qword [rbx+SLOT_QUEUE_HEAD],0
    lea rax,[rel slot_vram_quota_pg]
    mov edx,r13d
    mov [rax+r12*4],edx
    lea rax,[rel slot_vram_used_pg]
    mov dword [rax+r12*4],0
    mov rax,r12
    jmp .out
.dup_found:
    mov rax,-4
    jmp .out
.insufficient:
    mov rax,-2
    jmp .out
.noslot:
    mov rax,-1
    jmp .out
.badquota:
    mov rax,-3
.out:
    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; slot_find_by_endpoint_slice(rdi=ptr, esi=len) -> rax slot or -1
; slot_find_by_model_slice(rdi=ptr, esi=len) -> rax slot or -1
; slot_find_by_endpoint_zstr(rdi=zstr) -> rax slot or -1
; ---------------------------------------------------------------------------
slot_find_by_endpoint_slice:
    mov r8d,SLOT_ENDPOINT
    jmp slot_find_common
slot_find_by_model_slice:
    mov r8d,SLOT_MODEL
slot_find_common:
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov r13d,esi
    mov r14d,r8d
    xor r12d,r12d
.lp:
    cmp r12d,MAX_SLOTS
    jae .none
    mov edi,r12d
    call slot_ctx_ptr
    cmp dword [rax+SLOT_STATE],SLOT_ST_FREE
    je .nxt
    mov rdi,rbx
    mov esi,r13d
    lea rdx,[rax+r14]
    call mux_slice_eq
    test eax,eax
    jnz .found
.nxt:
    inc r12d
    jmp .lp
.found:
    mov eax,r12d
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.none:
    mov rax,-1
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

slot_find_by_endpoint_zstr:
    push rbx
    mov rbx,rdi
    call mux_zlen
    mov rdi,rbx
    mov esi,eax
    pop rbx
    jmp slot_find_by_endpoint_slice

; ---------------------------------------------------------------------------
; slot_load_weights(edi=slot, rsi=ptr, rdx=len, rcx=expected_sha256_or_0)
;   -> eax 1 ok (slot READY), 0 bad magic, -1 not ALLOCATED, -2 size,
;      -3 sha256 format/mismatch, -4 tagged alloc failed.
; Caller frees the slot on any negative/zero result (HTTP PUT policy).
; ---------------------------------------------------------------------------
slot_load_weights:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    mov ebx,edi
    mov r12,rsi
    mov r13,rdx
    mov r14,rcx
    cmp ebx,MAX_SLOTS
    jae .notalloc
    mov edi,ebx
    call slot_ctx_ptr
    test rax,rax
    jz .notalloc
    mov r15,rax
    cmp dword [rax+SLOT_STATE],SLOT_ST_ALLOCATED
    jne .notalloc
    test r13,r13
    jz .badsize
    cmp r13,[rax+SLOT_QUOTA_BYTES]
    ja .badsize
    mov eax,[r12]
    cmp eax,0x46554747
    je .magic_ok
    cmp eax,0x4c4d5341
    jne .badmagic
.magic_ok:
    push rax
    push rcx
    push r11
    mov eax,1
    mov edi,1
    lea rsi,[dbg_M]
    mov edx,2
    syscall
    pop r11
    pop rcx
    pop rax
    test r14,r14
    jz .sha_done
    mov rdi,r14
    call mux_zlen
    cmp eax,64
    jne .badsha
    xor ecx,ecx
.hex_lp:
    cmp ecx,64
    jae .hex_done
    movzx eax,byte [r14+rcx]
    cmp al,0x30
    jb .badsha
    cmp al,0x39
    jbe .hex_nxt
    cmp al,0x41
    jb .badsha
    cmp al,0x46
    jbe .hex_nxt
    cmp al,0x61
    jb .badsha
    cmp al,0x66
    ja .badsha
.hex_nxt:
    inc ecx
    jmp .hex_lp
.hex_done:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[rel sha_out]
    call sha256_hex
    xor ecx,ecx
    lea rsi,[rel sha_out]
.cmp_lp:
    cmp ecx,64
    jae .sha_done
    movzx eax,byte [r14+rcx]
    cmp al,0x41
    jb .cmp_lo
    cmp al,0x46
    ja .cmp_lo
    add al,32
.cmp_lo:
    cmp al,[rsi+rcx]
    jne .badsha
    inc ecx
    jmp .cmp_lp
.sha_done:
    push rax
    push rcx
    push r11
    mov eax,1
    mov edi,1
    lea rsi,[dbg_S]
    mov edx,2
    syscall
    pop r11
    pop rcx
    pop rax
    mov rdi,r13
    xor esi,esi
    lea edx,[rbx+1]
    call gmmu_mux_alloc_tagged
    push rax
    push rcx
    push r11
    mov eax,1
    mov edi,1
    lea rsi,[dbg_L]
    mov edx,2
    syscall
    pop r11
    pop rcx
    pop rax
    test rax,rax
    jz .allocfail
    mov [r15+SLOT_WEIGHTS_VA],rax
    mov dword [r15+SLOT_STATE],SLOT_ST_READY
    mov edi,ebx
    call slot_sync_used_bytes
    mov eax,1
    jmp .out
.badmagic:
    xor eax,eax
    jmp .out
.notalloc:
    mov eax,-1
    jmp .out
.badsize:
    mov eax,-2
    jmp .out
.badsha:
    mov eax,-3
    jmp .out
.allocfail:
    mov eax,-4
.out:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; slot_free(edi=slot) -> rax = freed pages. Resets ctx to FREE.
; ---------------------------------------------------------------------------
slot_free:
    push rbx
    push r12
    mov ebx,edi
    cmp ebx,MAX_SLOTS
    jae .none
    lea edi,[rbx+1]
    call gmmu_mux_free_owner
    mov r12,rax
    mov edi,ebx
    call slot_ctx_ptr
    mov rdi,rax
    xor eax,eax
    mov ecx,SLOT_CTX_SZ/8
    rep stosq
    mov dword [rdi-SLOT_CTX_SZ+SLOT_ID],ebx
    mov dword [rdi-SLOT_CTX_SZ+SLOT_STATE],SLOT_ST_FREE
    lea rax,[rel slot_vram_quota_pg]
    mov dword [rax+rbx*4],0
    mov rax,r12
    pop r12
    pop rbx
    ret
.none:
    xor eax,eax
    pop r12
    pop rbx
    ret
