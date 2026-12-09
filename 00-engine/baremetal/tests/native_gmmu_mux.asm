; tests/native_gmmu_mux.asm - native ELF64 harness for hal/slot_mux.inc.
; Exercises the tagged 2 MiB allocator, quotas, slot table, SHA-256 verified
; weight loads and free/reclaim accounting (accounting mode: no GMMU ctx).
; Exit code = number of failed checks (0 = pass). Prints PASS/FAIL lines.
bits 64
default rel
global _start
%define QWEN35_ENGINE
%define LLM_INFO_NAME_PTR 0
%define TH_YOU_FG 0
%include "net/tcp_layout.inc"

%assign _ck 0
%macro ck 0
%assign _ck _ck+1
    jz .ckok%[_ck]
    inc ebx
.ckok%[_ck]:
%endmacro

section .text
%include "hal/slot_mux.inc"

_start:
    xor ebx,ebx
    mov edi,12288
    call slot_table_init

    call mux_free_pages
    cmp rax,12288
    ck

    ; preset quota for slot 1 (white-box): 200 pages, then alloc 300 MiB
    mov dword [rel slot_vram_quota_pg+4],200

    ; alloc 300 MiB for owner 2 (slot 1): 150 pages, VA = SLOT_VA_BASE(1)
    mov rdi,314572800
    xor esi,esi
    mov edx,2
    call gmmu_mux_alloc_tagged
    mov rcx,0x101000000000
    cmp rax,rcx
    ck
    cmp dword [rel slot_vram_used_pg+4],150
    ck
    call mux_free_pages
    cmp rax,12138
    ck

    ; release the 150 pages again so slot 1 can be allocated cleanly below
    mov edi,2
    call gmmu_mux_free_owner
    cmp rax,150
    ck

    ; slot_alloc ep-a / m1, quota 100 pages -> slot 0
    lea rdi,[ep_a]
    lea rsi,[model_m1]
    lea rdx,[fam_qwen3]
    mov rcx,209715200
    mov r8,8192
    mov r9,-1
    call slot_alloc
    cmp rax,0
    ck

    ; duplicate endpoint -> -4
    lea rdi,[ep_a]
    lea rsi,[model_m1]
    lea rdx,[fam_qwen3]
    mov rcx,209715200
    mov r8,8192
    mov r9,-1
    call slot_alloc
    cmp rax,-4
    ck

    ; over-quota tagged alloc for slot 0 (101 pages > 100 quota) -> 0
    mov rdi,211812352
    xor esi,esi
    mov edx,1
    call gmmu_mux_alloc_tagged
    cmp rax,0
    ck

    ; load 1000-byte GGUF blob (no expected sha) -> 1, READY, 1 page used
    lea rsi,[weights1000]
    mov edx,1000
    xor edi,edi
    xor ecx,ecx
    call slot_load_weights
    cmp eax,1
    ck
    xor edi,edi
    call slot_ctx_ptr
    cmp dword [rax+SLOT_STATE],SLOT_ST_READY
    ck
    cmp dword [rel slot_vram_used_pg],1
    ck
    xor edi,edi
    call slot_ctx_ptr
    mov rcx,0x100000000000
    cmp qword [rax+SLOT_WEIGHTS_VA],rcx
    ck

    ; finders
    lea rdi,[model_m1]
    mov esi,2
    call slot_find_by_model_slice
    cmp rax,0
    ck
    lea rdi,[ep_a]
    call slot_find_by_endpoint_zstr
    cmp rax,0
    ck
    lea rdi,[ep_nope]
    call slot_find_by_endpoint_zstr
    cmp rax,-1
    ck

    ; second slot: sha mismatch -> -3, then correct sha -> 1
    lea rdi,[ep_b]
    lea rsi,[model_m2]
    lea rdx,[fam_qwen3]
    mov rcx,20971520
    mov r8,4096
    mov r9,-1
    call slot_alloc
    cmp rax,1
    ck
    lea rsi,[weights256]
    mov edx,256
    mov edi,1
    lea rcx,[sha_bad]
    call slot_load_weights
    cmp eax,-3
    ck
    lea rsi,[weights256]
    mov edx,256
    mov edi,1
    lea rcx,[sha_good]
    call slot_load_weights
    cmp eax,1
    ck

    ; bad magic -> 0 (slot 1 already READY: load on READY slot -> -1 instead)
    lea rsi,[weights256]
    mov edx,256
    mov edi,1
    xor ecx,ecx
    call slot_load_weights
    cmp eax,-1
    ck

    ; free owner 2 (slot 1): 256-byte weights = 1 page
    mov edi,2
    call gmmu_mux_free_owner
    cmp rax,1
    ck
    cmp dword [rel slot_vram_used_pg+4],0
    ck

    ; slot_free(0) releases its 1 weights page, state -> FREE
    xor edi,edi
    call slot_free
    cmp rax,1
    ck
    xor edi,edi
    call slot_ctx_ptr
    cmp dword [rax+SLOT_STATE],SLOT_ST_FREE
    ck

    ; system alloc 4 MiB -> SYS_VA_BASE, 2 system pages
    mov rdi,4194304
    xor esi,esi
    mov edx,0xFE
    call gmmu_mux_alloc_tagged
    mov rcx,0x080000000000
    cmp rax,rcx
    ck
    call mux_system_pages
    cmp rax,2
    ck

    ; invalid owners -> 0
    mov rdi,2097152
    xor esi,esi
    mov edx,0xFF
    call gmmu_mux_alloc_tagged
    cmp rax,0
    ck
    mov rdi,2097152
    xor esi,esi
    mov edx,9
    call gmmu_mux_alloc_tagged
    cmp rax,0
    ck

    ; over-total alloc -> 0 (13000 pages > free)
    mov rdi,27262976000
    xor esi,esi
    mov edx,0xFE
    call gmmu_mux_alloc_tagged
    cmp rax,0
    ck

    ; bad quota (not a 2 MiB multiple) -> -3
    lea rdi,[ep_c]
    lea rsi,[model_m1]
    lea rdx,[fam_qwen3]
    mov rcx,1000
    mov r8,8192
    mov r9,-1
    call slot_alloc
    cmp rax,-3
    ck

    ; insufficient pages: quota = 12288 pages > free -> -2
    lea rdi,[ep_c]
    lea rsi,[model_m1]
    lea rdx,[fam_qwen3]
    mov rcx,25769803776
    mov r8,8192
    mov r9,-1
    call slot_alloc
    cmp rax,-2
    ck

    ; cleanup: free slot 1 ctx, verify free count = 12288 - 2 system pages
    mov edi,1
    call slot_free
    call mux_free_pages
    cmp rax,12286
    ck

    test ebx,ebx
    jnz .failed
    mov eax,1
    mov edi,1
    lea rsi,[pass_msg]
    mov edx,pass_msg_len
    syscall
    xor edi,edi
    mov eax,60
    syscall
.failed:
    mov eax,1
    mov edi,1
    lea rsi,[fail_msg]
    mov edx,fail_msg_len
    syscall
    mov edi,ebx
    mov eax,60
    syscall

section .rodata
pass_msg: db "GMMU_MUX_TEST PASS",10
pass_msg_len equ $ - pass_msg
fail_msg: db "GMMU_MUX_TEST FAIL",10
fail_msg_len equ $ - fail_msg
ep_a: db "ep-a",0
ep_b: db "ep-b",0
ep_c: db "ep-c",0
ep_nope: db "ep-nope",0
model_m1: db "m1",0
model_m2: db "m2",0
fam_qwen3: db "qwen3",0
sha_good: db "6bc286b1244900caf29cc27a0fc29ecfb20f09463bee621a0a23d59bb24e92c4",0
sha_bad: db "0000000000000000000000000000000000000000000000000000000000000000",0
weights256: db "GGUF"
    times 252 db 0xAB
weights1000: db "GGUF"
    times 996 db 0xCD

section .bss
%imacro reserve_align 1
    resb (-($-$$)) & (%1-1)
%endmacro
%include "state.inc"
