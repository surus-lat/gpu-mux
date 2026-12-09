; tests/native_bm_scheduler.asm - native ELF64 harness for the Ring-0 port
; of the continuous-batching scheduler (sched/bm_scheduler.inc).
; Part 1 mirrors the upstream COW/prefix-cache flow; Part 2 exercises
; sb_admit/sb_plan/sb_complete chunked-prefill + decode planning.
; Exit code = number of failed checks (0 = pass).
bits 64
default rel
global _start

%assign _ck 0
%macro ck 0
%assign _ck _ck+1
    jz .ckok%[_ck]
    inc ebx
.ckok%[_ck]:
%endmacro

section .text
%include "sched/bm_scheduler.inc"

_start:
    xor ebx,ebx

    ; ---- Part 1: page allocation, pinning, COW, rollback, exhaustion ----
    mov edi,2
    mov esi,3
    mov edx,32
    mov ecx,8
    mov r8d,8
    lea r9,[arena_mem]
    xor r10d,r10d
    call sb_create
    test rax,rax
    jnz .c1_ok
    inc ebx
    jmp .part2
.c1_ok:
    mov r12,rax
    mov rdi,rax
    xor esi,esi
    lea rdx,[ids]
    lea rcx,[values]
    mov r8d,15
    call sb_extend
    test eax,eax
    ck
    mov rdi,r12
    xor esi,esi
    call sb_publish
    cmp eax,15
    ck
    mov rdi,r12
    mov esi,1
    lea rdx,[ids]
    mov ecx,15
    call sb_match
    cmp eax,15
    ck
    mov rdi,r12
    mov esi,1
    xor edx,edx
    call sb_kv
    mov r13,rax
    test r13,r13
    jnz .ptr_ok
    inc ebx
.ptr_ok:
    mov rdi,r12
    xor esi,esi
    xor edx,edx
    call sb_kv
    cmp rax,r13
    ck
    mov rdi,r12
    mov esi,1
    lea rdx,[delta]
    lea rcx,[modified]
    mov r8d,1
    call sb_extend
    test eax,eax
    ck
    mov rdi,r12
    mov esi,1
    xor edx,edx
    call sb_kv
    cmp rax,r13
    jne .cow1_ok
    inc ebx
.cow1_ok:
    mov rdx,[values]
    cmp [rax],rdx
    ck
    mov rdx,[modified]
    cmp [rax+15*8],rdx
    ck
    mov rdi,r12
    mov esi,1
    lea rdx,[ids]
    xor ecx,ecx
    mov r8d,1
    call sb_extend
    cmp eax,SB_FULL
    ck
    mov rdi,r12
    mov esi,1
    call sb_length
    cmp eax,16
    ck
    mov rdi,r12
    xor esi,esi
    call sb_release
    mov rdi,r12
    call sb_evict
    cmp eax,1
    ck
    mov rdi,r12
    mov esi,1
    lea rdx,[ids]
    xor ecx,ecx
    mov r8d,1
    call sb_extend
    test eax,eax
    ck
    mov rdi,r12
    mov esi,2
    mov edx,1
    mov ecx,17
    call sb_clone
    test eax,eax
    ck
    mov rdi,r12
    mov esi,1
    mov edx,9
    call sb_truncate
    test eax,eax
    ck
    mov rdi,r12
    mov esi,2
    call sb_release
    mov rdi,r12
    mov esi,1
    call sb_release
    mov rdi,r12
    call sb_free_blocks
    cmp eax,2
    ck
    mov rdi,r12
    call sb_destroy
    test eax,eax
    ck

.part2:
    ; ---- Part 2: admit / plan / complete (chunked prefill -> decode) ----
    mov edi,64
    mov esi,3
    mov edx,128
    mov ecx,8
    mov r8d,64
    lea r9,[arena_mem]
    xor r10d,r10d
    call sb_create
    test rax,rax
    jnz .c2_ok
    inc ebx
    jmp .done
.c2_ok:
    mov r12,rax
    mov rdi,rax
    xor esi,esi
    lea rdx,[ids]
    lea rcx,[values]
    mov r8d,15
    call sb_extend
    test eax,eax
    ck
    mov rdi,r12
    xor esi,esi
    call sb_publish
    cmp eax,15
    ck
    mov rdi,r12
    mov esi,1
    lea rdx,[ids]
    mov ecx,15
    call sb_match
    cmp eax,15
    ck
    ; admit slot1: prompt 31 (15 cached + 16 to prefill), 1 decode step
    mov rdi,r12
    mov esi,1
    mov edx,31
    mov ecx,1
    call sb_admit
    test eax,eax
    ck
    ; plan #1: PREFILL pos15 count8 (chunk limit)
    mov rdi,r12
    lea rsi,[workbuf]
    mov edx,8
    mov ecx,100
    mov r8d,8
    call sb_plan
    cmp eax,1
    ck
    cmp dword [workbuf+0],1
    ck
    cmp dword [workbuf+4],SB_PREFILL
    ck
    cmp dword [workbuf+8],15
    ck
    cmp dword [workbuf+12],8
    ck
    mov rdi,r12
    lea rsi,[workbuf]
    lea rdx,[ids]
    xor ecx,ecx
    call sb_complete
    test eax,eax
    ck
    mov rdi,r12
    mov esi,1
    call sb_length
    cmp eax,23
    ck
    ; plan #2: PREFILL pos23 count8
    mov rdi,r12
    lea rsi,[workbuf]
    mov edx,8
    mov ecx,100
    mov r8d,8
    call sb_plan
    cmp eax,1
    ck
    cmp dword [workbuf+8],23
    ck
    cmp dword [workbuf+12],8
    ck
    mov rdi,r12
    lea rsi,[workbuf]
    lea rdx,[ids]
    xor ecx,ecx
    call sb_complete
    test eax,eax
    ck
    ; plan #3: DECODE pos31 count1
    mov rdi,r12
    lea rsi,[workbuf]
    mov edx,8
    mov ecx,100
    mov r8d,8
    call sb_plan
    cmp eax,1
    ck
    cmp dword [workbuf+4],SB_DECODE
    ck
    cmp dword [workbuf+8],31
    ck
    cmp dword [workbuf+12],1
    ck
    mov rdi,r12
    lea rsi,[workbuf]
    lea rdx,[tok99]
    xor ecx,ecx
    call sb_complete
    test eax,eax
    ck
    mov rdi,r12
    mov esi,1
    call sb_length
    cmp eax,32
    ck
    mov rdi,r12
    mov esi,1
    mov edx,31
    call sb_token
    cmp eax,99
    ck
    ; plan #4: exhausted -> 0 rows
    mov rdi,r12
    lea rsi,[workbuf]
    mov edx,8
    mov ecx,100
    mov r8d,8
    call sb_plan
    cmp eax,0
    ck

.done:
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
ids: times 33 dd 11
delta: dd 99
tok99: dd 99
values: times 17 dq 0x1234567890abcdef
modified: dq 0xfedcba0987654321
pass_msg: db "BM_SCHEDULER_TEST PASS",10
pass_msg_len equ $ - pass_msg
fail_msg: db "BM_SCHEDULER_TEST FAIL",10
fail_msg_len equ $ - fail_msg

section .bss
alignb 16
arena_mem: resb 262144
workbuf: resb 24*8
