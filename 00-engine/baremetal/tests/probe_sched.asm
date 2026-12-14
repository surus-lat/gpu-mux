bits 64
default rel
global _start
section .text
%include "sched/bm_scheduler.inc"

print_hex_rax:
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    sub rsp,32
    mov rcx,16
    lea r8,[rsp+15]
    mov r9,rax
.ph_loop:
    mov edx,r9d
    and edx,15
    cmp edx,10
    jb .ph_dig
    add edx,87
    jmp .ph_st
.ph_dig:
    add edx,48
.ph_st:
    mov [r8],dl
    dec r8
    shr r9,4
    dec rcx
    jnz .ph_loop
    mov byte [rsp+16],10
    mov eax,1
    mov edi,1
    lea rsi,[rsp]
    mov edx,17
    syscall
    add rsp,32
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    ret

_start:
    mov edi,2
    mov esi,3
    mov edx,32
    mov ecx,8
    mov r8d,8
    lea r9,[arena_mem]
    xor r10d,r10d
    call sb_create
    mov r12,rax
    mov rdi,rax
    xor esi,esi
    call sb_kv
    call print_hex_rax
    mov rdi,r12
    xor esi,esi
    lea rdx,[ids]
    lea rcx,[values]
    mov r8d,15
    call sb_extend
    call print_hex_rax
    mov rdi,r12
    xor esi,esi
    call sb_publish
    call print_hex_rax
    mov rdi,r12
    mov esi,1
    lea rdx,[ids]
    mov ecx,15
    call sb_match
    call print_hex_rax
    mov rdi,r12
    mov esi,1
    call sb_length
    call print_hex_rax
    mov rax,[r12+arena.kv]
    call print_hex_rax
    mov rdi,r12
    mov esi,1
    xor edx,edx
    call sb_kv
    call print_hex_rax
    mov rdi,r12
    xor esi,esi
    xor edx,edx
    call sb_kv
    call print_hex_rax
    xor edi,edi
    mov eax,60
    syscall

section .rodata
ids: times 17 dd 11
values: times 17 dq 0x1234567890abcdef

section .bss
alignb 16
arena_mem: resb 262144
