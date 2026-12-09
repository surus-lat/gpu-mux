; ============================================================================
; hal/sha256.inc - SHA-256 (FIPS 180-4) in pure x86-64 NASM for gpu-mux Ring 0.
; Verifies X-Expected-Sha256 on PUT /admin/slots/{id}/weights (LOADING -> READY).
; State (sha_h/sha_w) lives in state.inc BSS; this file is code-only.
;   sha256_hex(rdi=data, rsi=len, rdx=out65) writes 64 lowercase hex + NUL.
; ============================================================================

; Compress one 64-byte block at rdi into sha_h. Leaf; preserves callee-saved.
sha256_block:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rdi
    lea rdi,[rel sha_w]
    xor ecx,ecx
.ldw:
    mov rax,[rsp]
    mov eax,[rax+rcx*4]
    bswap eax
    mov [rdi+rcx*4],eax
    inc ecx
    cmp ecx,16
    jb .ldw
    pop rax
    lea r15,[rel sha_w]
    mov ebx,16
.ldw2:
    mov ecx,ebx
    sub ecx,15
    mov edx,[r15+rcx*4]
    mov r8d,edx
    mov ecx,7
    ror r8d,cl
    mov eax,edx
    mov ecx,18
    ror eax,cl
    xor r8d,eax
    mov ecx,3
    shr edx,cl
    xor r8d,edx
    mov ecx,ebx
    sub ecx,2
    mov edx,[r15+rcx*4]
    mov r9d,edx
    mov ecx,17
    ror r9d,cl
    mov eax,edx
    mov ecx,19
    ror eax,cl
    xor r9d,eax
    mov ecx,10
    shr edx,cl
    xor r9d,edx
    mov ecx,ebx
    sub ecx,16
    mov eax,[r15+rcx*4]
    add eax,r8d
    mov ecx,ebx
    sub ecx,7
    add eax,[r15+rcx*4]
    add eax,r9d
    mov [r15+rbx*4],eax
    inc ebx
    cmp ebx,64
    jb .ldw2
    mov r12d,[rel sha_h+0]
    mov r13d,[rel sha_h+4]
    mov r14d,[rel sha_h+8]
    mov r15d,[rel sha_h+12]
    mov r10d,[rel sha_h+16]
    mov r11d,[rel sha_h+20]
    mov r8d,[rel sha_h+24]
    mov r9d,[rel sha_h+28]
    xor ebx,ebx
.lround:
    ; T2 in ebp: S0(a) + Maj(a,b,c), a=r12d b=r13d c=r14d
    mov eax,r12d
    mov ecx,2
    ror eax,cl
    mov edx,r12d
    mov ecx,13
    ror edx,cl
    xor eax,edx
    mov edx,r12d
    mov ecx,22
    ror edx,cl
    xor eax,edx
    mov edx,r12d
    and edx,r13d
    mov ecx,r12d
    and ecx,r14d
    xor edx,ecx
    mov ecx,r13d
    and ecx,r14d
    xor edx,ecx
    add eax,edx
    mov ebp,eax
    ; T1 in eax: h + S1(e) + Ch(e,f,g) + K[t] + W[t]; e=r10d f=r11d g=r8d h=r9d
    mov eax,r10d
    mov ecx,6
    ror eax,cl
    mov edx,r10d
    mov ecx,11
    ror edx,cl
    xor eax,edx
    mov edx,r10d
    mov ecx,25
    ror edx,cl
    xor eax,edx
    mov edx,r10d
    and edx,r11d
    mov ecx,r10d
    not ecx
    and ecx,r8d
    add eax,edx
    add eax,ecx
    add eax,r9d
    lea rdx,[rel sha_k_table]
    add eax,[rdx+rbx*4]
    lea rdx,[rel sha_w]
    add eax,[rdx+rbx*4]
    ; shift: h=g g=f f=e e=d+T1 d=c c=b b=a a=T1+T2
    mov r9d,r8d
    mov r8d,r11d
    mov r11d,r10d
    mov r10d,r15d
    add r10d,eax
    mov r15d,r14d
    mov r14d,r13d
    mov r13d,r12d
    mov r12d,eax
    add r12d,ebp
    inc ebx
    cmp ebx,64
    jb .lround
    add [rel sha_h+0],r12d
    add [rel sha_h+4],r13d
    add [rel sha_h+8],r14d
    add [rel sha_h+12],r15d
    add [rel sha_h+16],r10d
    add [rel sha_h+20],r11d
    add [rel sha_h+24],r8d
    add [rel sha_h+28],r9d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

sha256_init:
    mov dword [rel sha_h+0],0x6a09e667
    mov dword [rel sha_h+4],0xbb67ae85
    mov dword [rel sha_h+8],0x3c6ef372
    mov dword [rel sha_h+12],0xa54ff53a
    mov dword [rel sha_h+16],0x510e527f
    mov dword [rel sha_h+20],0x9b05688c
    mov dword [rel sha_h+24],0x1f83d9ab
    mov dword [rel sha_h+28],0x5be0cd19
    ret

; sha256_hex(rdi=data, rsi=len, rdx=out65)
sha256_hex:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,192
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
    call sha256_init
    mov r14,r12
    shr r14,6
    xor r15,r15
.full:
    cmp r15,r14
    jae .tail
    mov rax,r15
    shl rax,6
    lea rdi,[rbx+rax]
    call sha256_block
    inc r15
    jmp .full
.tail:
    mov rcx,r12
    and ecx,63
    mov rax,r14
    shl rax,6
    lea rsi,[rbx+rax]
    xor edx,edx
.copy:
    cmp rdx,rcx
    jae .copied
    mov al,[rsi+rdx]
    mov [rsp+rdx],al
    inc rdx
    jmp .copy
.copied:
    mov byte [rsp+rcx],0x80
    cmp rcx,56
    jae .two
    lea rax,[rsp+rcx+1]
    lea rdi,[rsp+56]
.zero1:
    cmp rax,rdi
    jae .len1
    mov byte [rax],0
    inc rax
    jmp .zero1
.len1:
    mov rax,r12
    shl rax,3
    bswap rax
    mov [rsp+56],rax
    mov rdi,rsp
    call sha256_block
    jmp .encode
.two:
    lea rax,[rsp+rcx+1]
    lea rdi,[rsp+64]
.zero2:
    cmp rax,rdi
    jae .blk1
    mov byte [rax],0
    inc rax
    jmp .zero2
.blk1:
    mov rdi,rsp
    call sha256_block
    lea rax,[rsp+64]
    lea rdi,[rsp+120]
.zero3:
    cmp rax,rdi
    jae .len2
    mov byte [rax],0
    inc rax
    jmp .zero3
.len2:
    mov rax,r12
    shl rax,3
    bswap rax
    mov [rsp+120],rax
    lea rdi,[rsp+64]
    call sha256_block
.encode:
    lea r12,[rel sha_h]
    xor ebx,ebx
.ho:
    cmp ebx,8
    jae .hdone
    mov eax,[r12+rbx*4]
    mov ecx,28
.hnib:
    mov edx,eax
    mov esi,ecx
    shr edx,cl
    and edx,15
    cmp edx,10
    jb .hdig
    add edx,97-10
    jmp .hst
.hdig:
    add edx,48
.hst:
    mov r14d,ebx
    shl r14d,3
    mov r15d,28
    sub r15d,ecx
    shr r15d,2
    add r14d,r15d
    mov [r13+r14],dl
    sub ecx,4
    cmp ecx,0
    jge .hnib
    inc ebx
    jmp .ho
.hdone:
    mov byte [r13+64],0
    add rsp,192
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

align 4, db 0
sha_k_table:
    dd 0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5
    dd 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174
    dd 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da
    dd 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967
    dd 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85
    dd 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070
    dd 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3
    dd 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
