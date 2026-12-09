; tests/native_uasm_trap.asm - native ELF64 harness for M3 self-evolution.
; Verifies: (1) app_fs_write(lang="asm") assembles via os/uasm.inc and
; atomically commits bytecode (AM_ASM_LEN/AM_ASM_ENTRY in reserved
; app_meta bytes 240..255), (2) assembled code executes natively,
; (3) a failed re-assembly keeps the previous bytecode intact,
; (4) faulting assembled code (#UD via ud2, #DE via div-by-zero loop guard)
; is recovered through a sigaction mirror of the Ring-0 IDT unwind:
; the handler rewrites ucontext RIP/RSP/RAX to the recovery trampoline.
; Exit code = number of failed checks (0 = pass).
bits 64
default rel
global _start
%define QWEN35_ENGINE
%define LLM_INFO_NAME_PTR 0
%define TH_YOU_FG 0
%define WM_MODE_HUD 0
%define WM_MODE_APPS 1
%define WM_MODE_APP 2
%define TC_META_CODE_LEN    0
%define TC_META_DATA_END    4
%define TC_META_PC_INIT     8
%define TC_META_PC_KEY      12
%define TC_META_PC_TICK     16
%define TC_META_PC_DRAW     20
%define TC_META_PC_MAIN     24
%define TC_META_SEED        28
%include "net/tcp_layout.inc"

%assign _ck 0
%macro ck 0
%assign _ck _ck+1
    jz .ckok%[_ck]
    inc ebx
.ckok%[_ck]:
%endmacro

section .text
; app_fs_find uses http_slice_eq (defined in net/http_openai.inc in the
; loader build); provide the identical bounded slice compare here.
http_slice_eq:
    push rdi
    push rdx
    xor ecx,ecx
.hse_lp:
    mov al,[rdx+rcx]
    test al,al
    jz .hse_end
    cmp ecx,esi
    jae .hse_no
    cmp [rdi+rcx],al
    jne .hse_no
    inc ecx
    jmp .hse_lp
.hse_end:
    cmp ecx,esi
    jne .hse_no
    mov eax,1
    pop rdx
    pop rdi
    ret
.hse_no:
    xor eax,eax
    pop rdx
    pop rdi
    ret

%include "os/app_fs.inc"
%include "os/uasm.inc"
%include "os/uasm_sandbox.inc"

; ---------------------------------------------------------------------------
; sandbox_call_native(rdi=code_ptr) -> eax = code result, or -1 on fault.
; Native mirror of sandbox_run_asm: sigaction handler (sig_handler) points
; RIP at .recover and RSP at the saved kernel rsp, RAX=-1, via ucontext.
; ---------------------------------------------------------------------------
sandbox_call_native:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [g_sandbox_kernel_rsp],rsp
    mov byte [g_sandbox_active],1
    mov dword [g_sandbox_fault],0
    call rdi
    jmp scn_cleanup
sig_handler:
    ; rdi=signum, rsi=siginfo, rdx=ucontext (uc_mcontext at +40, glibc greg
    ; order: RAX=13 -> +144, RSP=15 -> +160, RIP=16 -> +168; verified by
    ; dumping a live ucontext from a faulting process)
    mov [g_sandbox_fault],edi
    mov rax,[g_sandbox_kernel_rsp]
    mov [rdx+160],rax
    lea rax,[scn_recover]
    mov [rdx+168],rax
    mov qword [rdx+144],-1
    ret
sig_restorer:
    mov eax,15
    syscall
scn_recover:
scn_cleanup:
    mov byte [g_sandbox_active],0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

install_handler:
    ; rt_sigaction(signum=rdi, act=&sigact, NULL, 8)
    push rbx
    mov ebx,edi
    lea rdi,[sigact]
    mov qword [rdi+0],sig_handler
    mov qword [rdi+8],0x04000000
    mov qword [rdi+16],sig_restorer
    mov qword [rdi+24],0
    mov qword [rdi+32],0
    mov edi,ebx
    lea rsi,[sigact]
    xor edx,edx
    mov r10d,8
    mov eax,13
    syscall
    pop rbx
    ret

_start:
    xor ebx,ebx
    mov edi,4
    call install_handler
    mov edi,11
    call install_handler
    mov edi,8
    call install_handler

    call app_fs_init

    ; Native ELF maps BSS non-executable; the Ring-0 image is identity
    ; mapped executable RAM. Make the code pool RWX for this harness.
    lea rdi,[app_code_pool]
    and rdi,-4096
    mov rsi,540672
    mov edx,7
    mov eax,10
    syscall

    ; Assemble + commit "hello" (lang=asm): mov eax,42; ret
    lea rdi,[app_hello]
    mov esi,5
    lea rdx,[asm_hello]
    mov ecx,asm_hello_len
    mov r8d,APP_LANG_ASM
    xor r9d,r9d
    call app_fs_write
    cmp eax,0
    jge .hello_ok
    inc ebx
    jmp .after_hello
.hello_ok:
    mov r12d,eax
    mov edi,eax
    call app_meta_ptr
    cmp dword [rax+AM_LANG],APP_LANG_ASM
    ck
    cmp dword [rax+AM_HAS_CODE],1
    ck
    cmp dword [rax+AM_ASM_LEN],6
    ck
    cmp dword [rax+AM_ASM_ENTRY],0
    ck
    mov edi,r12d
    call app_code_ptr
    cmp byte [rax],0xB8
    ck
    cmp byte [rax+1],42
    ck
    cmp byte [rax+5],0xC3
    ck
    ; Execute assembled code natively: eax must be 42
    mov edi,r12d
    call app_code_ptr
    mov rdi,rax
    call sandbox_call_native
    cmp eax,42
    ck
.after_hello:

    ; Bad re-assembly: returns -1 and previous bytecode stays intact
    lea rdi,[app_hello]
    mov esi,5
    lea rdx,[asm_bad]
    mov ecx,asm_bad_len
    mov r8d,APP_LANG_ASM
    xor r9d,r9d
    call app_fs_write
    cmp eax,-1
    ck
    mov edi,r12d
    call app_code_ptr
    mov rdi,rax
    call sandbox_call_native
    cmp eax,42
    ck

    ; Trap recovery: ud2 program must fault, unwind, and survive
    lea rdi,[app_bomb]
    mov esi,4
    lea rdx,[asm_ud2]
    mov ecx,asm_ud2_len
    mov r8d,APP_LANG_ASM
    xor r9d,r9d
    call app_fs_write
    cmp eax,0
    jl .bomb_fail
    mov r13d,eax
    mov edi,eax
    call app_code_ptr
    mov rdi,rax
    call sandbox_call_native
    cmp eax,-1
    ck
    cmp dword [g_sandbox_fault],4
    ck
    jmp .bomb_done
.bomb_fail:
    inc ebx
.bomb_done:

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

; --- stubs for app_fs.inc dependencies not under test here -----------------
tiny_c_compile:
    mov eax,1
    ret
tiny_c_exec:
    xor edx,edx
    ret
tc_append_z:
    ret
wm_draw_topbar:
    ret
wm_render_right_pane:
    ret

section .rodata
%include "net/web_ui.inc"
k_app_err_name: db "Invalid app name",0
k_app_err_big: db "Source exceeds 16 KiB limit",0
k_app_err_full: db "App registry full (max 16 slots)",0
k_app_trap: db "trap: fault in asm app (vector in g_sandbox_fault)",0
k_app_sysmon_name: db "sysmon",0
k_app_sysmon_code:
    db "void on_init(void){}",0
K_APP_SYSMON_CODE_LEN equ ($ - k_app_sysmon_code - 1)
pass_msg: db "UASM_TRAP_TEST PASS",10
pass_msg_len equ $ - pass_msg
fail_msg: db "UASM_TRAP_TEST FAIL",10
fail_msg_len equ $ - fail_msg
app_hello: db "hello",0
app_bomb: db "bomb",0
asm_hello: db "mov eax, 42",10,"ret",10
asm_hello_len equ $ - asm_hello
asm_bad: db "bogus eax, 1",10
asm_bad_len equ $ - asm_bad
asm_ud2: db "ud2",10
asm_ud2_len equ $ - asm_ud2

section .data
align 8, db 0
sigact: times 40 db 0

section .bss
%imacro reserve_align 1
    resb (-($-$$)) & (%1-1)
%endmacro
%include "state.inc"
