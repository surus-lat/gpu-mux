; ============================================================================
; os/uasm_sandbox.inc - Ring-0 trap-recovering execution of uasm output.
;
; sandbox_run_asm(rdi=code_ptr) -> eax = 0 ok / -1 fault
; Sets g_sandbox_active + g_sandbox_kernel_rsp, then calls the assembled
; code in Ring 0 (self-evolving OS: agent-generated code is trusted, the
; trap net is the safety belt, not a security boundary). On #PF/#GP/#UD the
; IDT handler in loader.asm (exception entry) sees g_sandbox_active, stores
; the vector in g_sandbox_fault, restores rsp from g_sandbox_kernel_rsp and
; jumps to sandbox_run_asm_recover with eax=-1: a clean unwind to here.
; Native ELF64 harnesses mirror the same contract with sigaction instead
; (see tests/native_uasm_trap.asm).
; ============================================================================

sandbox_run_asm:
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
    xor eax,eax
sandbox_run_asm_recover:
    mov byte [g_sandbox_active],0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
