; capability.inc — Capability Policy Engine for Embedded Agent OS
; Part of gpu-mux M6-M8: Tool execution policy enforcement
;
; Every tool call is checked against this policy BEFORE execution.
; The policy runs in ring-0 on the GPU, so a compromised model cannot bypass it.
;
; Reference: GCPU sandbox/README.md "Capability policy"

%ifndef CAPABILITY_INC
%define CAPABILITY_INC

; ============================================================================
; Capability Flags
; ============================================================================

%define CAP_GPU             0x01    ; Execute entirely on GPU (file tools, builtins)
%define CAP_JAIL            0x02    ; Requires host jail (git clone, cargo, make)
%define CAP_NET             0x04    ; Requires network access (curl, pip, git push)
%define CAP_HOSTFS          0x08    ; Requires host filesystem (prohibited by default)
%define CAP_DEVICE          0x10    ; Requires host device (prohibited by default)
%define CAP_ASK             0x80    ; Requires user approval before execution

; Composite capabilities
%define CAP_JAIL_NET        (CAP_JAIL | CAP_NET)
%define CAP_GPU_ONLY        CAP_GPU

; ============================================================================
; Policy Profiles
; ============================================================================

%define POLICY_DEFAULT      0       ; GPU tools + jail + limited network
%define POLICY_OFFLINE      1       ; GPU tools + jail, no network
%define POLICY_GPU_ONLY     2       ; GPU tools only, no jail or network
%define POLICY_ATTENDED     3       ; Like default, but escalations become ASK

; ============================================================================
; Budget Types
; ============================================================================

%define BUDGET_TOOL_CALLS   0       ; Total tool calls allowed
%define BUDGET_JAIL_CALLS   1       ; Jail invocations allowed
%define BUDGET_NET_CALLS    2       ; Network calls allowed
%define BUDGET_CPU_SECONDS  3       ; Total jail CPU time
%define BUDGET_NET_BYTES    4       ; Network transfer bytes
%define BUDGET_COUNT        5       ; Number of budget types

; ============================================================================
; Data Structures
; ============================================================================

struc cap_rule_t
    .pattern:           resb 64     ; Glob pattern for command (e.g., "git *")
    .pattern_len:       resb 1      ; Pattern length
    .allowed:           resb 1      ; Bitmask of CAP_* allowed
    .budget_cost:       resb 1      ; Cost in budget units
    .priority:          resb 1      ; Higher = checked first
    .timeout_sec:       resw 1      ; Max execution time (0 = default)
    .padding:           resw 1
endstruc
%define CAP_RULE_SIZE       72

struc cap_policy_t
    .profile:           resd 1      ; POLICY_*
    .flags:             resd 1      ; Reserved
    .rule_count:        resd 1      ; Number of rules
    .padding:           resd 1
    .rules:             resq 1      ; Pointer to cap_rule_t array
    .budgets:           resq 1      ; Pointer to budget counters [BUDGET_COUNT]
    .budget_limits:     resq 1      ; Pointer to budget limits [BUDGET_COUNT]
    .egress_allowlist:  resq 1      ; Pointer to domain allowlist (for CAP_NET)
    .audit_log:         resq 1      ; Pointer to audit log buffer
endstruc
%define CAP_POLICY_SIZE     56

struc cap_audit_entry_t
    .timestamp:         resq 1      ; Nanoseconds since boot
    .agent_id:          resq 1      ; Agent that made the call
    .slot_id:           resd 1      ; Slot hosting the agent
    .tool_hash:         resd 1      ; FNV-1a of tool name
    .capability_used:   resb 1      ; CAP_* actually used
    .result:            resb 1      ; 0 = success, 1 = denied, 2 = timeout
    .budget_remaining:  resw 1      ; Budget after this call
    .exec_time_us:      resd 1      ; Execution time in microseconds
    .exit_code:         resd 1      ; Tool exit code
endstruc
%define CAP_AUDIT_SIZE      32

; ============================================================================
; Default Policy Rules
; ============================================================================

; These are compiled into the binary; can be extended via /admin/policy API
; Format: pattern, pattern_len, allowed, cost, priority, timeout

section .rodata

; GPU-only tools (safe, fast, no escalation)
cap_rule_read_file:     db "read_file *", 0
                        times 64-12 db 0
                        db 11, CAP_GPU, 1, 100, 0, 0, 0, 0

cap_rule_write_file:    db "write_file *", 0
                        times 64-13 db 0
                        db 12, CAP_GPU, 1, 100, 0, 0, 0, 0

cap_rule_edit_file:     db "edit_file *", 0
                        times 64-12 db 0
                        db 11, CAP_GPU, 1, 100, 0, 0, 0, 0

cap_rule_list_dir:      db "list_dir *", 0
                        times 64-11 db 0
                        db 10, CAP_GPU, 1, 100, 0, 0, 0, 0

cap_rule_glob:          db "glob *", 0
                        times 64-7 db 0
                        db 6, CAP_GPU, 1, 100, 0, 0, 0, 0

cap_rule_grep:          db "grep *", 0
                        times 64-7 db 0
                        db 6, CAP_GPU, 1, 100, 0, 0, 0, 0

; Shell builtins (GPU)
cap_rule_cat:           db "cat *", 0
                        times 64-6 db 0
                        db 5, CAP_GPU, 1, 90, 0, 0, 0, 0

cap_rule_ls:            db "ls *", 0
                        times 64-5 db 0
                        db 4, CAP_GPU, 1, 90, 0, 0, 0, 0

cap_rule_echo:          db "echo *", 0
                        times 64-7 db 0
                        db 6, CAP_GPU, 1, 90, 0, 0, 0, 0

cap_rule_head:          db "head *", 0
                        times 64-7 db 0
                        db 6, CAP_GPU, 1, 90, 0, 0, 0, 0

cap_rule_tail:          db "tail *", 0
                        times 64-7 db 0
                        db 6, CAP_GPU, 1, 90, 0, 0, 0, 0

cap_rule_wc:            db "wc *", 0
                        times 64-5 db 0
                        db 4, CAP_GPU, 1, 90, 0, 0, 0, 0

cap_rule_sort:          db "sort *", 0
                        times 64-7 db 0
                        db 6, CAP_GPU, 1, 90, 0, 0, 0, 0

cap_rule_uniq:          db "uniq *", 0
                        times 64-7 db 0
                        db 6, CAP_GPU, 1, 90, 0, 0, 0, 0

cap_rule_cut:           db "cut *", 0
                        times 64-6 db 0
                        db 5, CAP_GPU, 1, 90, 0, 0, 0, 0

cap_rule_sed:           db "sed *", 0
                        times 64-6 db 0
                        db 5, CAP_GPU, 1, 90, 0, 0, 0, 0

cap_rule_awk:           db "awk *", 0
                        times 64-6 db 0
                        db 5, CAP_GPU, 1, 90, 0, 0, 0, 0

cap_rule_jq:            db "jq *", 0
                        times 64-5 db 0
                        db 4, CAP_GPU, 1, 90, 0, 0, 0, 0

cap_rule_diff:          db "diff *", 0
                        times 64-7 db 0
                        db 6, CAP_GPU, 1, 90, 0, 0, 0, 0

cap_rule_python3_c:     db "python3 -c *", 0
                        times 64-13 db 0
                        db 12, CAP_GPU, 2, 80, 60, 0, 0, 0  ; 60s timeout

cap_rule_python3_m:     db "python3 -m *", 0
                        times 64-13 db 0
                        db 12, CAP_GPU, 2, 80, 300, 0, 0, 0 ; 5min timeout

cap_rule_python3_file:  db "python3 *.py", 0
                        times 64-13 db 0
                        db 12, CAP_GPU, 2, 80, 300, 0, 0, 0

; Git read operations (GPU - no network)
cap_rule_git_status:    db "git status*", 0
                        times 64-12 db 0
                        db 11, CAP_GPU, 1, 85, 0, 0, 0, 0

cap_rule_git_diff:      db "git diff*", 0
                        times 64-10 db 0
                        db 9, CAP_GPU, 1, 85, 0, 0, 0, 0

cap_rule_git_log:       db "git log*", 0
                        times 64-9 db 0
                        db 8, CAP_GPU, 1, 85, 0, 0, 0, 0

cap_rule_git_show:      db "git show*", 0
                        times 64-10 db 0
                        db 9, CAP_GPU, 1, 85, 0, 0, 0, 0

cap_rule_git_branch:    db "git branch*", 0
                        times 64-12 db 0
                        db 11, CAP_GPU, 1, 85, 0, 0, 0, 0

; Git write operations (Jail - no network)
cap_rule_git_add:       db "git add *", 0
                        times 64-10 db 0
                        db 9, CAP_JAIL, 2, 70, 30, 0, 0, 0

cap_rule_git_commit:    db "git commit *", 0
                        times 64-13 db 0
                        db 12, CAP_JAIL, 2, 70, 30, 0, 0, 0

cap_rule_git_checkout:  db "git checkout *", 0
                        times 64-15 db 0
                        db 14, CAP_JAIL, 2, 70, 30, 0, 0, 0

cap_rule_git_merge:     db "git merge *", 0
                        times 64-12 db 0
                        db 11, CAP_JAIL, 3, 70, 60, 0, 0, 0

cap_rule_git_rebase:    db "git rebase *", 0
                        times 64-13 db 0
                        db 12, CAP_JAIL, 3, 70, 120, 0, 0, 0

; Git network operations (Jail + Net)
cap_rule_git_clone:     db "git clone *", 0
                        times 64-12 db 0
                        db 11, CAP_JAIL_NET, 5, 60, 300, 0, 0, 0

cap_rule_git_fetch:     db "git fetch*", 0
                        times 64-11 db 0
                        db 10, CAP_JAIL_NET, 3, 60, 120, 0, 0, 0

cap_rule_git_pull:      db "git pull*", 0
                        times 64-10 db 0
                        db 9, CAP_JAIL_NET, 4, 60, 180, 0, 0, 0

cap_rule_git_push:      db "git push*", 0
                        times 64-10 db 0
                        db 9, CAP_JAIL_NET, 5, 60, 120, 0, 0, 0

; Build tools (Jail only)
cap_rule_make:          db "make *", 0
                        times 64-7 db 0
                        db 6, CAP_JAIL, 5, 50, 600, 0, 0, 0  ; 10min timeout

cap_rule_cargo:         db "cargo *", 0
                        times 64-8 db 0
                        db 7, CAP_JAIL, 5, 50, 900, 0, 0, 0  ; 15min timeout

cap_rule_npm:           db "npm *", 0
                        times 64-6 db 0
                        db 5, CAP_JAIL_NET, 5, 50, 600, 0, 0, 0

cap_rule_pip:           db "pip install *", 0
                        times 64-14 db 0
                        db 13, CAP_JAIL_NET, 4, 50, 300, 0, 0, 0

; Network tools
cap_rule_curl:          db "curl *", 0
                        times 64-7 db 0
                        db 6, CAP_NET, 3, 40, 60, 0, 0, 0

cap_rule_wget:          db "wget *", 0
                        times 64-7 db 0
                        db 6, CAP_NET, 3, 40, 120, 0, 0, 0

; DENY rules (highest priority)
cap_rule_deny_etc:      db "/etc/*", 0
                        times 64-7 db 0
                        db 6, 0, 0, 255, 0, 0, 0, 0         ; allowed=0 = DENY

cap_rule_deny_home:     db "/home/*", 0
                        times 64-8 db 0
                        db 7, 0, 0, 255, 0, 0, 0, 0

cap_rule_deny_mnt:      db "/mnt/*", 0
                        times 64-7 db 0
                        db 6, 0, 0, 255, 0, 0, 0, 0

cap_rule_deny_dev:      db "/dev/*", 0
                        times 64-7 db 0
                        db 6, 0, 0, 255, 0, 0, 0, 0

cap_rule_deny_proc:     db "/proc/*", 0
                        times 64-8 db 0
                        db 7, 0, 0, 255, 0, 0, 0, 0

cap_rule_deny_sys:      db "/sys/*", 0
                        times 64-7 db 0
                        db 6, 0, 0, 255, 0, 0, 0, 0

cap_rule_deny_nvidia:   db "nvidia-smi*", 0
                        times 64-12 db 0
                        db 11, 0, 0, 255, 0, 0, 0, 0

cap_rule_deny_sudo:     db "sudo *", 0
                        times 64-7 db 0
                        db 6, 0, 0, 255, 0, 0, 0, 0

cap_rule_deny_su:       db "su *", 0
                        times 64-5 db 0
                        db 4, 0, 0, 255, 0, 0, 0, 0

section .text

; ============================================================================
; Public API
; ============================================================================

; Initialize a capability policy with default rules
; rdi = profile (POLICY_*)
; rsi = pointer to cap_policy_t to initialize
; Returns: rax = 0 on success, < 0 on error
global cap_policy_init
cap_policy_init:
    ; TODO: Implement
    xor eax, eax
    ret

; Check if a tool call is allowed
; rdi = cap_policy_t*
; rsi = tool_name (null-terminated)
; rdx = tool_args (null-terminated, may be NULL)
; Returns: rax = capability flags if allowed, 0 if denied
global cap_check
cap_check:
    ; TODO: Implement
    ; 1. Normalize tool name
    ; 2. Match against rules (highest priority first)
    ; 3. Check budget
    ; 4. Return allowed capabilities or 0
    xor eax, eax
    ret

; Record an audit entry
; rdi = cap_policy_t*
; rsi = cap_audit_entry_t* to record
global cap_audit_log
cap_audit_log:
    ; TODO: Implement
    ret

; Deduct from budget
; rdi = cap_policy_t*
; rsi = budget_type (BUDGET_*)
; rdx = amount to deduct
; Returns: rax = remaining budget, < 0 if exceeded
global cap_budget_deduct
cap_budget_deduct:
    ; TODO: Implement
    xor eax, eax
    ret

; Check if a domain is in the egress allowlist
; rdi = cap_policy_t*
; rsi = domain (null-terminated)
; Returns: rax = 1 if allowed, 0 if denied
global cap_egress_check
cap_egress_check:
    ; TODO: Implement
    xor eax, eax
    ret

; ============================================================================
; Glob Matching (for rule patterns)
; ============================================================================

; Match a string against a glob pattern
; rdi = pattern
; rsi = string
; Returns: rax = 1 if match, 0 if no match
global cap_glob_match
cap_glob_match:
    ; TODO: Implement
    ; Support: * (any), ? (single char), [...] (char class)
    xor eax, eax
    ret

%endif ; CAPABILITY_INC
