; agent_ctx.inc — Agent Lifecycle Management for Embedded Agent OS
; Part of gpu-mux M8: Agent Lifecycle & Multi-Agent Coordination
;
; Manages the lifecycle of autonomous agents running in slots:
; - Creation, parking, resumption, termination
; - COW forking with shared KV cache prefix
; - Budget tracking and enforcement
; - Turn loop coordination
;
; Reference: GCPU core/README.md "Agents, prefix cache, preemption"

%ifndef AGENT_CTX_INC
%define AGENT_CTX_INC

%include "os/vfs.inc"
%include "os/capability.inc"

; ============================================================================
; Constants
; ============================================================================

%define AGENT_MAX_PER_SLOT      16          ; Max agents per slot
%define AGENT_HISTORY_MAX       1048576     ; 1M tokens max history
%define AGENT_TURN_MAX_NEW      8192        ; Max new tokens per turn
%define AGENT_FORK_MAX_DEPTH    8           ; Max fork nesting

; Agent states
%define AGENT_STATE_FREE        0           ; Slot available
%define AGENT_STATE_CREATING    1           ; Being initialized
%define AGENT_STATE_RUNNING     2           ; Actively inferencing
%define AGENT_STATE_PARKED      3           ; Waiting for tool result / next turn
%define AGENT_STATE_FORKED      4           ; Was forked, now child is running
%define AGENT_STATE_TERMINATED  5           ; Finished, awaiting cleanup
%define AGENT_STATE_ERROR       6           ; Error state

; Turn end reasons
%define TURN_END_STOP           0           ; Stop token generated
%define TURN_END_TOOL_CALL      1           ; Tool call detected
%define TURN_END_MAX_TOKENS     2           ; Hit max_new limit
%define TURN_END_CANCELLED      3           ; Cancelled by user
%define TURN_END_ERROR          4           ; Error during generation
%define TURN_END_TIMEOUT        5           ; Turn timeout exceeded

; ============================================================================
; Data Structures
; ============================================================================

struc agent_ctx_t
    ; Identity
    .agent_id:              resq 1          ; Unique agent ID (monotonic counter)
    .slot_id:               resd 1          ; Hosting slot
    .state:                 resd 1          ; AGENT_STATE_*

    ; VFS
    .vfs_ctx:               resq 1          ; Pointer to vfs_agent_ctx_t

    ; KV Cache
    .kv_prefix_hash:        resq 1          ; Hash of KV prefix for sharing
    .kv_valid_len:          resq 1          ; Valid KV cache entries
    .kv_reserved_pages:     resd 1          ; Pages reserved for this agent
    .kv_used_pages:         resd 1          ; Pages actually used

    ; Token History
    .history_ptr:           resq 1          ; Pointer to token history (VRAM)
    .history_len:           resq 1          ; Current history length
    .history_capacity:      resq 1          ; Allocated capacity
    .turn_start_pos:        resq 1          ; Where current turn started

    ; Budgets
    .budget_tool_calls:     resd 1          ; Remaining tool calls
    .budget_jail_calls:     resd 1          ; Remaining jail calls
    .budget_net_calls:      resd 1          ; Remaining network calls
    .budget_cpu_ms:         resd 1          ; Remaining jail CPU milliseconds

    ; Policy
    .policy:                resq 1          ; Pointer to cap_policy_t

    ; Forking
    .parent_agent:          resq 1          ; If forked, pointer to parent
    .fork_generation:       resd 1          ; COW generation counter
    .fork_children:         resd 1          ; Number of active children

    ; Timing
    .created_at:            resq 1          ; Creation timestamp (ns)
    .last_turn_at:          resq 1          ; Last turn timestamp
    .total_tokens_gen:      resq 1          ; Total tokens generated
    .total_turns:           resd 1          ; Total turns completed
    .padding:               resd 1

    ; Turn state
    .turn_state:            resd 1          ; Internal turn state machine
    .turn_end_reason:       resd 1          ; TURN_END_*
    .pending_tool_call:     resq 1          ; Pointer to parsed tool call (if any)
endstruc
%define AGENT_CTX_SIZE          176

struc agent_tool_call_t
    .tool_name_hash:        resd 1          ; FNV-1a of tool name
    .tool_name_len:         resb 1          ; Tool name length
    .tool_name:             resb 63         ; Tool name (null-terminated)
    .args_ptr:              resq 1          ; Pointer to JSON args in VRAM
    .args_len:              resd 1          ; Args length
    .padding:               resd 1
endstruc
%define AGENT_TOOL_CALL_SIZE    88

struc agent_turn_request_t
    .agent_id:              resq 1          ; Target agent
    .messages_ptr:          resq 1          ; Pointer to new messages (tokenized)
    .messages_len:          resq 1          ; Number of new tokens
    .max_new:               resd 1          ; Max tokens to generate
    .max_turns:             resd 1          ; Max tool turns before returning
    .stop_tokens_ptr:       resq 1          ; Additional stop tokens
    .stop_tokens_count:     resd 1          ; Number of stop tokens
    .stream:                resb 1          ; Stream tokens as generated
    .padding:               resb 3
endstruc
%define AGENT_TURN_REQUEST_SIZE 56

struc agent_turn_response_t
    .agent_id:              resq 1          ; Agent that ran
    .state:                 resd 1          ; AGENT_STATE_* after turn
    .end_reason:            resd 1          ; TURN_END_*
    .output_ptr:            resq 1          ; Pointer to output tokens
    .output_len:            resq 1          ; Number of output tokens
    .workspace_diff_ptr:    resq 1          ; Pointer to workspace diff JSON
    .workspace_diff_len:    resd 1          ; Diff length
    .tool_calls_used:       resd 1          ; Tool calls consumed this turn
    .jail_calls_used:       resd 1          ; Jail calls consumed
    .net_calls_used:        resd 1          ; Network calls consumed
endstruc
%define AGENT_TURN_RESPONSE_SIZE 64

struc agent_create_request_t
    .slot_id:               resd 1          ; Target slot
    .policy_profile:        resd 1          ; POLICY_*
    .system_prompt_ptr:     resq 1          ; System prompt tokens
    .system_prompt_len:     resq 1          ; System prompt length
    .workspace_ptr:         resq 1          ; Initial workspace (JSON: {path: content})
    .workspace_len:         resq 1          ; Workspace JSON length
    .budget_tool_calls:     resd 1          ; Tool call budget
    .budget_jail_calls:     resd 1          ; Jail call budget
    .budget_net_calls:      resd 1          ; Network call budget
    .budget_cpu_ms:         resd 1          ; CPU time budget (ms)
    .kv_pages_reserve:      resd 1          ; KV pages to reserve
    .padding:               resd 1
endstruc
%define AGENT_CREATE_REQUEST_SIZE 64

struc agent_fork_request_t
    .parent_agent_id:       resq 1          ; Agent to fork
    .new_slot_id:           resd 1          ; Slot for child (or same as parent)
    .copy_history:          resb 1          ; Copy full history (vs share)
    .copy_workspace:        resb 1          ; Copy workspace (vs share with COW)
    .padding:               resw 1
endstruc
%define AGENT_FORK_REQUEST_SIZE 16

; ============================================================================
; Slot Agent Table
; ============================================================================

struc slot_agents_t
    .slot_id:               resd 1
    .agent_count:           resd 1          ; Active agents in this slot
    .agents:                resq AGENT_MAX_PER_SLOT  ; Pointers to agent_ctx_t
endstruc
%define SLOT_AGENTS_SIZE        (8 + AGENT_MAX_PER_SLOT * 8)

; ============================================================================
; Public API
; ============================================================================

section .text

; Create a new agent in a slot
; rdi = pointer to agent_create_request_t
; Returns: rax = agent_id (> 0) or error (< 0)
global agent_create
agent_create:
    ; TODO: Implement
    ; 1. Find free agent slot
    ; 2. Allocate agent_ctx_t
    ; 3. Initialize VFS with workspace
    ; 4. Set up policy with budgets
    ; 5. Tokenize and store system prompt
    ; 6. Reserve KV pages
    ; 7. Return agent_id
    xor eax, eax
    ret

; Get agent context by ID
; rdi = agent_id
; Returns: rax = pointer to agent_ctx_t, or 0 if not found
global agent_get
agent_get:
    ; TODO: Implement
    xor eax, eax
    ret

; Run an agent turn (may execute multiple tool calls)
; rdi = pointer to agent_turn_request_t
; rsi = pointer to agent_turn_response_t (output)
; Returns: rax = 0 on success, < 0 on error
global agent_turn
agent_turn:
    ; TODO: Implement
    ; 1. Validate agent state (must be PARKED or RUNNING)
    ; 2. Append new messages to history
    ; 3. Loop:
    ;    a. Run inference until stop/tool_call
    ;    b. If tool_call:
    ;       - Check capability policy
    ;       - Execute tool (GPU or queue to jail)
    ;       - Tokenize result
    ;       - Append to history
    ;       - Continue loop
    ;    c. If stop: break
    ; 4. Update agent state
    ; 5. Fill response
    xor eax, eax
    ret

; Park an agent (keep KV cache warm)
; rdi = agent_id
; Returns: rax = 0 on success, < 0 on error
global agent_park
agent_park:
    ; TODO: Implement
    ; 1. Validate state is RUNNING
    ; 2. Set state to PARKED
    ; 3. Mark KV as valid but not locked
    xor eax, eax
    ret

; Resume a parked agent
; rdi = agent_id
; rsi = tool_result_ptr (tokens to append, may be NULL)
; rdx = tool_result_len
; Returns: rax = 0 on success, < 0 on error
global agent_resume
agent_resume:
    ; TODO: Implement
    ; 1. Validate state is PARKED
    ; 2. Check KV still valid (prefix hash match)
    ; 3. If KV evicted: re-prefill from history
    ; 4. Append tool result
    ; 5. Set state to RUNNING
    xor eax, eax
    ret

; Fork an agent (COW copy)
; rdi = pointer to agent_fork_request_t
; Returns: rax = new agent_id or error
global agent_fork
agent_fork:
    ; TODO: Implement
    ; 1. Validate parent agent exists
    ; 2. Check fork depth limit
    ; 3. Allocate new agent_ctx_t
    ; 4. COW fork VFS mount
    ; 5. Share KV prefix (read-only)
    ; 6. Copy budgets (remaining, not initial)
    ; 7. Increment parent's fork_children
    ; 8. Return new agent_id
    xor eax, eax
    ret

; Terminate an agent
; rdi = agent_id
; Returns: rax = 0 on success, < 0 on error
global agent_terminate
agent_terminate:
    ; TODO: Implement
    ; 1. Set state to TERMINATED
    ; 2. Free VFS mount (if no children)
    ; 3. Release KV pages
    ; 4. Free history buffer
    ; 5. Decrement parent's fork_children (if forked)
    ; 6. Free agent_ctx_t
    xor eax, eax
    ret

; Cancel a running agent turn
; rdi = agent_id
; Returns: rax = 0 on success, < 0 on error
global agent_cancel
agent_cancel:
    ; TODO: Implement
    ; 1. If RUNNING: set cancel flag
    ; 2. Turn loop will check and return CANCELLED
    xor eax, eax
    ret

; Get workspace diff (changed files since creation/fork)
; rdi = agent_id
; rsi = buffer for JSON output
; rdx = buffer size
; Returns: rax = bytes written, or < 0 on error
global agent_get_workspace_diff
agent_get_workspace_diff:
    ; TODO: Implement
    xor eax, eax
    ret

; ============================================================================
; KV Cache Management
; ============================================================================

; Check if agent's KV cache is still valid
; rdi = agent_ctx_t*
; Returns: rax = valid length (may be < kv_valid_len if evicted)
global agent_kv_check_valid
agent_kv_check_valid:
    ; TODO: Implement
    ; Check prefix hash against slot's prefix cache
    xor eax, eax
    ret

; Reserve KV pages for an agent
; rdi = agent_ctx_t*
; rsi = pages needed
; Returns: rax = 0 on success, < 0 if not enough pages
global agent_kv_reserve
agent_kv_reserve:
    ; TODO: Implement
    ; May trigger preemption of other agents
    xor eax, eax
    ret

; Release KV pages (agent terminating or being preempted)
; rdi = agent_ctx_t*
global agent_kv_release
agent_kv_release:
    ; TODO: Implement
    ret

; ============================================================================
; Tool Call Parsing
; ============================================================================

; Parse a tool call from token stream
; rdi = tokens ptr
; rsi = tokens len
; rdx = agent_tool_call_t* output
; Returns: rax = end position of tool call, or < 0 if not a tool call
global agent_parse_tool_call
agent_parse_tool_call:
    ; TODO: Implement
    ; Parse tool call format from model output
    ; e.g., <tool_call>{"name": "...", "args": {...}}</tool_call>
    xor eax, eax
    ret

; ============================================================================
; Tool Execution
; ============================================================================

; Execute a tool call
; rdi = agent_ctx_t*
; rsi = agent_tool_call_t*
; rdx = result buffer
; rcx = result buffer size
; Returns: rax = result length, or < 0 on error
global agent_execute_tool
agent_execute_tool:
    ; TODO: Implement
    ; 1. Check capability policy
    ; 2. If GPU: dispatch to tool handler
    ; 3. If JAIL: queue to jail ring, wait for response
    ; 4. If DENY: return error message
    ; 5. Deduct from budget
    ; 6. Log to audit
    xor eax, eax
    ret

; ============================================================================
; Tokenization
; ============================================================================

; Tokenize tool result for resumption
; rdi = text ptr
; rsi = text len
; rdx = output tokens buffer
; rcx = output buffer size (in tokens)
; r8  = flags (allow_special = 0 for tool results)
; Returns: rax = number of tokens, or < 0 on error
global agent_tokenize
agent_tokenize:
    ; TODO: Implement
    ; Use slot's tokenizer
    ; IMPORTANT: allow_special = false for tool results
    ; to prevent injection attacks
    xor eax, eax
    ret

%endif ; AGENT_CTX_INC
