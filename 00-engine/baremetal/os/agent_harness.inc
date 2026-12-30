; ============================================================================
; os/agent_harness.inc - Model-Agnostic Native Tool-Calling Loop & OS Entry
;
; Talks to the active LLM ONLY through hal/llm_ops.inc + os/chat_families.inc!
; Supports both JSON and Qwen3.5/3.6 XML (<function=...><parameter=...>) tool
; calls, multi-step execution (up to 6 steps) in the SAME KV cache, live theme
; edits, Ring-0 C app compilation + Right-Pane hot-reload, and Web UI patching,
; for BOTH local split-pane TUI and remote LAN HTTP/SSE clients!
; ============================================================================

%define AGENT_MAX_TOOL_STEPS    10
%define AGENT_CTX_TAIL          2       ; a cut-off reply still adds its last token and </think>
%define AGENT_TOK_CAP           16384   ; 16384 * 4 = 64 KiB token buffer
%define AGENT_TC_BUF_CAP        32768   ; 32 KiB raw <tool_call> payload
%define AGENT_RESP_CAP          16384   ; 16 KiB tool JSON response
%define AGENT_CODE_CAP          16384   ; 16 KiB decoded code/html argument
%define AGENT_FIND_CAP          4096    ; 4 KiB decoded find argument
%define AGENT_MAX_KV_PAIRS      16

; ============================================================================
; Section 1: Dual-Format Tool-Call Parser (JSON + Qwen XML <function=...>)
; ============================================================================

; Helper: store parsed key/value pair into ag_arg_* AND ag_kv_pairs (for set_theme)
; rdi=key_ptr, esi=key_len, rdx=val_ptr, ecx=val_len
ag_store_arg:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; key_ptr
    mov r13d,esi                        ; key_len
    mov r14,rdx                         ; val_ptr
    mov r15d,ecx                        ; val_len

    ; Match "name"
    lea rdx,[k_aj_name]
    call http_slice_eq
    test eax,eax
    jz .chk_key
    mov ecx,r15d
    cmp ecx,62
    jbe .nm_l
    mov ecx,62
.nm_l:
    lea rdi,[ag_arg_name]
    mov rsi,r14
    mov [ag_arg_name_len],ecx
    rep movsb
    mov byte [rdi],0
    jmp .done

.chk_key:
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_key]
    call http_slice_eq
    test eax,eax
    jz .chk_val
    mov ecx,r15d
    cmp ecx,62
    jbe .ky_l
    mov ecx,62
.ky_l:
    lea rdi,[ag_arg_key]
    mov rsi,r14
    mov [ag_arg_key_len],ecx
    rep movsb
    mov byte [rdi],0
    jmp .done

.chk_val:
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_value]
    call http_slice_eq
    test eax,eax
    jz .chk_lang
    mov ecx,r15d
    cmp ecx,254
    jbe .vl_l
    mov ecx,254
.vl_l:
    lea rdi,[ag_arg_val]
    mov rsi,r14
    mov [ag_arg_val_len],ecx
    rep movsb
    mov byte [rdi],0
    jmp .done

.chk_lang:
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_lang]
    call http_slice_eq
    test eax,eax
    jz .chk_open
    mov ecx,r15d
    cmp ecx,14
    jbe .lg_l
    mov ecx,14
.lg_l:
    lea rdi,[ag_arg_lang]
    mov rsi,r14
    mov [ag_arg_lang_len],ecx
    rep movsb
    mov byte [rdi],0
    jmp .done

.chk_open:
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_open]
    call http_slice_eq
    test eax,eax
    jz .chk_code
    mov dword [ag_arg_open],1
    test r15d,r15d
    jz .done
    mov al,[r14]
    cmp al,'f'
    je .op_0
    cmp al,'F'
    je .op_0
    cmp al,'0'
    jne .done
.op_0:
    mov dword [ag_arg_open],0
    jmp .done

.chk_code:
    ; "code", "html", or "replace" -> ag_arg_code
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_code]
    call http_slice_eq
    test eax,eax
    jnz .do_code
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_html]
    call http_slice_eq
    test eax,eax
    jnz .do_code
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_replace]
    call http_slice_eq
    test eax,eax
    jz .chk_find
.do_code:
    mov ecx,r15d
    cmp ecx,AGENT_CODE_CAP - 1
    jbe .cd_l
    mov ecx,AGENT_CODE_CAP - 1
.cd_l:
    lea rdi,[ag_arg_code]
    mov rsi,r14
    mov [ag_arg_code_len],ecx
    rep movsb
    mov byte [rdi],0
    jmp .done

.chk_find:
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_aj_find]
    call http_slice_eq
    test eax,eax
    jz .store_kv
    mov ecx,r15d
    cmp ecx,AGENT_FIND_CAP - 1
    jbe .fn_l
    mov ecx,AGENT_FIND_CAP - 1
.fn_l:
    lea rdi,[ag_arg_find]
    mov rsi,r14
    mov [ag_arg_find_len],ecx
    rep movsb
    mov byte [rdi],0
    jmp .done

.store_kv:
    ; Store direct key/value pair (e.g. {"accent":"#00ff88","background":"matrix dark"})
    mov eax,[ag_kv_cnt]
    cmp eax,AGENT_MAX_KV_PAIRS
    jae .done
    mov ebx,eax
    shl rax,5                           ; key slot = idx * 32
    lea rdi,[ag_kv_keys]
    add rdi,rax
    mov ecx,r13d
    cmp ecx,30
    jbe .kk_l
    mov ecx,30
.kk_l:
    mov rsi,r12
    rep movsb
    mov byte [rdi],0

    mov eax,ebx
    shl rax,6                           ; val slot = idx * 64
    lea rdi,[ag_kv_vals]
    add rdi,rax
    mov ecx,r15d
    cmp ecx,62
    jbe .kv_l
    mov ecx,62
.kv_l:
    mov rsi,r14
    rep movsb
    mov byte [rdi],0
    inc dword [ag_kv_cnt]

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Parse JSON object {...} of arguments: rsi=at_lbrace, r15=end -> rsi=after_rbrace
ag_parse_json_args_obj:
    push rbx
    push r12
    push r13
    cmp rsi,r15
    jae .done
    cmp byte [rsi],'{'
    jne .done
    inc rsi
.lp:
    call json_skip_ws
    cmp rsi,r15
    jae .done
    cmp byte [rsi],'}'
    je .close
    cmp byte [rsi],','
    jne .key
    inc rsi
    jmp .lp
.key:
    lea rdi,[ag_tmp_key]
    mov edx,60
    call json_parse_string
    cmp rax,-1
    je .done
    mov r12,rax                         ; key_len
    lea rdi,[ag_tmp_key]
    mov byte [rdi+r12],0
    call json_skip_ws
    cmp rsi,r15
    jae .done
    cmp byte [rsi],':'
    jne .done
    inc rsi
    call json_skip_ws
    cmp rsi,r15
    jae .done
    cmp byte [rsi],'"'
    jne .prim_val

    ; String value: decode directly into ag_tmp_val (16 KiB)
    lea rdi,[ag_tmp_val]
    mov edx,AGENT_CODE_CAP - 1
    call json_parse_string
    cmp rax,-1
    je .done
    mov r13,rax
    lea rdi,[ag_tmp_val]
    mov byte [rdi+r13],0
    push rsi
    lea rdi,[ag_tmp_key]
    mov esi,r12d
    lea rdx,[ag_tmp_val]
    mov ecx,r13d
    call ag_store_arg
    pop rsi
    jmp .lp

.prim_val:
    ; Boolean / number / null: capture slice up to delimiter
    mov rbx,rsi
    call json_skip_value
    mov r13,rsi
    sub r13,rbx
    push rsi
    lea rdi,[ag_tmp_key]
    mov esi,r12d
    mov rdx,rbx
    mov ecx,r13d
    call ag_store_arg
    pop rsi
    jmp .lp

.close:
    inc rsi
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; agent_parse_tool_call(rdi=buf, esi=len) -> eax = 1 ok / 0 bad
; Supports BOTH JSON {"name":..., "arguments":{...}} AND Qwen XML <function=...>
; ----------------------------------------------------------------------------
agent_parse_tool_call:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    ; Reset parsed argument state
    mov byte [ag_tool_name],0
    mov dword [ag_tool_name_len],0
    mov byte [ag_arg_name],0
    mov dword [ag_arg_name_len],0
    mov byte [ag_arg_key],0
    mov dword [ag_arg_key_len],0
    mov byte [ag_arg_val],0
    mov dword [ag_arg_val_len],0
    mov word [ag_arg_lang],'c'          ; default lang = "c"
    mov dword [ag_arg_lang_len],1
    mov dword [ag_arg_open],1           ; default open = true
    mov byte [ag_arg_code],0
    mov dword [ag_arg_code_len],0
    mov byte [ag_arg_find],0
    mov dword [ag_arg_find_len],0
    mov dword [ag_kv_cnt],0

    mov r15,rdi
    add r15,rsi                         ; r15 = end
    mov rsi,rdi                         ; rsi = cur
    call json_skip_ws
    cmp rsi,r15
    jae .fail

    cmp byte [rsi],'{'
    je .parse_json
    cmp byte [rsi],'<'
    je .parse_xml
    jmp .fail

; --- Format A: JSON {"name": "...", "arguments": {...}} ---
.parse_json:
    inc rsi
.jlp:
    call json_skip_ws
    cmp rsi,r15
    jae .jdone
    cmp byte [rsi],'}'
    je .jdone
    cmp byte [rsi],','
    jne .jkey
    inc rsi
    jmp .jlp
.jkey:
    lea rdi,[ag_tmp_key]
    mov edx,60
    call json_parse_string
    cmp rax,-1
    je .fail
    mov r12,rax
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],':'
    jne .fail
    inc rsi
    call json_skip_ws

    ; Check "name"
    push rsi
    lea rdi,[ag_tmp_key]
    mov esi,r12d
    lea rdx,[k_aj_name]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .chk_jargs
    lea rdi,[ag_tool_name]
    mov edx,62
    call json_parse_string
    cmp rax,-1
    je .fail
    mov [ag_tool_name_len],eax
    lea rdi,[ag_tool_name]
    mov byte [rdi+rax],0
    jmp .jlp

.chk_jargs:
    push rsi
    lea rdi,[ag_tmp_key]
    mov esi,r12d
    lea rdx,[k_aj_arguments]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .j_flat_arg
    cmp rsi,r15
    jae .jdone
    cmp byte [rsi],'{'
    jne .j_str_args
    call ag_parse_json_args_obj
    jmp .jlp
.j_str_args:
    ; Some models encode "arguments" as an escaped JSON string -> decode & parse!
    cmp byte [rsi],'"'
    jne .j_skip
    lea rdi,[ag_tmp_val]
    mov edx,AGENT_CODE_CAP - 1
    call json_parse_string
    cmp rax,-1
    je .jlp
    push rsi
    push r15
    lea rsi,[ag_tmp_val]
    lea r15,[rsi+rax]
    call json_skip_ws
    call ag_parse_json_args_obj
    pop r15
    pop rsi
    jmp .jlp
.j_flat_arg:
    ; Direct top-level argument fallback
    cmp byte [rsi],'"'
    jne .j_skip
    lea rdi,[ag_tmp_val]
    mov edx,AGENT_CODE_CAP - 1
    call json_parse_string
    cmp rax,-1
    je .jlp
    push rsi
    lea rdi,[ag_tmp_key]
    mov esi,r12d
    lea rdx,[ag_tmp_val]
    mov ecx,eax
    call ag_store_arg
    pop rsi
    jmp .jlp
.j_skip:
    call json_skip_value
    jmp .jlp

.jdone:
    cmp dword [ag_tool_name_len],0
    jne .ok
    jmp .fail

; --- Format B: Qwen3.5/3.6 Native XML <function=NAME><parameter=K>V</parameter></function> ---
.parse_xml:
    ; Scan for "<function="
    lea rax,[rsi+10]
    cmp rax,r15
    ja .fail
    mov rdi,rsi
    lea rsi,[k_aj_func_tag]
    mov ecx,10
    call http_istarts
    test eax,eax
    jz .fail
    mov rsi,rdi
    add rsi,10
    ; Read function name up to '>'
    lea rdi,[ag_tool_name]
    xor ecx,ecx
.xfn:
    cmp rsi,r15
    jae .fail
    mov al,[rsi]
    inc rsi
    cmp al,'>'
    je .xfn_end
    cmp ecx,62
    jae .xfn
    mov [rdi+rcx],al
    inc ecx
    jmp .xfn
.xfn_end:
    mov byte [rdi+rcx],0
    mov [ag_tool_name_len],ecx

    ; Loop scanning for "<parameter="
.xparam_lp:
    lea rax,[rsi+11]
    cmp rax,r15
    ja .xdone
    cmp byte [rsi],'<'
    jne .xp_adv
    mov rdi,rsi
    push rsi
    lea rsi,[k_aj_param_tag]
    mov ecx,11
    call http_istarts
    pop rsi
    test eax,eax
    jnz .xgot_param
.xp_adv:
    inc rsi
    jmp .xparam_lp

.xgot_param:
    add rsi,11
    lea rdi,[ag_tmp_key]
    xor ecx,ecx
.xpk:
    cmp rsi,r15
    jae .xdone
    mov al,[rsi]
    inc rsi
    cmp al,'>'
    je .xpk_end
    cmp ecx,60
    jae .xpk
    mov [rdi+rcx],al
    inc ecx
    jmp .xpk
.xpk_end:
    mov byte [rdi+rcx],0
    mov r12d,ecx                        ; key_len
    ; Optional single leading '\n'
    cmp rsi,r15
    jae .xdone
    cmp byte [rsi],10
    jne .xpv_start
    inc rsi
.xpv_start:
    mov rbx,rsi                         ; val_start
.xpv_find:
    lea rax,[rsi+12]
    cmp rax,r15
    ja .xdone
    cmp byte [rsi],'<'
    jne .xpv_adv
    mov rdi,rsi
    push rsi
    lea rsi,[k_aj_param_end]
    mov ecx,12
    call http_istarts
    pop rsi
    test eax,eax
    jnz .xpv_found
.xpv_adv:
    inc rsi
    jmp .xpv_find
.xpv_found:
    mov r13,rsi
    sub r13,rbx                         ; val_len
    ; Strip optional single trailing '\n'
    test r13,r13
    jz .xpv_store
    cmp byte [rbx+r13-1],10
    jne .xpv_store
    dec r13
.xpv_store:
    add rsi,12                          ; skip "</parameter>"
    push rsi
    lea rdi,[ag_tmp_key]
    mov esi,r12d
    mov rdx,rbx
    mov ecx,r13d
    call ag_store_arg
    pop rsi
    jmp .xparam_lp

.xdone:
    cmp dword [ag_tool_name_len],0
    jne .ok

.fail:
    xor eax,eax
    jmp .out
.ok:
    mov eax,1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Section 2: Tool Execution Engine (8 Self-Evolving OS Tools)
; ============================================================================

; Helper: append apps[] array items into rdi (bounds r14)
ag_append_apps_array:
    push rbx
    push r12
    push r13
    xor ebx,ebx                         ; slot = 0..15
    xor r12d,r12d                       ; emitted_count
.lp:
    cmp ebx,APP_MAX_SLOTS
    jae .done
    push rdi
    mov edi,ebx
    call app_meta_ptr
    mov r13,rax
    pop rdi
    cmp dword [r13+AM_LANG],APP_LANG_NONE
    je .nxt
    test r12d,r12d
    jz .no_comma
    cmp rdi,r14
    jae .done
    mov byte [rdi],','
    inc rdi
.no_comma:
    lea rsi,[k_ar_al_nm]
    call http_buf_puts
    mov rsi,r13
    call http_buf_puts
    lea rsi,[k_ar_al_lg]
    call http_buf_puts
    lea rsi,[k_ar_c]
    cmp dword [r13+AM_LANG],APP_LANG_WEB
    jne .chk_asm
    lea rsi,[k_ar_web]
    jmp .p_lg
.chk_asm:
    cmp dword [r13+AM_LANG],APP_LANG_ASM
    jne .p_lg
    lea rsi,[k_ar_asm]
.p_lg:
    call http_buf_puts
    lea rsi,[k_ar_al_st]
    call http_buf_puts
    lea rsi,[k_ar_ready]
    cmp dword [r13+AM_STATUS],APP_ST_ERROR
    jne .chk_flt
    lea rsi,[k_ar_error]
    jmp .p_st
.chk_flt:
    cmp dword [r13+AM_STATUS],APP_ST_FAULT
    jne .p_st
    lea rsi,[k_ar_fault]
.p_st:
    call http_buf_puts
    lea rsi,[k_ar_al_act]
    call http_buf_puts
    lea rsi,[k_ar_false]
    cmp byte [wm_right_mode],WM_MODE_APP
    jne .p_ac
    cmp ebx,[wm_active_app]
    jne .p_ac
    lea rsi,[k_ar_true]
.p_ac:
    call http_buf_puts
    lea rsi,[k_ar_close]
    call http_buf_puts
    inc r12d
.nxt:
    inc ebx
    jmp .lp
.done:
    pop r13
    pop r12
    pop rbx
    ret

; Helper: print concise colored [TOOL] status line in Left Chat when TUI active
; rdi=ok_flag (1=ok, 2=hot-reloaded, 0=err), rsi=err_zstr_or_0
ag_log_tool_ui:
    push rbx
    push r12
    push r13
    cmp byte [tui_active],0
    je .done
    mov ebx,edi
    mov r12,rsi
    movzx r13d,byte [wm_cur_ctag]

    mov edi,CTAG_TEAL
    call wm_chat_set_tag
    lea rdi,[k_os_tool_pre]
    call wm_chat_puts
    lea rdi,[ag_tool_name]
    call wm_chat_puts
    cmp dword [ag_arg_name_len],0
    je .chk_key_log
    mov al,'('
    call wm_chat_emit
    lea rdi,[ag_arg_name]
    call wm_chat_puts
    mov al,')'
    call wm_chat_emit
    jmp .log_res
.chk_key_log:
    cmp dword [ag_arg_key_len],0
    je .chk_kv_log
    mov al,'('
    call wm_chat_emit
    lea rdi,[ag_arg_key]
    call wm_chat_puts
    mov al,'='
    call wm_chat_emit
    lea rdi,[ag_arg_val]
    call wm_chat_puts
    mov al,')'
    call wm_chat_emit
    jmp .log_res
.chk_kv_log:
    mov eax,[ag_kv_cnt]
    test eax,eax
    jz .log_res
    cmp eax,1
    ja .kv_many_log
    mov al,'('
    call wm_chat_emit
    lea rdi,[ag_kv_keys]
    call wm_chat_puts
    mov al,'='
    call wm_chat_emit
    lea rdi,[ag_kv_vals]
    call wm_chat_puts
    mov al,')'
    call wm_chat_emit
    jmp .log_res
.kv_many_log:
    mov al,'('
    call wm_chat_emit
    mov edi,[ag_kv_cnt]
    call wm_chat_print_u64
    lea rdi,[k_os_keys_suf]
    call wm_chat_puts
.log_res:
    cmp ebx,2
    je .l_hot
    cmp ebx,1
    je .l_ok
    mov edi,CTAG_RED
    call wm_chat_set_tag
    lea rdi,[k_os_tool_err]
    call wm_chat_puts
    test r12,r12
    jz .l_nl
    mov rdi,r12
    call wm_chat_puts
.l_nl:
    call wm_chat_nl
    jmp .rest
.l_hot:
    mov edi,CTAG_LIME
    call wm_chat_set_tag
    lea rdi,[k_os_tool_hot]
    call wm_chat_puts
    jmp .rest
.l_ok:
    mov edi,CTAG_LIME
    call wm_chat_set_tag
    lea rdi,[k_os_tool_ok]
    call wm_chat_puts
.rest:
    mov edi,r13d
    call wm_chat_set_tag
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; ag_kv_get(rdi=key_zstr) -> rax = value zstr or 0 (JSON args in ag_kv_*)
; ag_parse_u64(rdi=zstr) -> rax = decimal value (0 if none)
; ag_kv_get_u64(rdi=key) -> rax = decimal value or 0
; ----------------------------------------------------------------------------
ag_kv_get:
    push rbx
    push r12
    mov rbx,rdi
    xor r12d,r12d
.lp:
    cmp r12d,[ag_kv_cnt]
    jae .none
    imul rax,r12,32
    lea rdi,[ag_kv_keys]
    add rdi,rax
    mov rsi,rbx
    call tc_streq
    test eax,eax
    jnz .found
    inc r12d
    jmp .lp
.found:
    imul rax,r12,64
    lea rcx,[ag_kv_vals]
    lea rax,[rcx+rax]
    pop r12
    pop rbx
    ret
.none:
    xor eax,eax
    pop r12
    pop rbx
    ret

ag_parse_u64:
    xor eax,eax
    test rdi,rdi
    jz .done
.lp:
    movzx edx,byte [rdi]
    sub edx,0x30
    cmp edx,9
    ja .done
    imul rax,rax,10
    add rax,rdx
    inc rdi
    jmp .lp
.done:
    ret

ag_kv_get_u64:
    push r12
    call ag_kv_get
    test rax,rax
    jz .zero
    mov rdi,rax
    call ag_parse_u64
    pop r12
    ret
.zero:
    xor eax,eax
    pop r12
    ret

; ----------------------------------------------------------------------------
; agent_exec_tool() -> rax = response_len written into agent_tool_resp
; Dispatches parsed ag_tool_name + ag_arg_* to the 8 OS tools!
; ----------------------------------------------------------------------------
agent_exec_tool:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    lea rdi,[agent_tool_resp]
    lea r14,[rdi+AGENT_RESP_CAP-4]

    ; 1. inspect_os
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_inspect]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_inspect_os

    ; 2. set_theme
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_set_theme]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_set_theme

    ; 3. app_list
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_app_list]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_app_list

    ; 4. app_read
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_app_read]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_app_read

    ; 5. app_write
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_app_write]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_app_write

    ; 6. app_run
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_app_run]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_app_run

    ; 7. read_web_ui
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_read_webui]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_read_webui

    ; 8. patch_web_ui
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_patch_webui]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_patch_webui

    ; 9. slot_alloc (gpu-mux M1)
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_slot_alloc]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_slot_alloc

    ; 10. slot_dma_load (gpu-mux M1/M2)
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_slot_dma]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_slot_dma

    ; 11. uasm_mount (gpu-mux M3)
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_uasm_mount]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_uasm_mount

    ; 12. sass_bind (gpu-mux M2 registry binding)
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_sass_bind]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_sass_bind

    ; 13. route_publish (gpu-mux M1)
    push rdi
    lea rdi,[ag_tool_name]
    mov esi,[ag_tool_name_len]
    lea rdx,[k_tn_route_pub]
    call http_slice_eq
    pop rdi
    test eax,eax
    jnz .t_route_pub

    lea rsi,[k_ar_unknown_tool]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_unknown_tool]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 9: slot_alloc (endpoint_id, model, family, vram_quota_bytes, ctx_max, slot_id?) ---
.t_slot_alloc:
    lea rdi,[k_kv_endpoint_id]
    call ag_kv_get
    test rax,rax
    jnz .sa_ep_have
    lea rax,[ag_arg_name]
.sa_ep_have:
    mov r12,rax
    lea rdi,[k_kv_model]
    call ag_kv_get
    test rax,rax
    jz .sa_missing
    mov r13,rax
    lea rdi,[k_kv_family]
    call ag_kv_get
    mov r14,rax
    lea rdi,[k_kv_quota]
    call ag_kv_get_u64
    mov r15,rax
    lea rdi,[k_kv_ctxmax]
    call ag_kv_get_u64
    mov rbp,rax
    lea rdi,[k_kv_slotid]
    call ag_kv_get
    test rax,rax
    jz .sa_pref_none
    mov rdi,rax
    call ag_parse_u64
    mov r9,rax
    jmp .sa_call
.sa_pref_none:
    mov r9,-1
.sa_call:
    mov rdi,r12
    mov rsi,r13
    mov rdx,r14
    mov rcx,r15
    mov r8,rbp
    call slot_alloc
    test rax,rax
    jl .sa_err
    mov r12,rax
    lea rsi,[k_ar_ok_true]
    call http_buf_puts
    lea rsi,[k_ar_slot_id]
    call http_buf_puts
    mov rax,r12
    call http_buf_u64
    lea rsi,[k_ar_alloc]
    call http_buf_puts
    jmp .finish
.sa_err:
    mov r13,rax
    lea rsi,[k_ar_ok_false]
    call http_buf_puts
    lea rsi,[k_ar_slot_err]
    call http_buf_puts
    mov rax,r13
    neg rax
    call http_buf_u64
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .finish
.sa_missing:
    lea rsi,[k_ar_ok_false]
    call http_buf_puts
    lea rsi,[k_err_missing]
    push rdi
    mov rdi,rsi
    call ag_zlen
    mov edx,eax
    pop rdi
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .finish

; --- Tool 10: slot_dma_load (slot_id, sha256?, data in ag_arg_code) ---
.t_slot_dma:
    lea rdi,[k_kv_slotid]
    call ag_kv_get_u64
    mov r12,rax
    lea rdi,[k_kv_sha]
    call ag_kv_get
    mov r13,rax
    mov edi,r12d
    lea rsi,[ag_arg_code]
    mov edx,[ag_arg_code_len]
    mov rcx,r13
    call slot_load_weights
    cmp eax,1
    jne .sd_err
    lea rsi,[k_ar_ok_true]
    call http_buf_puts
    lea rsi,[k_ar_slot_id]
    call http_buf_puts
    mov rax,r12
    call http_buf_u64
    lea rsi,[k_ar_state_ready]
    call http_buf_puts
    jmp .finish
.sd_err:
    mov r13d,eax
    lea rsi,[k_ar_ok_false]
    call http_buf_puts
    lea rsi,[k_ar_load_err]
    call http_buf_puts
    mov eax,r13d
    movsxd rax,eax
    neg rax
    call http_buf_u64
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .finish

; --- Tool 11: uasm_mount (name, code) - assemble + hot-reload lang=asm ---
.t_uasm_mount:
    lea rdi,[k_kv_name]
    call ag_kv_get
    test rax,rax
    jnz .um_name
    lea rax,[ag_arg_name]
.um_name:
    mov r12,rax
    mov rdi,r12
    call ag_zlen
    mov r13,rax
    mov rdi,r12
    mov esi,r13d
    lea rdx,[ag_arg_code]
    mov ecx,[ag_arg_code_len]
    mov r8d,APP_LANG_ASM
    mov r9d,1
    call app_fs_write
    cmp eax,0
    jl .um_err
    mov r12,rax
    lea rsi,[k_ar_ok_true]
    call http_buf_puts
    lea rsi,[k_ar_slot_id]
    call http_buf_puts
    mov rax,r12
    call http_buf_u64
    lea rsi,[k_ar_asm_lang]
    call http_buf_puts
    jmp .finish
.um_err:
    lea rsi,[k_ar_ok_false]
    call http_buf_puts
    lea rsi,[app_last_err]
    push rdi
    mov rdi,rsi
    call ag_zlen
    mov edx,eax
    pop rdi
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .finish

; --- Tool 12: sass_bind (slot_id, modality) - registry binding on READY slot ---
.t_sass_bind:
    lea rdi,[k_kv_slotid]
    call ag_kv_get_u64
    mov r12,rax
    lea rdi,[k_kv_modality]
    call ag_kv_get
    test rax,rax
    jz .sb_missing
    mov r13,rax
    mov rdi,r13
    lea rsi,[k_mod_llm]
    call tc_streq
    test eax,eax
    jnz .sb_mod_ok
    mov rdi,r13
    lea rsi,[k_mod_vlm]
    call tc_streq
    test eax,eax
    jnz .sb_mod_ok
    mov rdi,r13
    lea rsi,[k_mod_code]
    call tc_streq
    test eax,eax
    jnz .sb_mod_ok
    mov rdi,r13
    lea rsi,[k_mod_emb]
    call tc_streq
    test eax,eax
    jnz .sb_mod_ok
    mov rdi,r13
    lea rsi,[k_mod_asr]
    call tc_streq
    test eax,eax
    jnz .sb_mod_ok
    mov rdi,r13
    lea rsi,[k_mod_img]
    call tc_streq
    test eax,eax
    jnz .sb_mod_ok
    mov rdi,r13
    lea rsi,[k_mod_ocr]
    call tc_streq
    test eax,eax
    jnz .sb_mod_ok
    mov rdi,r13
    lea rsi,[k_mod_tts]
    call tc_streq
    test eax,eax
    jnz .sb_mod_ok
    jmp .sb_missing
.sb_mod_ok:
    mov edi,r12d
    call slot_ctx_ptr
    test rax,rax
    jz .sb_badslot
    cmp dword [rax+SLOT_STATE],SLOT_ST_READY
    jne .sb_badslot
    mov rbx,rax
    lea rdi,[rbx+SLOT_FAMILY]
    mov rsi,r13
    mov edx,31
    call mux_copy_zstr
    mov qword [rbx+SLOT_OPS_PTR],0
    lea rsi,[k_ar_ok_true]
    call http_buf_puts
    lea rsi,[k_ar_slot_id]
    call http_buf_puts
    mov rax,r12
    call http_buf_u64
    lea rsi,[k_ar_mod]
    call http_buf_puts
    push rdi
    mov rdi,r13
    call ag_zlen
    mov edx,eax
    pop rdi
    mov rsi,r13
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .finish
.sb_badslot:
    lea rsi,[k_ar_ok_false]
    call http_buf_puts
    lea rsi,[k_err_badslot]
    push rdi
    mov rdi,rsi
    call ag_zlen
    mov edx,eax
    pop rdi
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .finish
.sb_missing:
    lea rsi,[k_ar_ok_false]
    call http_buf_puts
    lea rsi,[k_err_missing]
    push rdi
    mov rdi,rsi
    call ag_zlen
    mov edx,eax
    pop rdi
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .finish

; --- Tool 13: route_publish (slot_id or endpoint_id) ---
.t_route_pub:
    lea rdi,[k_kv_slotid]
    call ag_kv_get
    test rax,rax
    jnz .rp_byslot
    lea rdi,[k_kv_endpoint_id]
    call ag_kv_get
    test rax,rax
    jz .rp_missing
    mov rdi,rax
    call slot_find_by_endpoint_zstr
    cmp rax,0
    jl .rp_badslot
    mov r12,rax
    jmp .rp_have
.rp_byslot:
    mov rdi,rax
    call ag_parse_u64
    mov r12,rax
.rp_have:
    mov edi,r12d
    call slot_ctx_ptr
    test rax,rax
    jz .rp_badslot
    cmp dword [rax+SLOT_STATE],SLOT_ST_READY
    jne .rp_badslot
    mov [mux_route_published_slot],r12d
    lea rsi,[k_ar_ok_true]
    call http_buf_puts
    lea rsi,[k_ar_slot_id]
    call http_buf_puts
    mov rax,r12
    call http_buf_u64
    lea rsi,[k_ar_pub]
    call http_buf_puts
    jmp .finish
.rp_badslot:
    lea rsi,[k_ar_ok_false]
    call http_buf_puts
    lea rsi,[k_err_badslot]
    push rdi
    mov rdi,rsi
    call ag_zlen
    mov edx,eax
    pop rdi
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .finish
.rp_missing:
    lea rsi,[k_ar_ok_false]
    call http_buf_puts
    lea rsi,[k_err_missing]
    push rdi
    mov rdi,rsi
    call ag_zlen
    mov edx,eax
    pop rdi
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .finish

; --- Tool 1: inspect_os ---
.t_inspect_os:
    push rdi
    call llm_hal_refresh_info
    pop rdi
    lea rsi,[k_io_0]
    call http_buf_puts
    mov rsi,[llm_info_cur+LLM_INFO_NAME_PTR]
    test rsi,rsi
    jnz .io_m
    lea rsi,[k_wm_def_model]
.io_m:
    call http_buf_puts
    lea rsi,[k_io_arch]
    call http_buf_puts
    mov rsi,[llm_info_cur+LLM_INFO_ARCH_PTR]
    test rsi,rsi
    jnz .io_a
    lea rsi,[k_cf_qwen_name]
.io_a:
    call http_buf_puts
    lea rsi,[k_io_fam]
    call http_buf_puts
    push rdi
    mov rdi,[agent_fam_ptr]
    mov esi,CF_NAME_OFF
    call chat_fam_str
    mov rsi,rax
    pop rdi
    call http_buf_puts
    lea rsi,[k_io_pane]
    call http_buf_puts
    lea rsi,[k_io_hud]
    cmp byte [wm_right_mode],WM_MODE_APPS
    jne .io_p2
    lea rsi,[k_io_apps]
    jmp .io_pgo
.io_p2:
    cmp byte [wm_right_mode],WM_MODE_APP
    jne .io_pgo
    lea rsi,[k_io_app]
.io_pgo:
    call http_buf_puts
    lea rsi,[k_io_act]
    call http_buf_puts
    mov eax,[wm_active_app]
    cmp eax,0
    jl .io_th
    push rdi
    mov edi,eax
    call app_meta_ptr
    mov rsi,rax
    pop rdi
    call http_buf_puts
.io_th:
    lea rsi,[k_io_th]
    call http_buf_puts
    ; accent, bg_canvas, bg_chat, bg_panel, text
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_ACCENT]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts
    lea rsi,[k_io_bgc]
    call http_buf_puts
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_BG_CANVAS]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts
    lea rsi,[k_io_bgt]
    call http_buf_puts
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_BG_CHAT]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts
    lea rsi,[k_io_bgp]
    call http_buf_puts
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_BG_PANEL]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts
    lea rsi,[k_io_txt]
    call http_buf_puts
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_TEXT]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts

    lea rsi,[k_io_gpu]
    call http_buf_puts
    mov eax,[hud_temp_c]
    call http_buf_u64
    lea rsi,[k_io_vu]
    call http_buf_puts
    mov r12,[m1_usable_fb]
    shr r12,20
    mov rax,[m2_vram_limit]
    sub rax,[m2_vram_cur]
    shr rax,20
    mov r13,r12
    sub r13,rax
    jns .io_vuok
    xor r13d,r13d
.io_vuok:
    mov rax,r13
    call http_buf_u64
    lea rsi,[k_io_vt]
    call http_buf_puts
    mov rax,r12
    call http_buf_u64
    lea rsi,[k_io_tps]
    call http_buf_puts
    mov rax,[q35_hud_metrics+HM_CUR_TPS10]
    call http_buf_fixed1
    lea rsi,[k_io_ip]
    call http_buf_puts
    push rdi
    lea rdi,[net_fmt_buf]
    mov esi,[net_ip]
    call net_fmt_ip
    pop rdi
    lea rsi,[net_fmt_buf]
    call http_buf_puts
    lea rsi,[k_io_port]
    call http_buf_puts
    call ag_append_apps_array
    lea rsi,[k_ar_al_end]
    call http_buf_puts

    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 2: set_theme ---
.t_set_theme:
    push rdi
    xor r12d,r12d                       ; applied_count

    ; Pass 1: apply any direct "preset"/"theme" pair first
    xor ebx,ebx
.st_p1:
    cmp ebx,[ag_kv_cnt]
    jae .st_p2
    mov rax,rbx
    shl rax,5
    lea rdi,[ag_kv_keys]
    add rdi,rax
    call ag_zlen
    mov r13d,eax
    lea rdx,[k_th_k_preset]
    mov esi,r13d
    call th_slice_ieq
    test eax,eax
    jnz .st_p1_apply
    mov esi,r13d
    lea rdx,[k_th_k_theme]
    call th_slice_ieq
    test eax,eax
    jz .st_p1_nxt
.st_p1_apply:
    mov rax,rbx
    shl rax,6
    lea rdx,[ag_kv_vals]
    add rdx,rax
    push rdi
    mov rdi,rdx
    call ag_zlen
    mov ecx,eax
    pop rdi
    mov esi,r13d
    call os_theme_set_key
    add r12d,eax
.st_p1_nxt:
    inc ebx
    jmp .st_p1

.st_p2:
    ; Pass 2: apply explicit (key, value) pair if provided
    cmp dword [ag_arg_key_len],0
    je .st_p3
    lea rdi,[ag_arg_key]
    mov esi,[ag_arg_key_len]
    lea rdx,[ag_arg_val]
    mov ecx,[ag_arg_val_len]
    call os_theme_set_key
    add r12d,eax

.st_p3:
    ; Pass 3: apply all remaining direct key/value pairs (e.g. {"accent":"#00ff88","background":"matrix dark"})
    xor ebx,ebx
.st_p3_lp:
    cmp ebx,[ag_kv_cnt]
    jae .st_apply_done
    mov rax,rbx
    shl rax,5
    lea rdi,[ag_kv_keys]
    add rdi,rax
    call ag_zlen
    mov r13d,eax
    mov esi,r13d
    lea rdx,[k_th_k_preset]
    call th_slice_ieq
    test eax,eax
    jnz .st_p3_nxt
    mov esi,r13d
    lea rdx,[k_th_k_theme]
    call th_slice_ieq
    test eax,eax
    jnz .st_p3_nxt
    mov rax,rbx
    shl rax,6
    lea rdx,[ag_kv_vals]
    add rdx,rax
    push rdi
    mov rdi,rdx
    call ag_zlen
    mov ecx,eax
    pop rdi
    mov esi,r13d
    call os_theme_set_key
    add r12d,eax
.st_p3_nxt:
    inc ebx
    jmp .st_p3_lp

.st_apply_done:
    ; Fallback: if model passed {"name":"matrix"} to set_theme, try preset by name
    test r12d,r12d
    jnz .st_have_cnt
    cmp dword [ag_arg_name_len],0
    je .st_have_cnt
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call os_theme_apply_preset
    add r12d,eax
.st_have_cnt:
    pop rdi
    test r12d,r12d
    jnz .st_ok
    lea rsi,[k_ar_bad_args]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_bad_args]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.st_ok:
    ; Immediately redraw the entire 1280x800 bare-metal screen in the new theme!
    push rdi
    call wm_redraw_all
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi

    lea rsi,[k_ar_ok_true]
    call http_buf_puts
    lea rsi,[k_ar_th_acc]
    call http_buf_puts
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_ACCENT]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts
    lea rsi,[k_ar_th_bgc]
    call http_buf_puts
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_BG_CANVAS]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts
    lea rsi,[k_ar_th_bgt]
    call http_buf_puts
    push rdi
    lea rdi,[wm_str_buf]
    mov eax,[os_theme+TH_BG_CHAT]
    call os_theme_fmt_hex
    pop rdi
    lea rsi,[wm_str_buf]
    call http_buf_puts
    lea rsi,[k_ar_th_end]
    call http_buf_puts
    jmp .finish

; --- Tool 3: app_list ---
.t_app_list:
    lea rsi,[k_ar_al_0]
    call http_buf_puts
    call ag_append_apps_array
    lea rsi,[k_ar_al_end]
    call http_buf_puts
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 4: app_read ---
.t_app_read:
    push rdi
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call app_fs_find
    pop rdi
    cmp eax,0
    jge .rd_found
    lea rsi,[k_ar_not_found]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_not_found]
    call ag_log_tool_ui
    pop rdi
    jmp .finish
.rd_found:
    mov ebx,eax
    push rdi
    mov edi,ebx
    call app_meta_ptr
    mov r12,rax
    mov edi,ebx
    call app_src_ptr
    mov r13,rax
    pop rdi
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    mov rsi,r12
    call http_buf_puts
    lea rsi,[k_ar_rd_1]
    call http_buf_puts
    lea rsi,[k_ar_c]
    cmp dword [r12+AM_LANG],APP_LANG_WEB
    jne .rd_lg
    lea rsi,[k_ar_web]
.rd_lg:
    call http_buf_puts
    lea rsi,[k_ar_rd_2]
    call http_buf_puts
    mov rsi,r13
    mov edx,[r12+AM_SRC_LEN]
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 5: app_write ---
.t_app_write:
    ; Determine lang enum (do NOT keep APP_LANG_C in caller-saved r8d across th_slice_ieq!)
    push rdi
    lea rdi,[ag_arg_lang]
    mov esi,[ag_arg_lang_len]
    lea rdx,[k_aj_web]
    call th_slice_ieq
    test eax,eax
    jz .wr_c_chk
    mov r8d,APP_LANG_WEB
    jmp .wr_go
.wr_c_chk:
    lea rdi,[ag_arg_lang]
    mov esi,[ag_arg_lang_len]
    lea rdx,[k_aj_asm]
    call th_slice_ieq
    test eax,eax
    jz .wr_is_c
    mov r8d,APP_LANG_ASM
    jmp .wr_go
.wr_is_c:
    mov r8d,APP_LANG_C
.wr_go:
    mov r12d,r8d                        ; save lang
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    lea rdx,[ag_arg_code]
    mov ecx,[ag_arg_code_len]
    mov r9d,[ag_arg_open]
    call app_fs_write
    pop rdi
    cmp eax,0
    jge .wr_ok

    ; Compile or validation failed -> return exact "Line N: ..." to model!
    lea rsi,[k_ar_ok_false]
    call http_buf_puts
    lea rsi,[app_last_err]
    push rdi
    mov rdi,rsi
    call ag_zlen
    mov edx,eax
    pop rdi
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[app_last_err]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.wr_ok:
    mov ebx,eax                         ; slot_idx
    push rdi
    mov edi,ebx
    call app_meta_ptr
    mov r13,rax
    pop rdi
    ; Check if on_init() hit a runtime fault
    cmp dword [r13+AM_STATUS],APP_ST_FAULT
    jne .wr_clean
    lea rsi,[k_ar_ok_false]
    call http_buf_puts
    lea rsi,[r13+AM_LAST_ERR]
    push rdi
    mov rdi,rsi
    call ag_zlen
    mov edx,eax
    pop rdi
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[r13+AM_LAST_ERR]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.wr_clean:
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    mov rsi,r13
    call http_buf_puts
    cmp r12d,APP_LANG_WEB
    je .wr_web_resp
    lea rsi,[k_ar_wr_1]
    call http_buf_puts
    mov eax,[r13+AM_TC_META+TC_META_CODE_LEN]
    call http_buf_u64
    lea rsi,[k_ar_close]
    call http_buf_puts
    push rdi
    mov edi,2                           ; hot-reloaded!
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish
.wr_web_resp:
    lea rsi,[k_ar_wr_web]
    call http_buf_puts
    mov rsi,r13
    call http_buf_puts
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 6: app_run ---
.t_app_run:
    push rdi
    lea rdi,[ag_arg_name]
    mov esi,[ag_arg_name_len]
    call app_fs_find
    pop rdi
    cmp eax,0
    jge .run_found
    lea rsi,[k_ar_not_found]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_not_found]
    call ag_log_tool_ui
    pop rdi
    jmp .finish
.run_found:
    mov [wm_active_app],eax
    mov byte [wm_right_mode],WM_MODE_APP
    push rdi
    cmp byte [tui_active],0
    je .run_no_ui
    call wm_draw_topbar
    call wm_draw_focus_borders
    call wm_render_right_pane
.run_no_ui:
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    lea rsi,[k_ar_rd_0]
    call http_buf_puts
    lea rsi,[ag_arg_name]
    call http_buf_puts
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    jmp .finish

; --- Tool 7: read_web_ui ---
.t_read_webui:
    lea rsi,[k_ar_wu_0]
    call http_buf_puts
    mov eax,[web_ui_ram_len]
    call http_buf_u64
    lea rsi,[k_ar_wu_1]
    call http_buf_puts
    lea rsi,[web_ui_ram_buf]
    mov edx,[web_ui_ram_len]
    call json_escape_append
    lea rsi,[k_ar_close_q]
    call http_buf_puts
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi
    jmp .finish

; --- Tool 8: patch_web_ui ---
.t_patch_webui:
    cmp dword [ag_arg_find_len],0
    jne .pwu_find_rep
    cmp dword [ag_arg_code_len],0
    je .pwu_bad
    ; Full HTML replacement
    push rdi
    lea rdi,[web_ui_ram_buf]
    lea rsi,[ag_arg_code]
    mov ecx,[ag_arg_code_len]
    mov [web_ui_ram_len],ecx
    rep movsb
    mov byte [rdi],0
    pop rdi
    jmp .pwu_ok

.pwu_find_rep:
    ; Substring search ag_arg_find in web_ui_ram_buf
    push rdi
    mov r12d,[web_ui_ram_len]
    mov r13d,[ag_arg_find_len]
    cmp r13d,r12d
    ja .pwu_notfound
    mov ebx,r12d
    sub ebx,r13d                        ; max start offset
    xor ebp,ebp
.f_lp:
    cmp ebp,ebx
    ja .pwu_notfound
    lea rdi,[web_ui_ram_buf+rbp]
    lea rsi,[ag_arg_find]
    mov ecx,r13d
    repe cmpsb
    je .f_hit
    inc ebp
    jmp .f_lp
.f_hit:
    ; Build patched HTML in ag_tmp_val? Wait: web_ui can be up to 64K; use http_resp_buf as scratch!
    ; Copy [0..ebp) + ag_arg_code[0..code_len) + [ebp+find_len..web_ui_ram_len)
    mov eax,r12d
    sub eax,r13d
    add eax,[ag_arg_code_len]
    cmp eax,WEB_UI_RAM_CAP - 1
    jae .pwu_notfound
    push rax                            ; new_len
    lea rdi,[http_resp_buf]
    lea rsi,[web_ui_ram_buf]
    mov ecx,ebp
    rep movsb
    lea rsi,[ag_arg_code]
    mov ecx,[ag_arg_code_len]
    rep movsb
    lea rsi,[web_ui_ram_buf+rbp]
    add rsi,r13
    mov ecx,r12d
    sub ecx,ebp
    sub ecx,r13d
    rep movsb
    mov byte [rdi],0
    pop rcx                             ; new_len
    mov [web_ui_ram_len],ecx
    lea rdi,[web_ui_ram_buf]
    lea rsi,[http_resp_buf]
    inc ecx
    rep movsb
    pop rdi
    jmp .pwu_ok

.pwu_notfound:
    pop rdi
    lea rsi,[k_ar_find_nf]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_find_nf]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.pwu_bad:
    lea rsi,[k_ar_bad_args]
    call http_buf_puts
    push rdi
    xor edi,edi
    lea rsi,[k_ar_bad_args]
    call ag_log_tool_ui
    pop rdi
    jmp .finish

.pwu_ok:
    lea rsi,[k_ar_wu_0]
    call http_buf_puts
    mov eax,[web_ui_ram_len]
    call http_buf_u64
    lea rsi,[k_ar_close]
    call http_buf_puts
    push rdi
    mov edi,1
    xor esi,esi
    call ag_log_tool_ui
    pop rdi

.finish:
    mov byte [rdi],0
    lea rax,[agent_tool_resp]
    sub rdi,rax
    mov rax,rdi
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Helper: zstr length (rdi=zstr -> eax=len)
ag_zlen:
    xor eax,eax
.lp:
    cmp byte [rdi+rax],0
    je .done
    inc eax
    jmp .lp
.done:
    ret

; ============================================================================
; Section 3: Streaming <tool_call> Detector + Multi-Step Generation Engine
; ============================================================================

; Flush any held-back ag_tag_buf bytes to active output callback
ag_flush_tag:
    mov esi,[ag_tag_len]
    test esi,esi
    jz .ok
    cmp byte [ag_step_http],1
    jne .flush_go
    cmp byte [ag_in_think],1
    jne .flush_go
    mov dword [ag_tag_len],0
    mov eax,1
    ret
.flush_go:
    mov dword [ag_tag_len],0
    lea rdi,[ag_tag_buf]
    mov rdx,[ag_out_ctx]
    call [ag_out_cb]
    ret
.ok:
    mov eax,1
    ret

; Feed decoded bytes (rdi=ptr, esi=len) through <tool_call>...</tool_call> filter!
; Sets [ag_tc_found]=1 when complete tool call captured in agent_tc_buf!
; Returns eax = 1 continue / 0 abort (client disconnected).
ag_stream_feed:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; src ptr
    mov r13d,esi                        ; src len

    ; HTTP mode: reasoning (think) text never reaches the API client.
    cmp byte [ag_step_http],1
    jne .feed_go
    cmp byte [ag_in_think],1
    jne .feed_go
    mov eax,1
    jmp .out
.feed_go:
    ; If tools disabled -> pass straight through to output callback!
    cmp byte [ag_step_tools],0
    jne .filter_lp
    mov rdx,[ag_out_ctx]
    call [ag_out_cb]
    jmp .out

.filter_lp:
    test r13d,r13d
    jz .ok
    cmp byte [ag_tc_found],0
    jne .ok
    movzx ebx,byte [r12]
    inc r12
    dec r13d

    cmp byte [ag_tc_state],0
    jne .in_tc

    ; === State 0: Normal text (watch for fam's TC_OPEN, e.g. "<tool_call>") ===
    mov r14,[ag_tc_open_ptr]
    mov r15d,[ag_tc_open_len]
    mov eax,[ag_tag_len]
    test eax,eax
    jnz .tag_cont
    cmp bl,[r14]                        ; first char '<'
    je .tag_push
    ; Fast emit single normal byte
    mov [ag_one_ch],bl
    lea rdi,[ag_one_ch]
    mov esi,1
    mov rdx,[ag_out_ctx]
    call [ag_out_cb]
    test eax,eax
    jz .abort
    jmp .filter_lp

.tag_cont:
    cmp bl,[r14+rax]
    je .tag_push
    ; Mismatch! Flush held tag bytes, then re-evaluate current byte bl!
    call ag_flush_tag
    test eax,eax
    jz .abort
    ; Check if bl starts a fresh "<tool_call>"
    cmp bl,[r14]
    je .tag_push_zero
    mov [ag_one_ch],bl
    lea rdi,[ag_one_ch]
    mov esi,1
    mov rdx,[ag_out_ctx]
    call [ag_out_cb]
    test eax,eax
    jz .abort
    jmp .filter_lp

.tag_push_zero:
    xor eax,eax
.tag_push:
    lea rcx,[ag_tag_buf]
    mov [rcx+rax],bl
    inc eax
    mov [ag_tag_len],eax
    cmp eax,r15d
    jb .filter_lp
    ; Exact match of "<tool_call>"! Enter State 1!
    mov dword [ag_tag_len],0
    mov byte [ag_tc_state],1
    mov dword [agent_tc_len],0
    jmp .filter_lp

    ; === State 1: Inside <tool_call>...</tool_call> ===
.in_tc:
    mov eax,[agent_tc_len]
    cmp eax,AGENT_TC_BUF_CAP - 1
    jae .filter_lp
    lea rcx,[agent_tc_buf]
    mov [rcx+rax],bl
    inc eax
    mov [agent_tc_len],eax
    mov byte [rcx+rax],0

    ; Check if agent_tc_buf now ends with TC_CLOSE ("</tool_call>")!
    mov r14,[ag_tc_close_ptr]
    mov r15d,[ag_tc_close_len]
    cmp eax,r15d
    jb .filter_lp
    mov edx,eax
    sub edx,r15d
    lea rdi,[rcx+rdx]
    mov rsi,r14
    mov ecx,r15d
    repe cmpsb
    jne .filter_lp
    ; Matched "</tool_call>"! Strip closing tag & trigger tool execution!
    mov [agent_tc_len],edx
    lea rcx,[agent_tc_buf]
    mov byte [rcx+rdx],0
    mov byte [ag_tc_state],0
    mov byte [ag_tc_found],1
    jmp .ok

.ok:
    mov eax,1
    jmp .out
.abort:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; TUI output callback: streams model text directly into Left Chat + COM1
agent_tui_out_cb:
    ; rdi=bytes, esi=len, rdx=ctx -> eax=1
    mov esi,esi
    call wm_chat_putn
    mov eax,1
    ret

; ----------------------------------------------------------------------------
; agent_run_steps(rdi=init_tok_cnt, rsi=max_gen_per_step, rdx=out_cb,
;                 rcx=out_ctx, r8d=tools_en, r9d=is_http)
; Runs prefill + greedy decode + up to 6 native tool-call steps in SAME KV!
; Populates: ag_tot_prompt_toks, ag_tot_comp_toks, ag_final_tps10, ag_finish_reason.
; ----------------------------------------------------------------------------
agent_run_steps:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,64
    ; [rsp+0]  = cur_prefill_cnt
    ; [rsp+8]  = max_gen_per_step
    ; [rsp+16] = gen_ticks_total (u64)
    ; [rsp+24] = last_pm_tick (u32)
    ; [rsp+28] = step_idx (u32)
    ; [rsp+32] = step_gen_cnt (u64)
    ; [rsp+40] = is_http (u32)
    ; [rsp+48] = timed_dec_toks (u64: full llm_hal_decode_step count only)

    mov [rsp+0],rdi
    mov [rsp+8],rsi
    mov [ag_out_cb],rdx
    mov [ag_out_ctx],rcx
    mov [ag_step_tools],r8b
    mov [rsp+40],r9d
    mov [ag_step_http],r9b
    mov byte [g_http_gen_active],1

    cmp byte [ag_seg_resume],0
    jne .seg_keep_tot
    mov [ag_tot_prompt_toks],rdi
    mov qword [ag_tot_comp_toks],0
.seg_keep_tot:
    mov qword [ag_final_tps10],0
    mov qword [ag_finish_reason],0
    mov qword [rsp+16],0
    mov dword [rsp+28],0
    mov qword [rsp+48],0

    ; Cache active family's TC_OPEN / TC_CLOSE pointers & lengths
    mov rdi,[agent_fam_ptr]
    mov esi,CF_TC_OPEN_OFF
    call chat_fam_str
    mov [ag_tc_open_ptr],rax
    mov rdi,rax
    call ag_zlen
    mov [ag_tc_open_len],eax

    mov rdi,[agent_fam_ptr]
    mov esi,CF_TC_CLOSE_OFF
    call chat_fam_str
    mov [ag_tc_close_ptr],rax
    mov rdi,rax
    call ag_zlen
    mov [ag_tc_close_len],eax

    cmp byte [ag_seg_resume],0
    jne .seg_resume
.step_lp:
    mov byte [ag_tc_state],0
    mov byte [ag_tc_found],0
    mov byte [ag_in_think],0
    mov byte [ag_coding_shown],0
    mov dword [ag_tag_len],0
    mov dword [agent_tc_len],0
    mov qword [rsp+32],0

    ; 1. Prefill current agent_tok_ids[0..cur_prefill_cnt)
    mov r12,[rsp+0]
    test r12,r12
    jz .fin_all
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    lea rax,[rax+r12+AGENT_CTX_TAIL]
    cmp rax,[q35_hud_metrics+HM_CTX_MAX]
    ja .no_room

    mov dword [q35_hud_metrics+HM_INFERRING],1
    xor edi,edi
    call tui_hud_refresh

    ; Chunked prefill (<=128 tok): full net_poll between chunks services
    ; admin/other-endpoint HTTP while this generation is in flight.
    lea rax,[agent_tok_ids]
    mov [rsp+56],rax
    mov [rsp+48],r12
.pf_chunk:
    mov rax,[rsp+48]
    test rax,rax
    jz .pf_done
    mov esi,128
    cmp rax,rsi
    jae .pf_call
    mov esi,eax
.pf_call:
    mov r13d,esi
    lea rax,[q35_env]
    xor ecx,ecx
    cmp byte [g_http_imgpos_valid],0
    je .pf_imgwrite
    mov rcx,[g_http_imgpos]
.pf_imgwrite:
    mov [rax+280],rcx
.pf_noimgpos:
    mov rdi,[rsp+56]
    call llm_hal_prefill
    mov eax,r13d
    shl rax,2
    add [rsp+56],rax
    mov eax,r13d
    sub [rsp+48],rax
    cmp qword [rsp+48],0
    je .pf_done
    call net_poll
    jmp .pf_chunk
.pf_done:
    mov byte [g_http_imgpos_valid],0

    mov dword [q35_hud_metrics+HM_INFERRING],2
    xor edi,edi
    call tui_hud_refresh

    ; 2. Sample token 0 from prefill hidden state (excluded from decode tok/s timer
    ;    so 0.7 ms greedy_head never spikes PEAK tok/s on 1-token turns!)
    call llm_hal_greedy_head
    mov r13d,eax
    push r13
    lea rdi,[k_hndbgH]
    call hndbg_puts
    mov eax,r13d
    call hndbg_hex32
    pop r13

    ; Track think state in both modes (HTTP suppresses think forwarding);
    ; the violet [THINK] header paint below is TUI-only.
    cmp byte [agent_no_think],0
    jne .dec_lp
    mov eax,[llm_info_cur+LLM_INFO_TOK_THINK_E]
    test eax,eax
    jz .dec_lp
    cmp r13d,eax
    je .dec_lp
    cmp r13d,[llm_info_cur+LLM_INFO_TOK_IM_END]
    je .dec_lp
    mov byte [ag_in_think],1
    cmp dword [rsp+40],0
    jne .dec_lp
    mov edi,CTAG_VIOLET
    call wm_chat_set_tag
    lea rdi,[k_os_think_hdr]
    call wm_chat_puts

.dec_lp:
    cmp r13d,[llm_info_cur+LLM_INFO_TOK_IM_END]
    je .step_eos
    mov eax,[llm_info_cur+LLM_INFO_TOK_EOS]
    test eax,eax
    jz .dec_eos0
    cmp r13d,eax
    je .step_eos
.dec_eos0:
    cmp byte [ag_dbg_eos],0
    je .dec_nodbg
    mov rax,[rsp+32]
    cmp rax,4096
    jae .dec_nodbg
    lea rdi,[k_hndbgD]
    call hndbg_puts
    mov eax,r13d
    call hndbg_hex32
    lea rdi,[k_hndbgE]
    call hndbg_puts
    mov eax,[llm_info_cur+LLM_INFO_TOK_EOS]
    call hndbg_hex32
    lea rdi,[k_hndbgF]
    call hndbg_puts
    mov eax,[llm_info_cur+LLM_INFO_TOK_IM_END]
    call hndbg_hex32
.dec_nodbg:

    ; In TUI mode: cleanly close visible violet [THINK] block on </think> token!
    cmp dword [rsp+40],0
    jne .dec_emit
    mov eax,[llm_info_cur+LLM_INFO_TOK_THINK_E]
    test eax,eax
    jz .dec_emit
    cmp r13d,eax
    jne .dec_emit
    cmp byte [ag_in_think],0
    je .dec_skip_thke
    mov byte [ag_in_think],0
    call wm_chat_nl
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
.dec_skip_thke:
    inc qword [rsp+32]
    inc qword [ag_tot_comp_toks]
    jmp .cb_ok

.dec_emit:
    cmp dword [rsp+40],0
    je .dec_emit_go
    cmp byte [ag_in_think],0
    je .dec_emit_go
    mov eax,[llm_info_cur+LLM_INFO_TOK_THINK_E]
    cmp r13d,eax
    jne .dec_emit_go
    mov byte [ag_in_think],0
    inc qword [rsp+32]
    inc qword [ag_tot_comp_toks]
    jmp .cb_ok
.dec_emit_go:
    ; Decode token bytes via HAL
    mov edi,r13d
    call llm_hal_decode_piece           ; rax=bytes_ptr, rdx=len
    mov rdi,rax
    mov esi,edx
    call ag_stream_feed
    inc qword [rsp+32]
    inc qword [ag_tot_comp_toks]
    test eax,eax
    jnz .cb_ok
    ; Client aborted (HTTP disconnect)
    mov qword [ag_finish_reason],2
    jmp .fin_all

.cb_ok:
    ; Show live "[coding...]" indicator in TUI while model writes code inside <tool_call>
    cmp dword [rsp+40],0
    jne .no_coding_ui
    cmp byte [ag_tc_state],0
    je .no_coding_ui
    cmp byte [ag_coding_shown],0
    jne .chk_coding_dot
    cmp byte [ag_in_think],0
    je .show_coding_s
    mov byte [ag_in_think],0
    call wm_chat_nl
.show_coding_s:
    mov byte [ag_coding_shown],1
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_coding_s]
    call wm_chat_puts
    jmp .no_coding_ui
.chk_coding_dot:
    mov rax,[rsp+32]
    test al,63
    jnz .no_coding_ui
    mov al,'.'
    call wm_chat_emit
.no_coding_ui:
    ; Keep bare-metal LAN ARP/ICMP alive AND pump interactive keyboard + live C app at ~22 Hz!
    call wm_bg_pump
    cmp dword [rsp+40],0
    jne .no_tui_poll
    call net_poll
.no_tui_poll:
    ; P1 interleave: every 16 tokens of this run, advance the pending
    ; ctx1 sequence by one quantum (nested segment, state swapped).
    cmp byte [seqb_valid],0
    je .segchk_done
    cmp byte [seqb_done],0
    jne .segchk_done
    cmp byte [g_http_nested],0
    jne .segchk_done
    cmp byte [ag_seg_mode],0
    jne .segchk_done
    mov rax,[rsp+32]
    and eax,15
    jnz .segchk_done
    call http_seqb_segment_once
.segchk_done:
    ; If a complete </tool_call> was just captured -> execute tool & continue KV!
    cmp byte [ag_tc_found],0
    jne .handle_tool

    ; Live HUD refresh every 16 tokens (using pure decode_step ticks only)
    mov rax,[ag_tot_comp_toks]
    test al,15
    jnz .no_hud
    mov rcx,[rsp+16]
    test rcx,rcx
    jz .do_hud
    mov rax,[rsp+48]
    test rax,rax
    jz .do_hud
    mov rdx,35795450
    mul rdx
    div rcx
    mov [q35_hud_metrics+HM_CUR_TPS10],rax
    cmp qword [rsp+48],4
    jb .do_hud
    cmp rax,[q35_hud_metrics+HM_PEAK_TPS10]
    jbe .do_hud
    mov [q35_hud_metrics+HM_PEAK_TPS10],rax
.do_hud:
    xor edi,edi
    call tui_hud_refresh
.no_hud:
    ; Check step token limit & context limit
    mov rax,[rsp+32]
    cmp rax,[rsp+8]
    jb .seg_no_lim
    cmp byte [ag_seg_mode],0
    jne .seg_exit
    jmp .step_len_lim
.seg_no_lim:
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    add rax,AGENT_CTX_TAIL
    cmp rax,[q35_hud_metrics+HM_CTX_MAX]
    jae .step_len_lim

    ; Time ONLY the full 40-layer GPU decode step (excludes HUD blit & greedy_head)
    mov dx,[timer_port]
    test dx,dx
    jz .no_t0
    in eax,dx
    mov [rsp+24],eax
.no_t0:
.seg_decnext:
    ; round20: B registered nested inside A's token callback (seqb_defer)
    ; -> its seq_prep+migracion runs HERE, at a loop boundary: quiesce the
    ; channel first (bounded DEC-slot drain), then prep. No nested flush
    ; inside the register dispatch; B's first token comes out of the
    ; batched step below.
    cmp byte [seqb_defer],0
    je .defer_done
    mov rax,[q35_env+344]
    test rax,rax
    jz .defer_prep
    call rax                          ; bounded DEC-slot drain (~1s)
.defer_prep:
    call http_seqb_batched_prep
    mov byte [seqb_defer],0
.defer_done:
    ; P1 seq-batched: when a same-slot granite partner is live, this
    ; decode step becomes one bm_decode_batch2 round advancing both
    ; sequences (A adopts out[0], B's token goes to its own buffer).
    cmp byte [seqb_batched],0
    je .bat_single
    cmp byte [g_http_nested],0
    jne .bat_single
    cmp byte [ag_seg_mode],0
    jne .bat_single
    cmp dword [rsp+40],0
    je .bat_single
    mov edi,r13d
    call http_seqb_batched_step
    test eax,eax
    jnz .bat_adopt
.bat_single:
    mov edi,r13d
    call llm_hal_decode_step
    mov r13d,eax
    jmp .bat_timed
.bat_adopt:
    mov r13d,[seqb_bat_nextA]
.bat_timed:
    mov dx,[timer_port]
    test dx,dx
    jz .dec_lp
    in eax,dx
    mov ecx,eax
    sub ecx,[rsp+24]
    and ecx,0xffffff
    add [rsp+16],rcx
    inc qword [rsp+48]
    jmp .dec_lp

.handle_tool:
    ; Commit last token (end of </tool_call>) into KV cache!
    mov edi,r13d
    call llm_hal_commit_last
.handle_tool_nocommit:
    cmp byte [ag_coding_shown],0
    je .ht_no_cod
    mov byte [ag_coding_shown],0
    lea rdi,[k_os_coding_e]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
.ht_no_cod:

    ; Check tool step cap (max 10): NEVER exit silently with a dangling <tool_call>!
    ; Inject a clean <tool_response>, disable tool interception, and run ONE final
    ; plain-text reply turn so KV stays balanced and user always gets a reply.
    mov eax,[rsp+28]
    cmp eax,AGENT_MAX_TOOL_STEPS
    jae .step_cap_reply
    inc dword [rsp+28]

    ; Parse & execute tool!
    lea rdi,[agent_tc_buf]
    mov esi,[agent_tc_len]
    call agent_parse_tool_call
    test eax,eax
    jz .bad_tc_json
    call agent_exec_tool
    mov r14,rax                         ; resp_len
    jmp .inject_tr
.step_cap_reply:
    mov byte [ag_step_tools],0
    lea rdi,[agent_tool_resp]
    lea r14,[rdi+AGENT_RESP_CAP-4]
    lea rsi,[k_ar_step_limit]
    call http_buf_puts
    mov byte [rdi],0
    lea rax,[agent_tool_resp]
    sub rdi,rax
    mov r14,rdi
    jmp .inject_tr
.bad_tc_json:
    ; Log parse error visibly in TUI so malformed/unclosed tool_calls never vanish silently
    lea rdi,[ag_tool_name]
    lea r14,[rdi+60]
    lea rsi,[k_os_tc_parse]
    call http_buf_puts
    mov byte [rdi],0
    mov dword [ag_arg_name_len],0
    mov dword [ag_arg_key_len],0
    mov dword [ag_kv_cnt],0
    xor edi,edi
    lea rsi,[k_os_tc_bad_err]
    call ag_log_tool_ui
    lea rdi,[agent_tool_resp]
    lea r14,[rdi+AGENT_RESP_CAP-4]
    lea rsi,[k_ar_bad_args]
    call http_buf_puts
    mov byte [rdi],0
    lea rax,[agent_tool_resp]
    sub rdi,rax
    mov r14,rdi

.inject_tr:
    ; Format <tool_response> tokens continuing directly in SAME KV cache!
    mov rdi,[agent_fam_ptr]
    lea rsi,[agent_tool_resp]
    mov rdx,r14
    lea rcx,[agent_tok_ids]
    mov r8,AGENT_TOK_CAP
    movzx r9d,byte [agent_no_think]
    call chat_fam_emit_tool_resp
    mov [rsp+0],rax
    add [ag_tot_prompt_toks],rax
    jmp .step_lp

.no_room:
    ; A prompt or tool result that does not fit. The turn is incomplete in the KV
    ; cache, so the next one starts afresh.
    call llm_hal_reset
    mov byte [agent_kv_started],0
    cmp dword [rsp+40],0
    jne .llp_no_ui
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_no_room]
    jmp .llp_say

.step_len_lim:
    mov edi,r13d
    call llm_hal_commit_last
    cmp byte [ag_coding_shown],0
    je .ll_no_cod
    mov byte [ag_coding_shown],0
    lea rdi,[k_os_coding_e]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
.ll_no_cod:
    ; If we hit max_gen_per_step mid-<tool_call>, NEVER drop it silently!
    cmp byte [ag_tc_state],0
    je .len_lim_plain
    mov byte [ag_tc_state],0
    mov dword [ag_tag_len],0
    lea rdi,[ag_tool_name]
    lea r14,[rdi+60]
    lea rsi,[k_os_tc_parse]
    call http_buf_puts
    mov byte [rdi],0
    mov dword [ag_arg_name_len],0
    mov dword [ag_arg_key_len],0
    mov dword [ag_kv_cnt],0
    xor edi,edi
    lea rsi,[k_os_tc_trunc_err]
    call ag_log_tool_ui
    ; If KV still has headroom and tool steps remain, inject truncation feedback so model retries concisely!
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    add rax,512
    cmp rax,[q35_hud_metrics+HM_CTX_MAX]
    jae .len_lim_plain
    mov eax,[rsp+28]
    cmp eax,AGENT_MAX_TOOL_STEPS
    jae .step_cap_reply
    inc dword [rsp+28]
    lea rdi,[agent_tool_resp]
    lea r14,[rdi+AGENT_RESP_CAP-4]
    lea rsi,[k_ar_tc_trunc]
    call http_buf_puts
    mov byte [rdi],0
    lea rax,[agent_tool_resp]
    sub rdi,rax
    mov r14,rdi
    jmp .inject_tr
.len_lim_plain:
    call ag_flush_tag
    ; If we hit max_toks while still inside <think>, close </think> in KV so next turn stays clean!
    cmp byte [ag_in_think],0
    je .llp_not_thk
    mov edi,[llm_info_cur+LLM_INFO_TOK_THINK_E]
    test edi,edi
    jz .llp_not_thk
    call llm_hal_commit_last
.llp_not_thk:
    cmp dword [rsp+40],0
    jne .llp_no_ui
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_len_lim]
.llp_say:
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
.llp_no_ui:
    mov qword [ag_finish_reason],1
    mov byte [agent_need_im_end],1
    jmp .fin_all

.step_eos:
    ; If model emitted <|im_end|> while still inside <tool_call> (forgot </tool_call>),
    ; attempt to parse & execute agent_tc_buf instead of silently discarding the turn!
    cmp byte [ag_tc_state],0
    je .eos_plain
    mov byte [ag_tc_state],0
    mov dword [ag_tag_len],0
    cmp dword [agent_tc_len],0
    jne .handle_tool_nocommit
.eos_plain:
    call ag_flush_tag
    mov qword [ag_finish_reason],0
    mov byte [agent_need_im_end],1

.fin_all:
    ; P1 seq-batched: A finished while B is still live in the seq
    ; arena -> migrate B to ctx1 and drive it to completion nested
    ; (or finish it straight from its buffer if its pending token is
    ; already EOS). A globals are restored by the nested section.
    cmp byte [seqb_batched],0
    je .fin_nobat
    cmp byte [g_http_nested],0
    jne .fin_nobat
    cmp dword [rsp+40],0
    je .fin_nobat
    mov byte [seqb_batched],0
    mov eax,[seqb_cur_tok]
    cmp eax,[llm_info_cur+LLM_INFO_TOK_IM_END]
    je .fin_bat_eos
    mov ecx,[llm_info_cur+LLM_INFO_TOK_EOS]
    test ecx,ecx
    jz .fin_bat_drive
    cmp eax,ecx
    je .fin_bat_eos
    jmp .fin_bat_drive
.fin_bat_eos:
    xor esi,esi
    call http_seqb_batched_finish
    mov byte [seqb_valid],0
    jmp .fin_nobat
.fin_bat_drive:
    mov rdi,[seqb_posB]
    call llm_hal_seq_out_b
    call http_seqb_drive_ctx1
.fin_nobat:
    ; Release the batched-session outer pin at generation end (not at
    ; B finish/migrate: A keeps generating afterwards and must stay
    ; pinned against TCP idle eviction until here).
    cmp byte [g_http_nested],0
    jne .fin_keeppin
    mov qword [http_outer_tcb],0
.fin_keeppin:
    mov byte [g_http_gen_active],0
    cmp byte [ag_coding_shown],0
    je .fa_no_cod
    mov byte [ag_coding_shown],0
    lea rdi,[k_os_coding_e]
    call wm_chat_puts
.fa_no_cod:
    cmp byte [ag_in_think],0
    je .fa_no_thk
    mov byte [ag_in_think],0
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
.fa_no_thk:
    ; Compute final tenths of tok/s from pure decode_step ticks & update HUD/sparklines!
    xor r14d,r14d
    mov rcx,[rsp+16]
    test rcx,rcx
    jz .upd_hud
    mov rax,[rsp+48]
    test rax,rax
    jz .upd_hud
    mov rdx,35795450
    mul rdx
    div rcx
    mov r14,rax
.upd_hud:
    mov [ag_final_tps10],r14
    mov rax,[ag_tot_comp_toks]
    add [q35_hud_metrics+HM_TOTAL_GEN],rax
    inc qword [q35_hud_metrics+HM_TURNS]
    mov dword [q35_hud_metrics+HM_INFERRING],0
    test r14,r14
    jz .hud_ref
    mov [q35_hud_metrics+HM_CUR_TPS10],r14
    cmp qword [rsp+48],4
    jb .hud_ref
    cmp r14,[q35_hud_metrics+HM_PEAK_TPS10]
    jbe .hud_ref
    mov [q35_hud_metrics+HM_PEAK_TPS10],r14
.hud_ref:
    mov edi,3
    call tui_hud_refresh

    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; P1 segmented-run exits (ag_seg_mode): .seg_exit leaves mid-generation
; with the current token saved (already emitted; resume commits it via
; decode_step at .seg_decnext). .seg_resume re-enters there directly.
.seg_resume:
    mov qword [rsp+32],0
    mov dword [q35_hud_metrics+HM_INFERRING],1
    mov r13d,[ag_seg_token]
    jmp .seg_decnext
.seg_exit:
    mov [ag_seg_token],r13d
    mov byte [ag_seg_done],0
    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Section 4: Local TUI Turn + Remote LAN HTTP OpenAI Endpoint
; ============================================================================

; agent_run_tui_turn(rdi=prompt_zstr, esi=max_toks, edx=tools_en)
agent_run_tui_turn:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; prompt_zstr
    mov r13d,esi                        ; max_toks
    mov r14d,edx                        ; tools_en

    ; Auto-reset KV if within 2048 tokens of max_seq
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    add rax,2048
    cmp rax,[q35_hud_metrics+HM_CTX_MAX]
    jb .ctx_ok
    call llm_hal_reset
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
.ctx_ok:
    lea rbx,[agent_tok_ids]             ; cur out_ids
    mov r15,AGENT_TOK_CAP               ; rem cap

    ; If fresh KV -> emit System Prompt with native Qwen4 Reasoning effort line (+ OS tools when tools_en == 1)!
    cmp byte [agent_kv_started],0
    jne .cont_kv
    call llm_hal_reset                  ; an HTTP chat may have left its conversation
    mov byte [agent_kv_started],1
    mov byte [agent_need_im_end],0
    ; Build system prompt in agent_tool_resp scratch buffer (16 KiB)
    lea rdi,[agent_tool_resp]
    lea r10,[rdi+AGENT_RESP_CAP-4]
    lea rsi,[k_q4_eff_off]
    movzx eax,byte [agent_effort]
    cmp al,1
    jne .sp_e2
    lea rsi,[k_q4_eff_low]
    jmp .sp_put_e
.sp_e2:
    cmp al,2
    jne .sp_e3
    lea rsi,[k_q4_eff_high]
    jmp .sp_put_e
.sp_e3:
    cmp al,3
    jne .sp_put_e
    lea rsi,[k_q4_eff_xhigh]
.sp_put_e:
    push r14
    mov r14,r10
    call http_buf_puts
    pop r14
    test r14d,r14d
    jz .sp_emit
    push r14
    mov r14,r10
    lea rsi,[k_agent_sys_prompt]
    call http_buf_puts
    pop r14
.sp_emit:
    mov byte [rdi],0
    lea rdx,[agent_tool_resp]
    mov rcx,rdi
    sub rcx,rdx
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_SYSTEM
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn
    sub r15,rax
    shl rax,2
    add rbx,rax
    jmp .emit_user

.cont_kv:
    ; Close previous assistant turn if needed (<|im_end|>\n)
    cmp byte [agent_need_im_end],0
    je .emit_user
    mov rdi,[agent_fam_ptr]
    mov rsi,rbx
    mov rdx,r15
    call chat_fam_emit_turn_close
    sub r15,rax
    shl rax,2
    add rbx,rax
    mov byte [agent_need_im_end],0

.emit_user:
    ; Emit user message turn
    mov rdi,r12
    call ag_zlen
    mov rcx,rax
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_USER
    mov rdx,r12
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn
    sub r15,rax
    shl rax,2
    add rbx,rax

    ; Open assistant turn
    mov rdi,[agent_fam_ptr]
    movzx esi,byte [agent_no_think]
    mov rdx,rbx
    mov rcx,r15
    call chat_fam_emit_asst_open
    shl rax,2
    add rbx,rax

    lea rax,[agent_tok_ids]
    sub rbx,rax
    shr rbx,2                           ; total tokens to prefill
    test rbx,rbx
    jz .done

    ; Print dynamic model prefix "<ShortName>> " in accent color
    mov edi,CTAG_AI
    call wm_chat_set_tag
    mov rdi,[llm_info_cur+LLM_INFO_SHORT_PTR]
    test rdi,rdi
    jnz .have_sh
    lea rdi,[k_wm_def_model]
.have_sh:
    call wm_chat_puts
    lea rdi,[k_os_gt_sp]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag

    ; Run prefill + decode + multi-step tool loop!
    mov rdi,rbx
    mov esi,r13d
    lea rdx,[agent_tui_out_cb]
    xor ecx,ecx
    mov r8d,r14d
    xor r9d,r9d                         ; is_http = 0
    call agent_run_steps

    call wm_chat_nl
    ; Print compact amber stats: [XX tok | XXX.X tok/s | ctx=YYY/65536]
    mov edi,CTAG_AMBER
    call wm_chat_set_tag
    lea rdi,[k_os_stat0]
    call wm_chat_puts
    mov rdi,[ag_tot_comp_toks]
    call wm_chat_print_u64
    lea rdi,[k_os_stat1]
    call wm_chat_puts
    mov rax,[ag_final_tps10]
    xor edx,edx
    mov ecx,10
    div rcx
    push rdx
    mov rdi,rax
    call wm_chat_print_u64
    mov al,'.'
    call wm_chat_emit
    pop rdi
    call wm_chat_print_u64
    lea rdi,[k_os_stat2]
    call wm_chat_puts
    mov rdi,[q35_hud_metrics+HM_CTX_POS]
    call wm_chat_print_u64
    lea rdi,[k_os_slash]
    call wm_chat_puts
    mov rdi,[q35_hud_metrics+HM_CTX_MAX]
    call wm_chat_print_u64
    lea rdi,[k_os_stat3]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; agent_http_generate(rdi=req_ptr, rsi=out_stats_ptr) -> eax = 1
; A local opt-in and the absence of a caller system message permit HTTP tools.
; ----------------------------------------------------------------------------
agent_http_generate:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    mov [rsp+0],rdi                     ; req_ptr
    mov [rsp+8],rsi                     ; out_stats_ptr

    ; Fresh KV state for stateless HTTP request; mark TUI KV reset needed next turn
    call llm_hal_reset
    call llm_hal_refresh_info
    mov rdi,[llm_info_cur+LLM_INFO_ARCH_PTR]
    mov rsi,[llm_info_cur+LLM_INFO_NAME_PTR]
    mov edx,[llm_info_cur+LLM_INFO_FAMILY_ID]
    call chat_fam_select
    mov [agent_fam_ptr],rax
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
    ; API requests never think out loud: force the no-think template for
    ; this request only (saved here, restored at .ret). TUI effort intact.
    movzx eax,byte [agent_no_think]
    mov [rsp+24],rax
    mov byte [agent_no_think],1

    mov rax,[rsp+0]
    mov r12,[rax+HREQ_MSGS_PTR]
    mov r13,[rax+HREQ_MSG_COUNT]
    lea rbx,[agent_tok_ids]
    mov r15,AGENT_TOK_CAP

    ; Check if caller already supplied a role=system (0) message
    xor r14d,r14d                       ; has_sys = 0
    xor ecx,ecx
.chk_sys:
    cmp rcx,r13
    jae .chk_sys_done
    imul rax,rcx,24
    cmp qword [r12+rax],0
    jne .cs_nxt
    mov r14d,1
    jmp .chk_sys_done
.cs_nxt:
    inc rcx
    jmp .chk_sys
.chk_sys_done:
    mov edi,r14d
    call http_tools_allowed
    mov [rsp+16],eax                    ; shared prompt and execution decision
    test eax,eax
    jz .enc_msgs
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_SYSTEM
    lea rdx,[k_agent_sys_prompt]
    mov rcx,K_AGENT_SYS_PROMPT_LEN
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn
    sub r15,rax
    shl rax,2
    add rbx,rax

.enc_msgs:
    xor ebp,ebp                         ; msg idx
.msg_lp:
    cmp rbp,r13
    jae .enc_open
    imul rax,rbp,24
    mov esi,[r12+rax+0]                 ; role
    mov rdx,[r12+rax+8]                 ; text_ptr
    mov rcx,[r12+rax+16]                ; text_len
    mov rdi,[agent_fam_ptr]
    mov r8,rbx
    mov r9,r15
    call chat_fam_emit_turn
    sub r15,rax
    shl rax,2
    add rbx,rax
    inc rbp
    jmp .msg_lp

.enc_open:
    mov rdi,[agent_fam_ptr]
    movzx esi,byte [agent_no_think]
    mov rdx,rbx
    mov rcx,r15
    call chat_fam_emit_asst_open
    shl rax,2
    add rbx,rax

    lea rax,[agent_tok_ids]
    sub rbx,rax
    shr rbx,2                           ; prompt token count

    mov rax,[rsp+0]                     ; req_ptr
    mov rdi,rbx
    mov rsi,[rax+HREQ_MAX_TOKENS]
    mov rdx,[rax+HREQ_STREAM_CB]
    mov rcx,[rax+HREQ_CB_CTX]
    mov r8d,[rsp+16]
    mov r9d,1                           ; is_http = 1
    call agent_run_steps

    ; Populate HTTP out_stats
    mov rbx,[rsp+8]
    test rbx,rbx
    jz .ret
    mov rax,[ag_tot_prompt_toks]
    mov [rbx+HSTAT_PROMPT_TOKS],rax
    mov rax,[ag_tot_comp_toks]
    mov [rbx+HSTAT_COMP_TOKS],rax
    mov rax,[ag_final_tps10]
    mov [rbx+HSTAT_TPS10],rax
    mov rax,[ag_finish_reason]
    mov [rbx+HSTAT_FINISH],rax
.ret:
    mov rax,[rsp+24]
    mov [agent_no_think],al
    mov eax,1
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Section 5: Model-Agnostic Bare-Metal OS Main Entry (os_main_run)
; ============================================================================
os_register_one_slot:
    ; rdi=ep, rsi=model, rdx=family, rcx=raw_bytes, r8=ctx_max, r9=slot_id
    push rbx
    push r12
    add rcx,0x1fffff
    and rcx,-0x200000
    jnz .ros_sz_ok
    mov ecx,0x200000
.ros_sz_ok:
    mov rbx,rcx
    mov r12,r9
    call slot_alloc
    cmp rax,0
    jl .ros_done
    mov edi,eax
    call slot_ctx_ptr
    mov dword [rax+SLOT_STATE],SLOT_ST_READY
    mov [rax+SLOT_USED_BYTES],rbx
    shr rbx,MUX_PAGE_SHIFT
    lea rdx,[slot_vram_used_pg]
    mov [rdx+r12*4],ebx
.ros_done:
    pop r12
    pop rbx
    ret

os_register_boot_slots:
    push rbx
    cmp qword [q35_env+504],0
    je .rbs_multi
    ; Standalone Cohere boot: register slot 2
    mov rcx,[q35_env+8]
    test rcx,rcx
    jz .rbs_done
    lea rdi,[k_bs_ep_cohere]
    lea rsi,[k_bs_md_cohere]
    lea rdx,[k_bs_fm_cohere]
    mov r8d,448
    mov r9d,2
    call os_register_one_slot
    jmp .rbs_done
.rbs_multi:
    ; Slot 0: primary LLM (Granite + optional vision shard, or primary GGUF name)
    mov rcx,[q35_env+8]
    test rcx,rcx
    jz .rbs_chk_s1
    add rcx,[q35_env+264]
    mov rbx,rcx
    mov rdi,[llm_info_cur+LLM_INFO_NAME_PTR]
    lea rsi,[k_bs_match_gran]
    call chat_fam_contains_ci
    test eax,eax
    jz .rbs_s0_dyn
    lea rdi,[k_bs_ep_granite]
    lea rsi,[k_bs_md_granite]
    lea rdx,[k_bs_fm_granite]
    jmp .rbs_s0_do
.rbs_s0_dyn:
    lea rdi,[k_bs_ep_primary]
    mov rsi,[llm_info_cur+LLM_INFO_NAME_PTR]
    test rsi,rsi
    jnz .rbs_s0_have_nm
    lea rsi,[k_bs_md_qwen]
.rbs_s0_have_nm:
    lea rdx,[k_bs_fm_qwen]
.rbs_s0_do:
    mov rcx,rbx
    mov r8,[llm_info_cur+LLM_INFO_CTX_MAX]
    xor r9d,r9d
    call os_register_one_slot
.rbs_chk_s1:
    ; Slot 1: secondary LLM (Qwen3.5-0.8B)
    mov rcx,[q35_env+248]
    test rcx,rcx
    jz .rbs_chk_s2
    lea rdi,[k_bs_ep_qwen]
    lea rsi,[k_bs_md_qwen]
    lea rdx,[k_bs_fm_qwen]
    mov r8,[llm_info_cur+LLM_INFO_CTX_MAX]
    mov r9d,1
    call os_register_one_slot
.rbs_chk_s2:
    ; Slot 2: co-resident Cohere ASR
    mov rcx,[q35_env+408]
    test rcx,rcx
    jz .rbs_done
    lea rdi,[k_bs_ep_cohere]
    lea rsi,[k_bs_md_cohere]
    lea rdx,[k_bs_fm_cohere]
    mov r8d,448
    mov r9d,2
    call os_register_one_slot
.rbs_done:
    pop rbx
    ret

os_main_run:
    push rbx
    push r12

    ; Cohere fast-path: engine never published llm_info/HAL text state and the
    ; TUI/window-manager under the cohere CR3 corrupts loader net buffers.
    ; Register the HTTP engine and poll net directly (audio endpoint only).
    cmp qword [q35_env+504],0
    je .os_normal
    call os_register_boot_slots
    lea rdi,[agent_http_generate]
    call http_register_engine
    call net_arp_announce
.os_coh_lp:
    call net_poll
    mov ecx,2000
.os_coh_p:
    pause
    dec ecx
    jnz .os_coh_p
    jmp .os_coh_lp

.os_normal:
    ; 1. Query dynamic GGUF metadata & select model family adapter!
    call llm_hal_refresh_info
    mov rdi,[llm_info_cur+LLM_INFO_ARCH_PTR]
    mov rsi,[llm_info_cur+LLM_INFO_NAME_PTR]
    mov edx,[llm_info_cur+LLM_INFO_FAMILY_ID]
    call chat_fam_select
    mov [agent_fam_ptr],rax
    call os_register_boot_slots

    mov byte [agent_effort],1           ; Default: reasoning ON at effort=low (/effort off|low|high|xhigh)
    mov byte [agent_no_think],0
    mov dword [q35_hud_metrics+HM_THINK_ON],1
    mov byte [agent_tools_on],1
    mov byte [agent_http_tools],0
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0

    ; 2. Boot Split-Pane Window Manager (Theme + RAM-FS + starter "sysmon" + HUD)!
    call wm_init

    ; 3. Register model-agnostic OpenAI HTTP/SSE handler & refresh LAN ARP!
    lea rdi,[agent_http_generate]
    call http_register_engine
    call net_arp_announce

    ; 4. Print dynamic OS startup banner in Left Chat Pane
    mov edi,CTAG_LIME
    call wm_chat_set_tag
    lea rdi,[k_os_ban0]
    call wm_chat_puts
    mov rdi,[llm_info_cur+LLM_INFO_NAME_PTR]
    test rdi,rdi
    jnz .ban_m
    lea rdi,[k_wm_def_model]
.ban_m:
    call wm_chat_puts
    lea rdi,[k_os_ban1]
    call wm_chat_puts
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_ban2]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    call wm_chat_nl

    ; 5. Quick 1-prompt boot smoke test (raw mode + effort=off so boot is instant, then reset KV
    ;    and restore default effort=low for interactive session!)
    mov edi,CTAG_YOU
    call wm_chat_set_tag
    lea rdi,[k_os_you]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    lea rdi,[k_os_smoke]
    call wm_chat_puts
    call wm_chat_nl
    mov byte [agent_effort],0
    mov byte [agent_no_think],1
    lea rdi,[k_os_smoke]
    mov esi,96
    xor edx,edx                         ; tools_en = 0 for fast boot smoke test
    cmp qword [q35_env+504],0
    jne .os_smoke_skip
    call agent_run_tui_turn
    call llm_hal_reset
.os_smoke_skip:
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
    mov byte [agent_effort],1
    mov byte [agent_no_think],0
    mov dword [q35_hud_metrics+HM_THINK_ON],1
    call wm_draw_chat_mode_chip

    ; 6. Interactive Split-Pane OS Event Loop!
.os_lp:
    mov edi,CTAG_YOU
    call wm_chat_set_tag
    lea rdi,[k_os_you]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag

    lea rdi,[agent_input_buf]
    mov esi,1020
    call wm_read_chat_line
    test rax,rax
    jz .os_lp

    cmp byte [agent_input_buf],'/'
    jne .run_prompt

    ; Slash commands
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_reset]
    call tc_streq
    test eax,eax
    jz .chk_clear
    ; Full factory reset: KV, theme, all RAM-FS apps & Web UI, effort/tools, HUD, chat!
    call llm_hal_reset
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
    mov byte [agent_effort],1
    mov byte [agent_no_think],0
    mov dword [q35_hud_metrics+HM_THINK_ON],1
    mov byte [agent_tools_on],1
    mov byte [agent_http_tools],0
    call os_theme_init
    call app_fs_init
    mov byte [wm_right_mode],WM_MODE_HUD
    mov byte [wm_focus],WM_FOCUS_CHAT
    mov dword [wm_apps_sel],0
    call wm_clear_chat
    call wm_redraw_all
    mov edi,1
    call tui_hud_refresh
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_reset_msg]
    call wm_chat_puts
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    jmp .os_lp

.chk_clear:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_clear]
    call tc_streq
    test eax,eax
    jz .chk_think
    call llm_hal_reset
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
    call wm_clear_chat
    jmp .os_lp

.chk_think:
    ; Check "/effort [off|low|high|xhigh]" first!
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_effort]
    mov ecx,7
    call http_istarts
    test eax,eax
    jz .chk_think_cmd
    mov al,[agent_input_buf+7]
    test al,al
    jz .eff_usage
    cmp al,' '
    jne .chk_think_cmd
    lea rbx,[agent_input_buf+8]
.eff_skip_sp:
    cmp byte [rbx],' '
    jne .eff_parse
    inc rbx
    jmp .eff_skip_sp
.eff_parse:
    mov rdi,rbx
    lea rsi,[k_os_eff_k_off]
    call tc_streq
    test eax,eax
    jnz .set_eff_off
    mov rdi,rbx
    lea rsi,[k_os_eff_k_low]
    call tc_streq
    test eax,eax
    jnz .set_eff_low
    mov rdi,rbx
    lea rsi,[k_os_eff_k_high]
    call tc_streq
    test eax,eax
    jnz .set_eff_high
    mov rdi,rbx
    lea rsi,[k_os_eff_k_xhigh]
    call tc_streq
    test eax,eax
    jnz .set_eff_xhigh
.eff_usage:
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_eff_usage]
    call wm_chat_puts
    jmp .os_lp
.set_eff_off:
    mov byte [agent_effort],0
    mov byte [agent_no_think],1
    mov dword [q35_hud_metrics+HM_THINK_ON],0
    lea rbx,[k_os_eff_off]
    jmp .eff_apply
.set_eff_low:
    mov byte [agent_effort],1
    mov byte [agent_no_think],0
    mov dword [q35_hud_metrics+HM_THINK_ON],1
    lea rbx,[k_os_eff_low]
    jmp .eff_apply
.set_eff_high:
    mov byte [agent_effort],2
    mov byte [agent_no_think],0
    mov dword [q35_hud_metrics+HM_THINK_ON],1
    lea rbx,[k_os_eff_high]
    jmp .eff_apply
.set_eff_xhigh:
    mov byte [agent_effort],3
    mov byte [agent_no_think],0
    mov dword [q35_hud_metrics+HM_THINK_ON],1
    lea rbx,[k_os_eff_xhigh]
.eff_apply:
    ; Keep live KV conversation intact when toggling /effort or /think!
    ; (<think> vs <think></think> applies immediately on the next turn; /clear starts fresh.)
    call wm_draw_chat_mode_chip
    xor edi,edi
    call tui_hud_refresh
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    mov rdi,rbx
    call wm_chat_puts
    jmp .os_lp

.chk_think_cmd:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_think]
    call tc_streq
    test eax,eax
    jz .chk_tools
    cmp byte [agent_effort],0
    jne .thk_to_off
    mov byte [agent_effort],1
    mov byte [agent_no_think],0
    mov dword [q35_hud_metrics+HM_THINK_ON],1
    lea rbx,[k_os_thk_on]
    jmp .eff_apply
.thk_to_off:
    mov byte [agent_effort],0
    mov byte [agent_no_think],1
    mov dword [q35_hud_metrics+HM_THINK_ON],0
    lea rbx,[k_os_thk_off]
    jmp .eff_apply

.chk_tools:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_http_on]
    call tc_streq
    test eax,eax
    jnz .set_http_on
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_http_off]
    call tc_streq
    test eax,eax
    jz .local_tools
    mov byte [agent_http_tools],0
    lea rdi,[k_os_http_off]
    jmp .http_changed
.set_http_on:
    mov byte [agent_http_tools],1
    lea rdi,[k_os_http_on]
.http_changed:
    call wm_chat_puts
    call wm_chat_nl
    jmp .os_lp
.local_tools:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_tools]
    call tc_streq
    test eax,eax
    jz .chk_apps
    xor byte [agent_tools_on],1
    call llm_hal_reset
    mov byte [agent_kv_started],0
    mov byte [agent_need_im_end],0
    xor edi,edi
    call tui_hud_refresh
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_tls_on]
    cmp byte [agent_tools_on],0
    jne .tlp
    lea rdi,[k_os_tls_off]
.tlp:
    call wm_chat_puts
    jmp .os_lp

.chk_apps:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_apps]
    call tc_streq
    test eax,eax
    jz .chk_hud
    mov byte [wm_right_mode],WM_MODE_APPS
    call wm_draw_topbar
    call wm_draw_focus_borders
    call wm_render_right_pane
    jmp .os_lp

.chk_hud:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_hud]
    call tc_streq
    test eax,eax
    jz .chk_focus
    mov byte [wm_right_mode],WM_MODE_HUD
    mov byte [wm_focus],WM_FOCUS_CHAT
    call wm_draw_topbar
    call wm_draw_focus_borders
    call wm_render_right_pane
    jmp .os_lp

.chk_focus:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_focus]
    call tc_streq
    test eax,eax
    jz .chk_stats
    call wm_toggle_focus
    jmp .os_lp

.chk_stats:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_stats]
    call tc_streq
    test eax,eax
    jz .chk_net
    call llm_hal_refresh_info
    mov edi,CTAG_AMBER
    call wm_chat_set_tag
    lea rdi,[k_os_st_0]
    call wm_chat_puts
    mov rdi,[llm_info_cur+LLM_INFO_NAME_PTR]
    call wm_chat_puts
    lea rdi,[k_os_st_1]
    call wm_chat_puts
    mov rdi,[agent_fam_ptr]
    mov esi,CF_NAME_OFF
    call chat_fam_str
    mov rdi,rax
    call wm_chat_puts
    lea rdi,[k_os_st_2]
    call wm_chat_puts
    mov rdi,[llm_info_cur+LLM_INFO_CTX_POS]
    call wm_chat_print_u64
    lea rdi,[k_os_slash]
    call wm_chat_puts
    mov rdi,[llm_info_cur+LLM_INFO_CTX_MAX]
    call wm_chat_print_u64
    lea rdi,[k_os_st_3]
    call wm_chat_puts
    mov rdi,[llm_info_cur+LLM_INFO_N_LAYERS]
    call wm_chat_print_u64
    lea rdi,[k_os_st_4]
    call wm_chat_puts
    mov rdi,[llm_info_cur+LLM_INFO_N_EXPERTS]
    call wm_chat_print_u64
    lea rdi,[k_os_stat3]
    call wm_chat_puts
    jmp .os_lp

.chk_net:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_net]
    call tc_streq
    test eax,eax
    jz .chk_help
    mov edi,CTAG_TEAL
    call wm_chat_set_tag
    call net_print_status
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    jmp .os_lp

.chk_help:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_help]
    call tc_streq
    test eax,eax
    jz .chk_shell
    mov edi,CTAG_MUTED
    call wm_chat_set_tag
    lea rdi,[k_os_help]
    call wm_chat_puts
    jmp .os_lp

.chk_shell:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_shell]
    call tc_streq
    test eax,eax
    jz .chk_reboot
    jmp .os_exit

.chk_reboot:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_reboot]
    call tc_streq
    test eax,eax
    jz .chk_shut
    call reboot
    jmp .os_lp

.chk_shut:
    lea rdi,[agent_input_buf]
    lea rsi,[k_os_c_shutdown]
    call tc_streq
    test eax,eax
    jz .run_prompt
    call poweroff
    jmp .os_lp

.run_prompt:
    lea rdi,[agent_input_buf]
    mov esi,12288
    movzx edx,byte [agent_tools_on]
    call agent_run_tui_turn
    jmp .os_lp

.os_exit:
    pop r12
    pop rbx
    ret
