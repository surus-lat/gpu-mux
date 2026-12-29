; ============================================================================
; net/http_admin.inc - gpu-mux M1 control plane + multi-slot data plane.
; Included from net/http_openai.inc (after http_handle_chat, before
; http_try_handle). Bearer auth is enforced by http_try_handle routing via
; HTTP_AUTHORIZED; handlers here build JSON in http_resp_buf and reply with
; http_send_simple. Slot lifecycle lives in hal/slot_mux.inc.
; ============================================================================

%macro post_guard 1
    test ebp,HTTP_AUTHORIZED
    jz .unauthorized
    test ebp,HTTP_CT_JSON
    jz .unsupported_media
    test ebp,HTTP_SEEN_LENGTH
    jz .bad_req
    mov rax,[rsp+40]
    add rax,[rsp+32]
    cmp r13,rax
    jae %%ready
    test ebp,HTTP_EXPECT
    jz .wait
    test byte [rbx+TCB_FLAGS],TCB_F_CONT_SENT
    jnz .wait
    or byte [rbx+TCB_FLAGS],TCB_F_CONT_SENT
    mov rdi,rbx
    lea rsi,[k_http_100]
    mov edx,K_HTTP_100_LEN
    call tcp_send
    jmp .wait
%%ready:
    or byte [rbx+TCB_FLAGS],TCB_F_HTTP_DONE
    ; round23: gated dispatch counter (double-dispatch proof)
    cmp qword [q35_env+384],0
    je %%ndbg
    inc qword [db2_disp]
    say k_db2_disp
    mov rax,[db2_disp]
    call print_dec
    call nl
%%ndbg:
    mov rdi,rbx
    mov rsi,r12
    add rsi,[rsp+40]
    mov edx,[rsp+32]
    call %1
    cmp byte [g_http_defer_close],0
    je %%fin
    mov byte [g_http_defer_close],0
    jmp .wait
%%fin:
    jmp .finish_conn
%endmacro

%macro post_guard_noct 1
    test ebp,HTTP_AUTHORIZED
    jz .unauthorized
    test ebp,HTTP_SEEN_LENGTH
    jz .bad_req
    mov rax,[rsp+40]
    add rax,[rsp+32]
    cmp r13,rax
    jae %%ready
    test ebp,HTTP_EXPECT
    jz .wait
    test byte [rbx+TCB_FLAGS],TCB_F_CONT_SENT
    jnz .wait
    or byte [rbx+TCB_FLAGS],TCB_F_CONT_SENT
    mov rdi,rbx
    lea rsi,[k_http_100]
    mov edx,K_HTTP_100_LEN
    call tcp_send
    jmp .wait
%%ready:
    or byte [rbx+TCB_FLAGS],TCB_F_HTTP_DONE
    mov rdi,rbx
    mov rsi,r12
    add rsi,[rsp+40]
    mov edx,[rsp+32]
    call %1
    jmp .finish_conn
%endmacro

; ----------------------------------------------------------------------------
; http_path_slot_weights(rdi=path, esi=len) -> eax slot or -1
; http_path_slot_endpoint(rdi=path, esi=len) -> eax slot or -1
; ----------------------------------------------------------------------------
http_path_slot_weights:
    cmp esi,22
    jb .none
    push rsi
    mov ecx,13
    lea rsi,[k_p_admin_slots_pre]
    call http_istarts
    pop rsi
    test eax,eax
    jz .none
    movzx eax,byte [rdi+13]
    sub eax,0x30
    cmp eax,MAX_SLOTS-1
    ja .none
    push rax
    lea rdi,[rdi+14]
    lea esi,[rsi-14]
    lea rdx,[k_p_weights]
    call http_slice_eq
    pop rcx
    test eax,eax
    jz .none
    mov eax,ecx
    ret
.none:
    mov eax,-1
    ret

http_path_slot_endpoint:
    cmp esi,18
    jne .none
    push rsi
    mov ecx,17
    lea rsi,[k_p_admin_eps_pre]
    call http_istarts
    pop rsi
    test eax,eax
    jz .none
    movzx eax,byte [rdi+17]
    sub eax,0x30
    cmp eax,MAX_SLOTS-1
    ja .none
    ret
.none:
    mov eax,-1
    ret

; ----------------------------------------------------------------------------
; http_json_scan(rdi=body, rsi=len) - top-level key scan into adm_* fields.
; Sets adm_found dwords: +0 endpoint_id, +4 model, +8 family,
; +12 vram_quota_bytes, +16 ctx_max, +20 slot_id, +24 input.
; Also mirrors model into http_req_model. Preserves callee-saved regs.
; ----------------------------------------------------------------------------
http_json_scan:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov byte [adm_endpoint_id],0
    mov byte [adm_model],0
    mov byte [adm_family],0
    mov byte [adm_input],0
    mov byte [http_req_model],0
    mov qword [adm_quota_bytes],0
    mov qword [adm_ctx_max],0
    mov dword [adm_slot_id],-1
    mov qword [adm_found+0],0
    mov qword [adm_found+8],0
    mov qword [adm_found+16],0
    mov qword [adm_found+24],0
    mov r15,rdi
    add r15,rsi
    mov rsi,rdi
    call json_skip_ws
    cmp rsi,r15
    jae .done
    cmp byte [rsi],0x7b
    jne .done
    inc rsi
.top_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .done
    cmp byte [rsi],0x7d
    je .done
    cmp byte [rsi],0x2c
    jne .top_key
    inc rsi
    jmp .top_lp
.top_key:
    lea rdi,[http_json_key]
    mov edx,60
    call json_parse_string
    cmp rax,-1
    je .done
    mov r12,rax
    call json_skip_ws
    cmp rsi,r15
    jae .done
    cmp byte [rsi],0x3a
    jne .done
    inc rsi
    call json_skip_ws
    ; endpoint_id
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_endpoint_id]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .chk_model
    lea rdi,[adm_endpoint_id]
    mov edx,63
    call json_parse_string
    cmp rax,-1
    je .done
    lea rdx,[adm_endpoint_id]
    mov byte [rdx+rax],0
    mov dword [adm_found+0],1
    jmp .top_lp
.chk_model:
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_model]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .chk_family
    lea rdi,[adm_model]
    mov edx,127
    call json_parse_string
    cmp rax,-1
    je .done
    lea rdx,[adm_model]
    mov byte [rdx+rax],0
    mov dword [adm_found+4],1
    push rsi
    lea rdi,[http_req_model]
    lea rsi,[adm_model]
    mov edx,127
    call mux_copy_zstr
    pop rsi
    jmp .top_lp
.chk_family:
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_family]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .chk_quota
    lea rdi,[adm_family]
    mov edx,31
    call json_parse_string
    cmp rax,-1
    je .done
    lea rdx,[adm_family]
    mov byte [rdx+rax],0
    mov dword [adm_found+8],1
    jmp .top_lp
.chk_quota:
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_quota]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .chk_ctxmax
    call json_parse_int
    mov [adm_quota_bytes],rax
    mov dword [adm_found+12],1
    call json_skip_value
    jmp .top_lp
.chk_ctxmax:
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_ctxmax]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .chk_slotid
    call json_parse_int
    mov [adm_ctx_max],rax
    mov dword [adm_found+16],1
    call json_skip_value
    jmp .top_lp
.chk_slotid:
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_slotid]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .chk_input
    call json_parse_int
    mov [adm_slot_id],eax
    mov dword [adm_found+20],1
    call json_skip_value
    jmp .top_lp
.chk_input:
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_input]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .skip_val
    lea rdi,[adm_input]
    mov edx,1023
    call json_parse_string
    cmp rax,-1
    je .done
    lea rdx,[adm_input]
    mov byte [rdx+rax],0
    mov dword [adm_found+24],1
    jmp .top_lp
.skip_val:
    call json_skip_value
    jmp .top_lp
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_resolve_slot(rsi=body, edx=len) -> eax:
;   1 = READY slot (http_active_slot set), 0 = unconstrained (legacy),
;  -1 = no matching slot, -2 = matching slot still LOADING.
; Priority (OpenAI-compatible): JSON "model" field first (matched
; against slot model, then endpoint_id as alias), then X-Endpoint-Id
; header, then published route, then lowest READY slot. Legacy 0 only
; when nothing is provisioned. An explicit model that matches nothing
; is a 404 (-1), never a silent fallthrough.
; ----------------------------------------------------------------------------
http_resolve_slot:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rsi
    mov r13d,edx
    mov dword [http_active_slot],-1
    ; OpenAI-standard selection: JSON "model" is the primary selector.
    mov rdi,r12
    mov rsi,r13
    call http_json_scan
    cmp byte [http_req_model],0
    je .no_xep
    lea rdi,[http_req_model]
    call mux_zlen
    lea rdi,[http_req_model]
    mov esi,eax
    call slot_find_by_model_slice
    cmp rax,0
    jge .model_found
    lea rdi,[http_req_model]
    call mux_zlen
    lea rdi,[http_req_model]
    mov esi,eax
    call slot_find_by_endpoint_slice
    cmp rax,0
    jl .notfound
.model_found:
    mov ebx,eax
    mov edi,eax
    call slot_ctx_ptr
    cmp dword [rax+SLOT_STATE],SLOT_ST_READY
    je .ready
    cmp dword [rax+SLOT_STATE],SLOT_ST_LOADING
    je .loading
    jmp .notfound
.no_xep:
    cmp qword [http_x_endpoint_ptr],0
    je .no_xep2
    mov rdi,[http_x_endpoint_ptr]
    mov esi,[http_x_endpoint_len]
    call slot_find_by_endpoint_slice
    cmp rax,0
    jl .notfound
    mov ebx,eax
    mov edi,eax
    call slot_ctx_ptr
    cmp dword [rax+SLOT_STATE],SLOT_ST_READY
    je .ready
    cmp dword [rax+SLOT_STATE],SLOT_ST_LOADING
    je .loading
    jmp .notfound
.no_xep2:
    mov rdi,r12
    mov rsi,r13
    call http_json_scan
    cmp byte [http_req_model],0
    je .no_model
    lea rdi,[http_req_model]
    call mux_zlen
    lea rdi,[http_req_model]
    mov esi,eax
    call slot_find_by_model_slice
    cmp rax,0
    jl .notfound
    mov ebx,eax
    mov edi,eax
    call slot_ctx_ptr
    cmp dword [rax+SLOT_STATE],SLOT_ST_READY
    je .ready
    cmp dword [rax+SLOT_STATE],SLOT_ST_LOADING
    je .loading
    jmp .notfound
.no_model:
    mov eax,[mux_route_published_slot]
    cmp eax,0
    jl .any_ready
    mov ebx,eax
    mov edi,eax
    call slot_ctx_ptr
    test rax,rax
    jz .any_ready
    cmp dword [rax+SLOT_STATE],SLOT_ST_READY
    je .ready
.any_ready:
    xor r14d,r14d
    xor r15d,r15d
    mov ebx,-1
.aq_lp:
    cmp r14d,MAX_SLOTS
    jae .aq_done
    mov edi,r14d
    call slot_ctx_ptr
    cmp dword [rax+SLOT_STATE],SLOT_ST_READY
    je .aq_ready_slot
    cmp dword [rax+SLOT_STATE],SLOT_ST_LOADING
    jne .aq_nxt
    mov r15d,1
    jmp .aq_nxt
.aq_ready_slot:
    cmp ebx,-1
    jne .aq_nxt
    mov ebx,r14d
.aq_nxt:
    inc r14d
    jmp .aq_lp
.aq_done:
    cmp ebx,-1
    jne .ready
    test r15d,r15d
    jnz .loading_any
    xor eax,eax
    jmp .out
.loading_any:
    mov eax,-2
    jmp .out
.ready:
    mov [http_active_slot],ebx
    mov eax,1
    jmp .out
.loading:
    mov [http_active_slot],ebx
    mov eax,-2
    jmp .out
.notfound:
    ; Legacy single-engine mode (no provisioned slots): a JSON "model" that
    ; matches the loaded engine's published name (/v1/models id) is accepted;
    ; unknown names still 404.
    cmp byte [http_req_model],0
    je .nf_ret
    xor r14d,r14d
.lg_slot_lp:
    cmp r14d,MAX_SLOTS
    jae .lg_no_slots
    mov edi,r14d
    call slot_ctx_ptr
    cmp dword [rax+SLOT_STATE],SLOT_ST_FREE
    jne .nf_ret
    inc r14d
    jmp .lg_slot_lp
.lg_no_slots:
    mov r15,[llm_info_cur+LLM_INFO_NAME_PTR]
    test r15,r15
    jz .nf_ret
    lea rdi,[http_req_model]
    call mux_zlen
    lea rdi,[http_req_model]
    mov esi,eax
    mov rdx,r15
    call mux_slice_eq
    test eax,eax
    jz .nf_ret
    xor eax,eax
    jmp .out
.nf_ret:
    mov eax,-1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_slot_json(rdi=cursor, r14=end, esi=slot) -> rdi = cursor after JSON
; ----------------------------------------------------------------------------
http_slot_json:
    push rbx
    push rbp
    push r12
    push rdi
    mov ebx,esi
    mov edi,ebx
    call slot_ctx_ptr
    mov rbp,rax
    pop rdi
    lea rsi,[k_slot_0]
    call http_buf_puts
    mov eax,ebx
    call http_buf_u64
    lea rsi,[k_slot_1]
    call http_buf_puts
    cmp dword [rbp+SLOT_STATE],SLOT_ST_FREE
    je .st_free
    cmp dword [rbp+SLOT_STATE],SLOT_ST_ALLOCATED
    je .st_alloc
    cmp dword [rbp+SLOT_STATE],SLOT_ST_LOADING
    je .st_load
    cmp dword [rbp+SLOT_STATE],SLOT_ST_READY
    je .st_ready
    cmp dword [rbp+SLOT_STATE],SLOT_ST_ERROR
    je .st_error
    lea rsi,[k_st_unknown]
    jmp .st_put
.st_free:
    lea rsi,[k_st_free]
    jmp .st_put
.st_alloc:
    lea rsi,[k_st_allocated]
    jmp .st_put
.st_load:
    lea rsi,[k_st_loading]
    jmp .st_put
.st_ready:
    lea rsi,[k_st_ready]
    jmp .st_put
.st_error:
    lea rsi,[k_st_error]
.st_put:
    call http_buf_puts
    lea rsi,[k_slot_2]
    call http_buf_puts
    push rdi
    lea rdi,[rbp+SLOT_ENDPOINT]
    call mux_zlen
    mov rdx,rax
    pop rdi
    lea rsi,[rbp+SLOT_ENDPOINT]
    call json_escape_append
    lea rsi,[k_slot_3]
    call http_buf_puts
    push rdi
    lea rdi,[rbp+SLOT_MODEL]
    call mux_zlen
    mov rdx,rax
    pop rdi
    lea rsi,[rbp+SLOT_MODEL]
    call json_escape_append
    lea rsi,[k_slot_4]
    call http_buf_puts
    mov rax,[rbp+SLOT_QUOTA_BYTES]
    call http_buf_u64
    lea rsi,[k_slot_5]
    call http_buf_puts
    mov rax,[rbp+SLOT_USED_BYTES]
    call http_buf_u64
    lea rsi,[k_slot_6]
    call http_buf_puts
    mov rax,[rbp+SLOT_CTX_POS]
    call http_buf_u64
    lea rsi,[k_slot_7]
    call http_buf_puts
    mov rax,[rbp+SLOT_CTX_MAX]
    call http_buf_u64
    lea rsi,[k_slot_8]
    call http_buf_puts
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_admin_status(rdi=tcb) - GET /admin/status (auth enforced by caller)
; ----------------------------------------------------------------------------
http_admin_status:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    lea rdi,[http_resp_buf]
    lea r14,[rdi+HTTP_RESP_BUF_CAP-4]
    lea rsi,[k_adm_s0]
    call http_buf_puts
    mov rax,[mux_total_pages]
    call http_buf_u64
    lea rsi,[k_adm_s1]
    call http_buf_puts
    call mux_system_pages
    call http_buf_u64
    lea rsi,[k_adm_s2]
    call http_buf_puts
    call mux_free_pages
    call http_buf_u64
    lea rsi,[k_adm_s3]
    call http_buf_puts
    xor r13d,r13d
    xor r15d,r15d
.slot_lp:
    cmp r13d,MAX_SLOTS
    jae .slots_done
    test r15d,r15d
    jz .no_comma
    lea rsi,[k_comma]
    call http_buf_puts
.no_comma:
    mov r15d,1
    mov esi,r13d
    call http_slot_json
    inc r13d
    jmp .slot_lp
.slots_done:
    lea rsi,[k_adm_s4]
    call http_buf_puts
    lea rcx,[http_resp_buf]
    mov r8,rdi
    sub r8,rcx
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    call http_send_simple
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_admin_create(rdi=tcb, rsi=body, edx=len) - POST /admin/endpoints
; ----------------------------------------------------------------------------
http_admin_create:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r12,rsi
    mov r13d,edx
    mov rdi,r12
    mov rsi,r13
    call http_json_scan
    cmp byte [adm_endpoint_id],0
    je .e422
    cmp byte [adm_model],0
    je .e422
    lea rdi,[adm_endpoint_id]
    lea rsi,[adm_model]
    lea rdx,[adm_family]
    mov rcx,[adm_quota_bytes]
    mov r8,[adm_ctx_max]
    mov r9d,[adm_slot_id]
    movsxd r9,r9d
    call slot_alloc
    cmp rax,-4
    je .e409dup
    cmp rax,-2
    je .e507
    cmp rax,-1
    je .e409slot
    cmp rax,0
    jl .e422
    mov r15,rax
    lea rdi,[http_resp_buf]
    lea r14,[rdi+HTTP_RESP_BUF_CAP-4]
    mov esi,r15d
    call http_slot_json
    lea rcx,[http_resp_buf]
    mov r8,rdi
    sub r8,rcx
    mov rdi,rbx
    lea rsi,[k_http_201]
    lea rdx,[k_ct_json]
    call http_send_simple
    jmp .out
.e409dup:
    mov rdi,rbx
    lea rsi,[k_http_409]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_dup]
    mov r8d,K_ERR_DUP_LEN
    call http_send_simple
    jmp .out
.e409slot:
    mov rdi,rbx
    lea rsi,[k_http_409]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_noslot]
    mov r8d,K_ERR_NOSLOT_LEN
    call http_send_simple
    jmp .out
.e507:
    mov rdi,rbx
    lea rsi,[k_http_507]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_insufficient]
    mov r8d,K_ERR_INSUFFICIENT_LEN
    call http_send_simple
    jmp .out
.e422:
    mov rdi,rbx
    lea rsi,[k_http_422]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_badquota]
    mov r8d,K_ERR_BADQUOTA_LEN
    call http_send_simple
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_admin_put_weights(rdi=tcb, rsi=body, edx=len)
; PUT /admin/slots/{adm_path_slot}/weights (auth enforced by caller).
; On any validation failure the slot is freed and 422/507 returned.
; ----------------------------------------------------------------------------
http_admin_put_weights:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r12,rsi
    mov r13d,edx
    mov r15d,[adm_path_slot]
    cmp qword [http_x_sha_ptr],0
    je .no_sha
    lea rdi,[adm_input]
    mov rsi,[http_x_sha_ptr]
    mov edx,[http_x_sha_len]
    mov ecx,65
    call mux_copy_slice
    lea rcx,[adm_input]
    jmp .sha_ready
.no_sha:
    xor ecx,ecx
.sha_ready:
    push rcx
    mov edi,r15d
    mov rsi,r12
    mov rdx,r13
    pop rcx
    call slot_load_weights
    cmp eax,1
    je .ok200
    cmp eax,-1
    je .e404
    cmp eax,-4
    je .e507free
    mov edi,r15d
    call slot_free
    jmp .e422
.ok200:
    mov esi,r15d
    lea rdi,[http_resp_buf]
    lea r14,[rdi+HTTP_RESP_BUF_CAP-4]
    call http_slot_json
    lea rcx,[http_resp_buf]
    mov r8,rdi
    sub r8,rcx
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    call http_send_simple
    jmp .out
.e507free:
    mov edi,r15d
    call slot_free
    mov rdi,rbx
    lea rsi,[k_http_507]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_insufficient]
    mov r8d,K_ERR_INSUFFICIENT_LEN
    call http_send_simple
    jmp .out
.e422:
    mov rdi,rbx
    lea rsi,[k_http_422]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_badquota]
    mov r8d,K_ERR_BADQUOTA_LEN
    call http_send_simple
    jmp .out
.e404:
    mov rdi,rbx
    lea rsi,[k_http_404]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_nomodel]
    mov r8d,K_ERR_NOMODEL_LEN
    call http_send_simple
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_admin_delete(rdi=tcb, esi=slot) - DELETE /admin/endpoints/{slot}
; ----------------------------------------------------------------------------
http_admin_delete:
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov r12d,esi
    mov edi,esi
    call slot_ctx_ptr
    test rax,rax
    jz .e404
    cmp dword [rax+SLOT_STATE],SLOT_ST_FREE
    je .e404
    mov edi,r12d
    call slot_free
    mov r13,rax
    lea rdi,[http_resp_buf]
    lea r14,[rdi+HTTP_RESP_BUF_CAP-4]
    lea rsi,[k_del_0]
    call http_buf_puts
    mov eax,r12d
    call http_buf_u64
    lea rsi,[k_del_1]
    call http_buf_puts
    mov rax,r13
    call http_buf_u64
    lea rsi,[k_del_2]
    call http_buf_puts
    lea rcx,[http_resp_buf]
    mov r8,rdi
    sub r8,rcx
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    call http_send_simple
    jmp .out
.e404:
    mov rdi,rbx
    lea rsi,[k_http_404]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_nomodel]
    mov r8d,K_ERR_NOMODEL_LEN
    call http_send_simple
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_models_dyn(rdi=tcb) -> eax=1 if a READY-slot list was sent, else 0
; ----------------------------------------------------------------------------
http_models_dyn:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    mov rbx,rdi
    lea rdi,[http_resp_buf]
    lea r14,[rdi+HTTP_RESP_BUF_CAP-4]
    xor r13d,r13d
    xor r15d,r15d
    mov ebp,1
    lea rsi,[k_models_dyn_0]
    call http_buf_puts
.slot_lp:
    cmp r13d,MAX_SLOTS
    jae .done_lp
    push rdi
    mov edi,r13d
    call slot_ctx_ptr
    pop rdi
    cmp dword [rax+SLOT_STATE],SLOT_ST_READY
    jne .nxt
    mov r12,rax
    mov r15d,1
    test ebp,ebp
    jz .no_comma
    mov ebp,0
    jmp .emit
.no_comma:
    lea rsi,[k_comma]
    call http_buf_puts
.emit:
    lea rsi,[k_models_dyn_1]
    call http_buf_puts
    push rdi
    lea rdi,[r12+SLOT_MODEL]
    call mux_zlen
    mov rdx,rax
    pop rdi
    lea rsi,[r12+SLOT_MODEL]
    call json_escape_append
    lea rsi,[k_models_dyn_2]
    call http_buf_puts
.nxt:
    inc r13d
    jmp .slot_lp
.done_lp:
    test r15d,r15d
    jz .none
    lea rsi,[k_models_dyn_3]
    call http_buf_puts
    lea rcx,[http_resp_buf]
    mov r8,rdi
    sub r8,rcx
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    call http_send_simple
    mov eax,1
    jmp .out
.none:
    xor eax,eax
.out:
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_handle_embeddings(rdi=tcb, rsi=body, edx=len)
; M1 mux-level deterministic embedding (FNV-1a of input) until per-modality
; SASS kernels land; routing and slot semantics are the real contract here.
; ----------------------------------------------------------------------------
http_handle_embeddings:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov rbx,rdi
    mov r12,rsi
    mov r13d,edx
    mov rsi,r12
    mov edx,r13d
    call http_resolve_slot
    cmp eax,-1
    je .e404
    cmp eax,-2
    je .e503
    test eax,eax
    jz .e404
    mov rdi,r12
    mov rsi,r13
    call http_json_scan
    lea rdi,[adm_input]
    call mux_zlen
    mov r13,rax
    lea rdi,[http_resp_buf]
    lea r14,[rdi+HTTP_RESP_BUF_CAP-4]
    lea rsi,[k_emb_0]
    call http_buf_puts
    mov r15d,0x811c9dc5
    mov dword [rsp],0
.elp:
    cmp dword [rsp],16
    jae .edone
    test r13,r13
    jz .eidx
    mov eax,[rsp]
    xor edx,edx
    div r13
    lea rsi,[adm_input]
    movzx eax,byte [rsi+rdx]
    jmp .ehash
.eidx:
    mov eax,[rsp]
.ehash:
    xor r15d,eax
    imul r15d,r15d,16777619
    mov eax,r15d
    shr eax,24
    xor edx,edx
    mov ecx,10
    div ecx
    cmp dword [rsp],0
    je .efirst
    lea rsi,[k_comma]
    call http_buf_puts
.efirst:
    cmp rdi,r14
    jae .enxt
    mov byte [rdi],0x30
    inc rdi
    cmp rdi,r14
    jae .enxt
    mov byte [rdi],0x2e
    inc rdi
    cmp rdi,r14
    jae .enxt
    add edx,0x30
    mov [rdi],dl
    inc rdi
.enxt:
    inc dword [rsp]
    jmp .elp
.edone:
    lea rsi,[k_emb_mid]
    call http_buf_puts
    push rdi
    mov edi,[http_active_slot]
    call slot_ctx_ptr
    pop rdi
    test rax,rax
    jz .emodel_adm
    lea rsi,[rax+SLOT_MODEL]
    call http_buf_puts
    jmp .emodel_done
.emodel_adm:
    lea rsi,[adm_model]
    call http_buf_puts
.emodel_done:
    lea rsi,[k_emb_1]
    call http_buf_puts
    mov rax,r13
    shr rax,2
    inc rax
    call http_buf_u64
    lea rsi,[k_emb_2]
    call http_buf_puts
    mov rax,r13
    shr rax,2
    inc rax
    call http_buf_u64
    lea rsi,[k_emb_3]
    call http_buf_puts
    lea rcx,[http_resp_buf]
    mov r8,rdi
    sub r8,rcx
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    call http_send_simple
    jmp .out
.e404:
    mov rdi,rbx
    lea rsi,[k_http_404]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_nomodel]
    mov r8d,K_ERR_NOMODEL_LEN
    call http_send_simple
    jmp .out
.e503:
    mov rdi,rbx
    lea rsi,[k_http_503]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_loading]
    mov r8d,K_ERR_LOADING_LEN
    call http_send_simple
.out:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_handle_modality(rdi=tcb, rsi=body, edx=len)
; ASR / TTS / image-gen / OCR routes: resolve slot (404/503 semantics),
; READY slots answer 503 modality_not_bound until M2 SASS kernels bind.
; ----------------------------------------------------------------------------
http_handle_modality:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rsi
    mov r13d,edx
    mov rsi,r12
    mov edx,r13d
    call http_resolve_slot
    cmp eax,-1
    je .e404
    cmp eax,-2
    je .e503load
    test eax,eax
    jz .e404
    mov rdi,rbx
    lea rsi,[k_http_503]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_modality]
    mov r8d,K_ERR_MODALITY_LEN
    call http_send_simple
    jmp .out
.e404:
    mov rdi,rbx
    lea rsi,[k_http_404]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_nomodel]
    mov r8d,K_ERR_NOMODEL_LEN
    call http_send_simple
    jmp .out
.e503load:
    mov rdi,rbx
    lea rsi,[k_http_503]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_loading]
    mov r8d,K_ERR_LOADING_LEN
    call http_send_simple
.out:
    pop r13
    pop r12
    pop rbx
    ret
