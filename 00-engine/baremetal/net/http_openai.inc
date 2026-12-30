; ============================================================================
; net/http_openai.inc - Pure x86-64 NASM HTTP/1.1 + OpenAI SSE Server
;
; Endpoints served directly from x86-64 Ring 0 on TCP port 8080:
;   OPTIONS *                 -> 204 No Content
;   GET / or /index.html      -> 200 OK embedded dark-mode llm.asm Web Chat UI
;   GET /health               -> 200 OK liveness JSON
;   GET /v1/models            -> 200 OK OpenAI model list JSON
;   POST /v1/chat/completions -> OpenAI Chat Completions (stream: true SSE
;                                token-by-token OR stream: false JSON)
; ============================================================================

%define HTTP_MAX_MSGS       64
%define HTTP_MSG_ENTRY_SZ   24          ; { dq role; dq text_ptr; dq text_len; }
%define HTTP_MSG_TEXT_CAP   16384
%define HTTP_GEN_BUF_CAP    32768
%ifndef HM_CTX_POS
%define HM_CTX_POS 0
%endif
%define HTTP_RESP_BUF_CAP   131072
%define HTTP_SSE_BUF_CAP    2048

%include "hal/slot_mux.inc"   ; gpu-mux M1 slot table + tagged 2 MiB allocator

; Request struct passed to bm_http_generate(rdi=req, rsi=out_stats):
%define HREQ_MSGS_PTR       0
%define HREQ_MSG_COUNT      8
%define HREQ_MAX_TOKENS     16
%define HREQ_STREAM_CB      24
%define HREQ_CB_CTX         32

; Output stats struct filled by bm_http_generate:
%define HSTAT_PROMPT_TOKS   0
%define HSTAT_COMP_TOKS     8
%define HSTAT_TPS10         16
%define HSTAT_FINISH        24          ; 0="stop", 1="length", 2="abort"

; ----------------------------------------------------------------------------
; http_register_engine(rdi = bm_http_generate_fn_ptr)
; ----------------------------------------------------------------------------
; gpu-mux adaptation (llm.asm 11d589d): pointer store consumed by the
; /v1/models chain upstream; our endpoints still serve k_models_def.
http_set_model_name:
    mov [http_model_name],rdi
    ret

http_register_engine:
    mov [http_gen_fn],rdi
    ret

; ----------------------------------------------------------------------------
; Buffer append helpers (all bounds-checked against r14 = dst_end):
;   rdi = cursor, r14 = dst_end -> returns updated rdi
; ----------------------------------------------------------------------------
http_buf_puts:
    push rsi
.lp:
    mov al,[rsi]
    test al,al
    jz .done
    cmp rdi,r14
    jae .done
    mov [rdi],al
    inc rdi
    inc rsi
    jmp .lp
.done:
    pop rsi
    ret

http_buf_putn:
    push rcx
    push rsi
    mov rcx,r14
    sub rcx,rdi
    jbe .done
    cmp rdx,rcx
    cmova rdx,rcx
    mov rcx,rdx
    rep movsb
.done:
    pop rsi
    pop rcx
    ret

http_buf_u64:
    push rbx
    push rcx
    push rdx
    sub rsp,32
    lea rbx,[rsp+31]
    mov byte [rbx],0
    test rax,rax
    jnz .div
    dec rbx
    mov byte [rbx],'0'
    jmp .emit
.div:
    test rax,rax
    jz .emit
    xor edx,edx
    mov ecx,10
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    jmp .div
.emit:
    mov rsi,rbx
    call http_buf_puts
    add rsp,32
    pop rdx
    pop rcx
    pop rbx
    ret

http_buf_fixed1:
    push rbx
    push rcx
    push rdx
    xor edx,edx
    mov ecx,10
    div rcx                             ; rax=int, rdx=tenths
    mov rbx,rdx
    call http_buf_u64
    cmp rdi,r14
    jae .done
    mov byte [rdi],'.'
    inc rdi
    cmp rdi,r14
    jae .done
    add bl,'0'
    mov [rdi],bl
    inc rdi
.done:
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; json_escape_append(rdi=dst, r14=dst_end, rsi=src, rdx=src_len) -> rdi
; Escapes ", \, \n, \r, \t, and control bytes < 0x20 as \u00XX.
; ----------------------------------------------------------------------------
json_escape_append:
    push rbx
    push rcx
    push rsi
    push rdx
    mov rcx,rdx
.lp:
    test rcx,rcx
    jz .done
    movzx eax,byte [rsi]
    inc rsi
    dec rcx
    cmp al,'"'
    je .esc_q
    cmp al,'\'
    je .esc_bs
    cmp al,10
    je .esc_n
    cmp al,13
    je .esc_r
    cmp al,9
    je .esc_t
    cmp al,32
    jb .esc_u
    cmp rdi,r14
    jae .done
    mov [rdi],al
    inc rdi
    jmp .lp
.esc_q:
    mov bl,'"'
    jmp .two
.esc_bs:
    mov bl,'\'
    jmp .two
.esc_n:
    mov bl,'n'
    jmp .two
.esc_r:
    mov bl,'r'
    jmp .two
.esc_t:
    mov bl,'t'
.two:
    lea rax,[rdi+2]
    cmp rax,r14
    ja .done
    mov byte [rdi],'\'
    mov [rdi+1],bl
    add rdi,2
    jmp .lp
.esc_u:
    lea rbx,[rdi+6]
    cmp rbx,r14
    ja .done
    mov dword [rdi],'\u00'              ; little-endian: '\','u','0','0'
    mov edx,eax
    shr edx,4
    and edx,0xf
    add dl,'0'
    cmp dl,'9'
    jbe .h1
    add dl,39                           ; lowercase a-f
.h1:
    mov [rdi+4],dl
    and eax,0xf
    add al,'0'
    cmp al,'9'
    jbe .h2
    add al,39
.h2:
    mov [rdi+5],al
    add rdi,6
    jmp .lp
.done:
    pop rdx
    pop rsi
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_send_simple(rdi=tcb, rsi=status_line, rdx=content_type,
;                  rcx=body_ptr, r8d=body_len)
; Sends HTTP/1.1 response with Content-Length + Connection: close.
; ----------------------------------------------------------------------------
http_send_simple:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi                         ; tcb
    mov r12,rcx                         ; body_ptr
    mov r13d,r8d                        ; body_len

    lea rdi,[http_hdr_buf]
    lea r14,[rdi+1020]
    ; Status line (e.g. "HTTP/1.1 200 OK\r\n")
    call http_buf_puts
    ; Content-Type header
    lea rsi,[k_http_ct_hdr]
    call http_buf_puts
    mov rsi,rdx
    call http_buf_puts
    lea rsi,[k_http_crlf]
    call http_buf_puts
    ; Connection: close + Content-Length
    lea rsi,[k_http_close_cl]
    call http_buf_puts
    mov eax,r13d
    call http_buf_u64
    lea rsi,[k_http_hdr_end]
    call http_buf_puts

    ; Send headers
    lea rsi,[http_hdr_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov rdi,rbx
    call tcp_send
    test eax,eax
    jz .done
    ; Send body if any
    test r13d,r13d
    jz .done
    mov rdi,rbx
    mov rsi,r12
    mov edx,r13d
    call tcp_send
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Case-insensitive ASCII prefix match: http_istarts(rdi=hay, rsi=needle, ecx=len)
; Returns eax = 1 match / 0 mismatch.
; ----------------------------------------------------------------------------
http_istarts:
    push rdi
    push rsi
    push rcx
.lp:
    test ecx,ecx
    jz .ok
    movzx eax,byte [rdi]
    movzx edx,byte [rsi]
    cmp al,'A'
    jb .n1
    cmp al,'Z'
    ja .n1
    or al,32
.n1:
    cmp dl,'A'
    jb .n2
    cmp dl,'Z'
    ja .n2
    or dl,32
.n2:
    cmp al,dl
    jne .no
    inc rdi
    inc rsi
    dec ecx
    jmp .lp
.ok:
    mov eax,1
    pop rcx
    pop rsi
    pop rdi
    ret
.no:
    xor eax,eax
    pop rcx
    pop rsi
    pop rdi
    ret

; Exact ASCII string match against bounded slice:
; http_slice_eq(rdi=slice, esi=slice_len, rdx=zstr) -> eax = 1 / 0
http_slice_eq:
    push rdi
    push rdx
    xor ecx,ecx
.lp:
    mov al,[rdx+rcx]
    test al,al
    jz .end_z
    cmp ecx,esi
    jae .no
    cmp [rdi+rcx],al
    jne .no
    inc ecx
    jmp .lp
.end_z:
    cmp ecx,esi
    jne .no
    mov eax,1
    pop rdx
    pop rdi
    ret
.no:
    xor eax,eax
    pop rdx
    pop rdi
    ret

; ----------------------------------------------------------------------------
; JSON Parser Helpers (bounds-checked against r15 = json_end)
; ----------------------------------------------------------------------------
json_skip_ws:
.lp:
    cmp rsi,r15
    jae .done
    mov al,[rsi]
    cmp al,' '
    je .adv
    cmp al,9
    je .adv
    cmp al,10
    je .adv
    cmp al,13
    je .adv
.done:
    ret
.adv:
    inc rsi
    jmp .lp

; Parse 4 hex digits at [rsi..rsi+4) -> eax = u16 (or -1), advances rsi by 4
json_hex4:
    lea rax,[rsi+4]
    cmp rax,r15
    ja .bad
    xor eax,eax
    mov ecx,4
.lp:
    shl eax,4
    movzx edx,byte [rsi]
    inc rsi
    cmp dl,'0'
    jb .bad
    cmp dl,'9'
    jbe .dig
    or dl,32
    cmp dl,'a'
    jb .bad
    cmp dl,'f'
    ja .bad
    sub dl,'a'-10
    jmp .add
.dig:
    sub dl,'0'
.add:
    or eax,edx
    dec ecx
    jnz .lp
    ret
.bad:
    mov eax,-1
    ret

; json_parse_string(rsi=at_quote, r15=end, rdi=dst_or_0, rdx=dst_cap)
; -> rsi = byte after closing '"', rax = written_len (or -1 on syntax error)
json_parse_string:
    push rbx
    push r12
    push r13
    cmp rsi,r15
    jae .err
    cmp byte [rsi],'"'
    jne .err
    inc rsi
    mov r12,rdi                         ; dst (0 = skip mode)
    xor r13d,r13d                       ; written_len
    mov rbx,rdx                         ; dst_cap

.lp:
    cmp rsi,r15
    jae .err
    movzx eax,byte [rsi]
    inc rsi
    cmp al,'"'
    je .ok
    cmp al,'\'
    je .esc
    jmp .emit_byte

.esc:
    cmp rsi,r15
    jae .err
    movzx eax,byte [rsi]
    inc rsi
    cmp al,'"'
    je .emit_byte
    cmp al,'\'
    je .emit_byte
    cmp al,'/'
    je .emit_byte
    cmp al,'n'
    je .ch_n
    cmp al,'r'
    je .ch_r
    cmp al,'t'
    je .ch_t
    cmp al,'b'
    je .ch_b
    cmp al,'f'
    je .ch_f
    cmp al,'u'
    je .ch_u
    jmp .emit_byte
.ch_n:
    mov al,10
    jmp .emit_byte
.ch_r:
    mov al,13
    jmp .emit_byte
.ch_t:
    mov al,9
    jmp .emit_byte
.ch_b:
    mov al,8
    jmp .emit_byte
.ch_f:
    mov al,12
    jmp .emit_byte
.ch_u:
    call json_hex4
    cmp eax,-1
    je .err
    ; Encode BMP scalar eax as UTF-8 (1, 2, or 3 bytes)
    cmp eax,0x80
    jb .emit_byte
    cmp eax,0x800
    jb .u2
    ; 3-byte UTF-8: 1110xxxx 10xxxxxx 10xxxxxx
    mov edx,eax
    shr edx,12
    or edx,0xe0
    call .put_dl
    mov edx,eax
    shr edx,6
    and edx,0x3f
    or edx,0x80
    call .put_dl
    mov edx,eax
    and edx,0x3f
    or edx,0x80
    call .put_dl
    jmp .lp
.u2:
    mov edx,eax
    shr edx,6
    or edx,0xc0
    call .put_dl
    mov edx,eax
    and edx,0x3f
    or edx,0x80
    call .put_dl
    jmp .lp

.emit_byte:
    mov edx,eax
    call .put_dl
    jmp .lp

.put_dl:
    test r12,r12
    jz .put_ret
    cmp r13,rbx
    jae .put_ret
    mov [r12+r13],dl
    inc r13
.put_ret:
    ret

.ok:
    mov rax,r13
    pop r13
    pop r12
    pop rbx
    ret
.err:
    mov rax,-1
    pop r13
    pop r12
    pop rbx
    ret

; json_skip_value(rsi=ptr, r15=end) -> eax = 1 skipped / 0 invalid, rsi = after value
json_skip_value:
    call json_skip_ws
    cmp rsi,r15
    jae .bad
    mov al,[rsi]
    cmp al,'"'
    je .str
    cmp al,'{'
    je .nest
    cmp al,'['
    je .nest
    ; Primitive (number / true / false / null): advance until delimiter
    mov rdx,rsi
.prim:
    cmp rsi,r15
    jae .prim_done
    mov al,[rsi]
    cmp al,','
    je .prim_done
    cmp al,'}'
    je .prim_done
    cmp al,']'
    je .prim_done
    cmp al,' '
    je .prim_done
    cmp al,9
    je .prim_done
    cmp al,10
    je .prim_done
    cmp al,13
    je .prim_done
    inc rsi
    jmp .prim
.prim_done:
    cmp rsi,rdx
    je .bad
    mov eax,1
    ret
.str:
    xor edi,edi
    xor edx,edx
    call json_parse_string
    cmp rax,-1
    je .bad
    mov eax,1
    ret
.nest:
    push rbx
    xor ebx,ebx                         ; nesting depth
.nlp:
    cmp rsi,r15
    jae .nbad
    mov al,[rsi]
    cmp al,'"'
    jne .not_q
    xor edi,edi
    xor edx,edx
    call json_parse_string
    cmp rax,-1
    je .nbad
    jmp .nlp
.not_q:
    inc rsi
    cmp al,'{'
    je .inc
    cmp al,'['
    je .inc
    cmp al,'}'
    je .dec
    cmp al,']'
    je .dec
    jmp .nlp
.inc:
    inc ebx
    jmp .nlp
.dec:
    dec ebx
    jnz .nlp
    pop rbx
    mov eax,1
    ret
.nbad:
    pop rbx
.bad:
    xor eax,eax
    ret

; json_parse_int(rsi=ptr, r15=end) -> rax=val, rsi=after_digits
json_parse_int:
    call json_skip_ws
    xor eax,eax
    cmp rsi,r15
    jae .done
    cmp byte [rsi],'-'
    jne .lp
    inc rsi
.lp:
    cmp rsi,r15
    jae .done
    movzx edx,byte [rsi]
    sub edx,'0'
    cmp edx,9
    ja .done
    imul rax,10
    add rax,rdx
    inc rsi
    jmp .lp
.done:
    ret

; ----------------------------------------------------------------------------
; http_parse_chat_json(rdi=body, rsi=body_len) -> eax = 1 ok / 0 bad
; Extracts: http_req_stream (0/1), http_req_max_tokens (1..2048),
;           http_msgs[0..http_req_msg_count) with unescaped content!
; ----------------------------------------------------------------------------
http_parse_chat_json:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov byte [http_req_stream],0
    mov qword [http_req_max_tokens],1024
    mov qword [http_req_msg_count],0
    lea rax,[http_msg_text_buf]
    mov [http_msg_text_cur],rax

    mov r15,rdi
    add r15,rsi                         ; r15 = json_end
    mov rsi,rdi                         ; rsi = cursor
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'{'
    jne .fail
    inc rsi

.top_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .done_top
    cmp byte [rsi],'}'
    je .done_top
    cmp byte [rsi],','
    jne .top_key
    inc rsi
    jmp .top_lp

.top_key:
    lea rdi,[http_json_key]
    mov edx,60
    call json_parse_string
    cmp rax,-1
    je .fail
    mov r12,rax                         ; key_len
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],':'
    jne .fail
    inc rsi
    call json_skip_ws

    ; Match "stream"
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_stream]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .chk_maxtok
    ; Parse boolean true/false
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'t'
    jne .st_false
    mov byte [http_req_stream],1
.st_false:
    call json_skip_value
    test eax,eax
    jz .fail
    jmp .top_lp

.chk_maxtok:
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_max_tokens]
    call http_slice_eq
    test eax,eax
    jnz .is_mt
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_max_comp]
    call http_slice_eq
.is_mt:
    pop rsi
    test eax,eax
    jz .chk_msgs
    call json_parse_int
    cmp rax,1
    jae .mt_lo
    mov eax,1
.mt_lo:
    cmp rax,4096
    jbe .mt_hi
    mov eax,4096
.mt_hi:
    mov [http_req_max_tokens],rax
    call json_skip_value                ; skip any fractional suffix if present
    jmp .top_lp

.chk_msgs:
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_messages]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .skip_top_val

    ; Parse messages array: [ { "role": "...", "content": "..." }, ... ]
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'['
    jne .fail
    inc rsi

.msg_arr_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],']'
    je .msg_arr_end
    cmp byte [rsi],','
    jne .msg_obj
    inc rsi
    jmp .msg_arr_lp

.msg_obj:
    cmp byte [rsi],'{'
    jne .fail
    inc rsi
    mov r13d,1                          ; default role = 1 (user)
    mov r14,[http_msg_text_cur]         ; content_ptr
    xor ebx,ebx                         ; content_len

.mfield_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'}'
    je .mobj_end
    cmp byte [rsi],','
    jne .mfield_key
    inc rsi
    jmp .mfield_lp

.mfield_key:
    lea rdi,[http_json_key]
    mov edx,60
    call json_parse_string
    cmp rax,-1
    je .fail
    mov r12,rax                         ; field key_len
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],':'
    jne .fail
    inc rsi
    call json_skip_ws

    ; Check "role"
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_role]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .chk_mcontent
    lea rdi,[http_json_val]
    mov edx,30
    call json_parse_string
    cmp rax,-1
    je .fail
    push rsi
    lea rdi,[http_json_val]
    mov esi,eax
    lea rdx,[k_jr_system]
    call http_slice_eq
    test eax,eax
    jz .r_asst
    xor r13d,r13d                       ; 0 = system
    jmp .r_done
.r_asst:
    lea rdi,[http_json_val]
    lea rdx,[k_jr_assistant]
    call http_slice_eq
    test eax,eax
    jz .r_user
    mov r13d,2                          ; 2 = assistant
    jmp .r_done
.r_user:
    mov r13d,1                          ; 1 = user
.r_done:
    pop rsi
    jmp .mfield_lp

.chk_mcontent:
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_content]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .skip_mval

    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'"'
    jne .chk_content_arr
    ; Plain string content: decode directly into http_msg_text_cur!
    mov r14,[http_msg_text_cur]
    lea rdx,[http_msg_text_buf + HTTP_MSG_TEXT_CAP - 1]
    sub rdx,r14
    jbe .skip_mval
    mov rdi,r14
    call json_parse_string
    cmp rax,-1
    je .fail
    mov rbx,rax
    add [http_msg_text_cur],rax
    jmp .mfield_lp

.chk_content_arr:
    cmp byte [rsi],'['
    jne .skip_mval
    ; OpenAI multi-part content array: [{"type":"text","text":"..."}]
    inc rsi
    mov r14,[http_msg_text_cur]
    xor ebx,ebx
.carr_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],']'
    je .carr_end
    cmp byte [rsi],','
    jne .cpart
    inc rsi
    jmp .carr_lp
.cpart:
    cmp byte [rsi],'{'
    jne .cpart_skip
    inc rsi
.cpart_f:
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'}'
    je .cpart_done
    cmp byte [rsi],','
    jne .cpart_k
    inc rsi
    jmp .cpart_f
.cpart_k:
    lea rdi,[http_json_key]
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
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_text]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .cpart_sv
    mov rdi,[http_msg_text_cur]
    lea rdx,[http_msg_text_buf + HTTP_MSG_TEXT_CAP - 1]
    sub rdx,rdi
    jbe .cpart_sv
    call json_parse_string
    cmp rax,-1
    je .fail
    add [http_msg_text_cur],rax
    add rbx,rax
    jmp .cpart_f
.cpart_sv:
    call json_skip_value
    test eax,eax
    jz .fail
    jmp .cpart_f
.cpart_done:
    inc rsi
    jmp .carr_lp
.cpart_skip:
    call json_skip_value
    test eax,eax
    jz .fail
    jmp .carr_lp
.carr_end:
    inc rsi
    jmp .mfield_lp

.skip_mval:
    call json_skip_value
    test eax,eax
    jz .fail
    jmp .mfield_lp

.mobj_end:
    inc rsi                             ; consume '}'
    ; Store message entry if slots remain
    mov rax,[http_req_msg_count]
    cmp rax,HTTP_MAX_MSGS
    jae .msg_arr_lp
    imul rcx,rax,HTTP_MSG_ENTRY_SZ
    lea rdi,[http_msgs]
    mov [rdi+rcx+0],r13                 ; role (0=sys, 1=user, 2=asst)
    mov [rdi+rcx+8],r14                 ; text_ptr
    mov [rdi+rcx+16],rbx                ; text_len
    inc qword [http_req_msg_count]
    jmp .msg_arr_lp

.msg_arr_end:
    inc rsi                             ; consume ']'
    jmp .top_lp

.skip_top_val:
    call json_skip_value
    test eax,eax
    jz .fail
    jmp .top_lp

.done_top:
    cmp qword [http_req_msg_count],1
    jb .fail
    mov eax,1
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_sse_emit_bytes(rdi=tcb, rsi=bytes_ptr, edx=len) -> eax = 1 ok / 0 abort
; Formats one OpenAI chat.completion.chunk SSE event and sends over TCP!
; ----------------------------------------------------------------------------
http_sse_emit_bytes:
    test edx,edx
    jz .ok
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi                         ; tcb
    mov r12,rsi                         ; bytes_ptr
    mov r13d,edx                        ; len

    lea rdi,[http_sse_buf]
    lea r14,[rdi+HTTP_SSE_BUF_CAP-4]
    lea rsi,[k_sse_pre_a]
    call http_buf_puts
%ifdef QWEN35_ENGINE
    mov rsi,[llm_info_cur+LLM_INFO_NAME_PTR]
    test rsi,rsi
    jnz .sse_mn
%endif
    lea rsi,[k_models_def]
.sse_mn:
    call http_buf_puts
    lea rsi,[k_sse_pre_b]
    call http_buf_puts
    mov rsi,r12
    mov edx,r13d
    call json_escape_append
    lea rsi,[k_sse_post]
    call http_buf_puts

    lea rsi,[http_sse_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov rdi,rbx
    call tcp_send
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.ok:
    mov eax,1
    ret

; ----------------------------------------------------------------------------
; http_sse_token_cb(rdi=bytes_ptr, esi=bytes_len, rdx=tcb) -> eax = 1 / 0 abort
; Buffers trailing incomplete UTF-8 lead/continuation bytes so every SSE JSON
; chunk contains strictly valid UTF-8, then flushes live over TCP!
; ----------------------------------------------------------------------------
http_sse_token_cb:
    push rbx
    push r12
    push r13
    push r14

    mov rbx,rdx                         ; tcb
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .abort

    ; Append incoming bytes to http_utf8_carry[carry_len..]
    mov r12d,[http_utf8_len]
    mov eax,256
    sub eax,r12d
    cmp esi,eax
    cmova esi,eax
    mov r13d,esi
    test r13d,r13d
    jz .poll_only

    lea r14,[http_utf8_carry]
    push rdi
    mov rsi,rdi
    lea rdi,[r14+r12]
    mov ecx,r13d
    rep movsb
    pop rdi
    add r12d,r13d                       ; r12d = total buffered bytes

    ; Inspect up to last 3 bytes for an incomplete trailing UTF-8 sequence
    mov r13d,r12d                       ; flush_len = total
    xor ecx,ecx                         ; back = 0..2
.chk_tail:
    cmp ecx,3
    jae .do_flush
    mov eax,r12d
    dec eax
    sub eax,ecx                         ; idx = total - 1 - back
    js .do_flush
    movzx edx,byte [r14+rax]
    cmp dl,0x80
    jb .do_flush                        ; ASCII byte -> complete!
    cmp dl,0xc0
    jb .is_cont                         ; continuation byte 10xxxxxx -> keep looking back
    ; Found UTF-8 lead byte at idx: compute expected sequence length (2/3/4)
    mov r8d,2
    cmp dl,0xe0
    jb .have_exp
    mov r8d,3
    cmp dl,0xf0
    jb .have_exp
    mov r8d,4
.have_exp:
    lea r9d,[ecx+1]                     ; actual bytes present from lead to end
    cmp r9d,r8d
    jae .do_flush                       ; complete multibyte sequence!
    mov r13d,eax                        ; hold back incomplete [idx .. total)
    jmp .do_flush
.is_cont:
    inc ecx
    jmp .chk_tail

.do_flush:
    ; Emit [0 .. flush_len) as SSE chunk if > 0
    test r13d,r13d
    jz .save_rem
    mov rdi,rbx
    mov rsi,r14
    mov edx,r13d
    call http_sse_emit_bytes
    test eax,eax
    jz .abort

.save_rem:
    ; Shift held-back trailing bytes [flush_len .. total) to start of carry buf
    mov ecx,r12d
    sub ecx,r13d
    mov [http_utf8_len],ecx
    test ecx,ecx
    jz .poll_only
    mov rdi,r14
    lea rsi,[r14+r13]
    rep movsb

.poll_only:
    call net_poll
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .abort
    mov eax,1
    jmp .out
.abort:
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_buf_token_cb(rdi=bytes_ptr, esi=bytes_len, rdx=tcb) -> eax = 1 / 0 abort
; Non-streaming collector: appends tokens into http_gen_buf & keeps NIC alive.
; ----------------------------------------------------------------------------
http_buf_token_cb:
    push rbx
    mov rbx,rdx                         ; tcb
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .abort
    mov eax,[http_gen_len]
    mov ecx,HTTP_GEN_BUF_CAP
    sub ecx,eax
    jbe .poll
    cmp esi,ecx
    cmova esi,ecx
    mov ecx,esi
    mov rsi,rdi
    lea rdi,[http_gen_buf]
    add rdi,rax
    add [http_gen_len],ecx
    rep movsb
.poll:
    call net_poll
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .abort
    mov eax,1
    pop rbx
    ret
.abort:
    xor eax,eax
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_log_chat_done(edi=client_ip_nbo, rsi=comp_toks, rdx=tps10)
; Prints compact colored LAN request line in left chat pane & COM1 without
; breaking the interactive You> prompt!
; ----------------------------------------------------------------------------
http_log_chat_done:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi                        ; client_ip
    mov r13,rsi                         ; comp_toks
    mov r14,rdx                         ; tps10
    mov ebx,[foreground]

    call nl
    mov edi,0x0022d3ee                  ; electric teal
    call ui_set_fg
    say k_lan_log0
    lea rdi,[net_fmt_buf]
    mov esi,r12d
    call net_fmt_ip
    lea rdi,[net_fmt_buf]
    call puts
    say k_lan_log1
    mov rax,r13
    call print_dec
    say k_lan_log2
    mov rax,r14
    xor edx,edx
    mov ecx,10
    div rcx
    push rdx
    call print_dec
    mov al,'.'
    call emit
    pop rax
    call print_dec
    say k_lan_log3
    call nl

    ; Re-display interactive You> prompt if TUI chat is active
    cmp byte [tui_active],0
    je .rest_fg
%ifdef QWEN35_ENGINE
    mov edi,[os_theme+TH_YOU_FG]
%else
    mov edi,0x004ade80                  ; lime green You>
%endif
    call ui_set_fg
    say k_ui_you
.rest_fg:
    mov [foreground],ebx
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; b64_decode(rsi=src, r8=len, rdi=dst) -> rax = bytes written. Skips
; whitespace/punctuation, stops at '=' padding. Preserves rbx, r11.
b64_decode:
    push rbx
    push r11
    mov r11,rdi
    xor eax,eax
    xor r9d,r9d
.b64_lp:
    test r8,r8
    jz .b64_done
    movzx ebx,byte [rsi]
    inc rsi
    dec r8
    cmp bl,0x3d
    je .b64_done
    cmp bl,0x20
    jb .b64_lp
    cmp bl,0x41
    jb .b64_num
    cmp bl,0x5b
    jb .b64_up
    cmp bl,0x61
    jb .b64_lp
    cmp bl,0x7b
    jb .b64_lo
    jmp .b64_lp
.b64_up:
    sub bl,0x41
    jmp .b64_acc
.b64_lo:
    sub bl,0x47
    jmp .b64_acc
.b64_num:
    cmp bl,0x2b
    je .b64_62
    cmp bl,0x2f
    je .b64_63
    cmp bl,0x30
    jb .b64_lp
    cmp bl,0x3a
    jae .b64_lp
    sub bl,0x30
    add bl,52
    jmp .b64_acc
.b64_62:
    mov bl,62
    jmp .b64_acc
.b64_63:
    mov bl,63
.b64_acc:
    shl eax,6
    or eax,ebx
    add r9d,6
    cmp r9d,8
    jb .b64_lp
    sub r9d,8
    mov edx,eax
    mov ecx,r9d
    shr edx,cl
    mov [rdi],dl
    inc rdi
    jmp .b64_lp
.b64_done:
    mov rax,rdi
    sub rax,r11
    pop r11
    pop rbx
    ret

; http_handle_chat(rdi=tcb, rsi=body_ptr, edx=body_len)
; Executes real bare-metal Qwen3.5 inference for POST /v1/chat/completions!
; ----------------------------------------------------------------------------
http_handle_chat:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,16
    mov eax,[http_active_slot]
    mov [rsp+0],eax
    mov rbx,rdi                         ; tcb
    cmp qword [q35_env+384],0
    je .ent_nodbg
    say k_db2_ent
    mov rax,rbx
    call hndbg_hex32
    movzx eax,byte [g_http_gen_active]
    call hndbg_hex32
    mov rax,[http_gen_req+32]
    call hndbg_hex32
    call nl
.ent_nodbg:

    ; gpu-mux slot routing (OpenAI-compatible): JSON "model" field is
    ; the primary selector; X-Endpoint-Id header is fallback only.
    ; Unconstrained (0) keeps legacy single-engine behaviour.
    mov r14,rsi
    mov r15d,edx
    mov rsi,r14
    mov edx,r15d
    call http_resolve_slot
    cmp eax,-1
    je .route_404
    cmp eax,-2
    je .route_503
    mov rsi,r14
    mov edx,r15d
    jmp .route_ok
.route_404:
    mov rdi,rbx
    lea rsi,[k_http_404]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_nomodel]
    mov r8d,K_ERR_NOMODEL_LEN
    call http_send_simple
    jmp .done
.route_503:
    mov rdi,rbx
    lea rsi,[k_http_503]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_loading]
    mov r8d,K_ERR_LOADING_LEN
    call http_send_simple
    jmp .done
.route_ok:
    cmp dword [http_active_slot],2
    jge .route_404

    ; Check inference engine callback is registered
    cmp qword [http_gen_fn],0
    jne .have_eng
    mov rdi,rbx
    lea rsi,[k_http_503]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_noeng]
    mov r8d,K_ERR_NOENG_LEN
    call http_send_simple
    jmp .done

.have_eng:
    ; If another generation is live on a distinct TCB, defer this request cleanly
    ; when nested context is already occupied OR when dual-arch mode targets the
    ; exact same LLM slot (preventing KV clobber before http_parse_chat_json).
    cmp byte [g_http_gen_active],0
    je .adm_parse
    mov rax,[http_gen_req+HREQ_CB_CTX]
    test rax,rax
    jz .adm_parse
    cmp rax,rbx
    je .adm_parse
    cmp byte [rax+TCB_STATE],TCP_CLOSED
    je .adm_parse
    cmp byte [g_http_nested],0
    jne .adm_defer_tcb
    cmp byte [g_wts2_present],0
    je .adm_parse
    mov eax,[http_active_slot]
    cmp eax,[g_http_cur_slot]
    jne .adm_parse
.adm_defer_tcb:
    and byte [rbx+TCB_FLAGS],~TCB_F_HTTP_DONE
    mov byte [g_http_defer_close],1
    xor eax,eax
    jmp .done
.adm_parse:
    ; Parse JSON body
    mov rdi,rsi
    mov esi,edx
    call http_parse_chat_json
    test eax,eax
    jnz .json_ok
    mov rdi,rbx
    lea rsi,[k_http_400]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_badjson]
    mov r8d,K_ERR_BADJSON_LEN
    call http_send_simple
    jmp .done

.json_ok:
    cld
    cmp byte [g_http_nested],0
    jne .img_skip
    mov rax,[q35_env+296]
    test rax,rax
    je .img_skip
    xor r9d,r9d
.img_find:
    cmp r9,r15
    jae .img_skip
    lea rsi,[k_image_url]
    lea rdi,[r14+r9]
    mov ecx,9
    repe cmpsb
    je .img_found
    inc r9
    jmp .img_find
; Emit eax as 8 hex chars over serial (macro-local labels).
%macro HEXQ 0
    push rdi
    push rax
    mov edi,8
%%hl:
    rol eax,4
    push rax
    and eax,15
    cmp eax,10
    jb %%hd
    add eax,87
    jmp %%ho
%%hd:
    add eax,48
%%ho:
    call emit_serial_only
    pop rax
    dec edi
    jnz %%hl
    pop rax
    pop rdi
%endmacro
.img_found:
    lea rsi,[r14+r9]
    mov r8,r15
    sub r8,r9
    ; Payload starts after the data-URL marker base64,: the first comma
    ; after the key hit lands between JSON keys when image_url also
    ; appears as a message type. Manual byte scan (repe cmpsb proved
    ; unreliable at this point: ES/DF state).
.img_cscan:
    cmp r8,7
    jb .img_skip
    lea rdi,[k_img_b64mark]
    xor ecx,ecx
.img_cchk:
    movzx eax,byte [rsi+rcx]
    cmp al,[rdi+rcx]
    jne .img_cstep
    inc ecx
    cmp ecx,7
    jb .img_cchk
    add rsi,7
    sub r8,7
    jmp .img_b64
.img_cstep:
    inc rsi
    dec r8
    jmp .img_cscan
.img_b64:
    mov r10,rsi
    mov r9,rsi
    xor edx,edx
    mov rcx,r8
.img_qscan:
    test rcx,rcx
    jz .img_have
    cmp byte [r9],0x22
    je .img_have
    inc r9
    inc rdx
    dec rcx
    jmp .img_qscan
.img_have:
    mov rsi,r10
    mov r8,rdx
    mov rdi,[q35_env+296]
    call b64_decode
    mov qword [q35_env+288],1
    mov byte [g_http_image],1
    mov qword [g_http_imgpos],0
    mov byte [g_http_imgpos_valid],0
.img_skip:
    mov byte [net_in_infer],1
    ; Claim this TCB: nested dispatch from generation callbacks (net_poll
    ; between tokens) must never re-enter http_try_handle on it.
    or byte [rbx+TCB_FLAGS],TCB_F_HTTP_DONE
    ; P1: if another generation is running (we were dispatched nested from
    ; its token callback), save its agent/HTTP globals and switch the
    ; engine to ctx1 before the resets below clobber them.
    cmp byte [g_http_gen_active],0
    je .nest_skip
    ; round23: outer must be a LIVE distinct TCB (gen_active is
    ; sticky: set at gen start, never cleared -> post-demo chats
    ; would self-register as partner of a dead generation)
    mov rax,[http_gen_req+HREQ_CB_CTX]
    test rax,rax
    jz .nest_skip
    cmp rax,rbx
    je .nest_skip
    cmp byte [rax+TCB_STATE],TCP_CLOSED
    je .nest_skip
    cmp byte [g_http_nested],0
    jne .nest_skip
    cmp byte [http_req_stream],0
    jne .nest_complete
    cmp byte [g_wts2_present],0
    jne .nest_complete
    cmp byte [seqb_valid],0
    je .seqb_ok
    mov byte [g_http_defer_close],1
    xor eax,eax
    jmp .done
.seqb_ok:
    cmp qword [q35_env+384],0
    je .reg_nodbg
    say k_db2_reg
    mov rax,rbx
    call hndbg_hex32
    call nl
.reg_nodbg:
    ; Non-streaming B: register as pending ctx1 sequence, run its first
    ; quantum now, and drive the rest from the outer run's token loop.
    call http_seqb_batched_register
    test eax,eax
    jnz .reg_defer
    call http_seqb_register
.reg_defer:
    mov byte [g_http_defer_close],1
    xor eax,eax
    jmp .done
.nest_complete:
    call http_nested_begin
    jmp .seqsw_done
.nest_skip:
    cmp dword [http_active_slot],-1
    je .seqsw_done
    mov eax,[http_active_slot]
    cmp eax,[g_http_cur_slot]
    je .seqsw_done
    mov r8d,eax
    mov edi,eax
    call llm_hal_ctx_switch
    mov [g_http_cur_slot],r8d
.seqsw_done:
    mov dword [http_utf8_len],0
    mov dword [http_gen_len],0

    ; Prepare http_gen_req struct
    lea r12,[http_gen_req]
    lea rax,[http_msgs]
    mov [r12+HREQ_MSGS_PTR],rax
    mov rax,[http_req_msg_count]
    mov [r12+HREQ_MSG_COUNT],rax
    mov rax,[http_req_max_tokens]
    mov [r12+HREQ_MAX_TOKENS],rax
    mov [r12+HREQ_CB_CTX],rbx

    cmp byte [http_req_stream],0
    je .do_nonstream

    ; === STREAMING SSE MODE ("stream": true) ===
    lea rax,[http_sse_token_cb]
    mov [r12+HREQ_STREAM_CB],rax

    ; Immediately send HTTP/1.1 200 OK SSE headers before first token!
    mov rdi,rbx
    lea rsi,[k_http_sse_hdr]
    mov edx,K_HTTP_SSE_HDR_LEN
    call tcp_send
    test eax,eax
    jz .fin_infer

    ; Invoke bare-metal Qwen3.5 engine!
    mov rdi,r12
    lea rsi,[http_gen_stats]
    call [http_gen_fn]

    ; Flush any residual UTF-8 carry bytes
    mov edx,[http_utf8_len]
    test edx,edx
    jz .sse_finish
    mov rdi,rbx
    lea rsi,[http_utf8_carry]
    call http_sse_emit_bytes
    mov dword [http_utf8_len],0

.sse_finish:
    ; Emit final finish_reason chunk + data: [DONE]\n\n
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .log_chat
    lea rdi,[http_sse_buf]
    lea r14,[rdi+HTTP_SSE_BUF_CAP-4]
    lea rsi,[k_sse_done_a]
    call http_buf_puts
%ifdef QWEN35_ENGINE
    mov rsi,[llm_info_cur+LLM_INFO_NAME_PTR]
    test rsi,rsi
    jnz .sd_mn
%endif
    lea rsi,[k_models_def]
.sd_mn:
    call http_buf_puts
    lea rsi,[k_sse_done_stop_b]
    cmp qword [http_gen_stats+HSTAT_FINISH],1
    jne .sd_b
    lea rsi,[k_sse_done_len_b]
.sd_b:
    call http_buf_puts
    lea rsi,[http_sse_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov rdi,rbx
    call tcp_send
    jmp .log_chat

.do_nonstream:
    ; === NON-STREAMING JSON MODE ("stream": false) ===
    lea rax,[http_buf_token_cb]
    mov [r12+HREQ_STREAM_CB],rax

    mov rdi,r12
    lea rsi,[http_gen_stats]
    call [http_gen_fn]

    ; Build OpenAI chat.completion JSON in http_resp_buf
    lea rdi,[http_resp_buf]
    lea r14,[rdi+HTTP_RESP_BUF_CAP-4]
    lea rsi,[k_cmpl_0a]
    call http_buf_puts
    cmp dword [http_active_slot],0
    jl .cm_nonslot
    push rdi
    mov edi,[http_active_slot]
    call slot_ctx_ptr
    pop rdi
    test rax,rax
    jz .cm_nonslot
    cmp byte [rax+SLOT_MODEL],0
    je .cm_nonslot
    lea rsi,[rax+SLOT_MODEL]
    jmp .cm_mn
.cm_nonslot:
%ifdef QWEN35_ENGINE
    mov rsi,[llm_info_cur+LLM_INFO_NAME_PTR]
    test rsi,rsi
    jnz .cm_mn
%endif
    lea rsi,[k_models_def]
.cm_mn:
    call http_buf_puts
    lea rsi,[k_cmpl_0b]
    call http_buf_puts
    lea rsi,[http_gen_buf]
    mov edx,[http_gen_len]
    call json_escape_append
    lea rsi,[k_cmpl_1]
    call http_buf_puts
    lea rsi,[k_fin_stop]
    cmp qword [http_gen_stats+HSTAT_FINISH],1
    jne .fr_ok
    lea rsi,[k_fin_length]
.fr_ok:
    call http_buf_puts
    lea rsi,[k_cmpl_2]
    call http_buf_puts
    mov rax,[http_gen_stats+HSTAT_PROMPT_TOKS]
    call http_buf_u64
    lea rsi,[k_cmpl_3]
    call http_buf_puts
    mov rax,[http_gen_stats+HSTAT_COMP_TOKS]
    call http_buf_u64
    lea rsi,[k_cmpl_4]
    call http_buf_puts
    mov rax,[http_gen_stats+HSTAT_PROMPT_TOKS]
    add rax,[http_gen_stats+HSTAT_COMP_TOKS]
    call http_buf_u64
    lea rsi,[k_cmpl_5]
    call http_buf_puts

    lea rcx,[http_resp_buf]
    mov r8,rdi
    sub r8,rcx
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    call http_send_simple

.log_chat:
    mov edi,[rbx+TCB_RIP]
    mov rsi,[http_gen_stats+HSTAT_COMP_TOKS]
    mov rdx,[http_gen_stats+HSTAT_TPS10]
    call http_log_chat_done

.fin_infer:
    cmp byte [g_http_nested],0
    je .fin_norm
    call http_nested_end
    jmp .fin_done
.fin_norm:
    mov byte [net_in_infer],0
.fin_done:
.done:
    mov eax,[rsp+0]
    mov [http_active_slot],eax
    add rsp,16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_audio_handle(rdi=tcb, rsi=body, edx=len)
; POST /v1/audio/transcriptions - OpenAI-compatible multipart WAV upload.
;
; ENV CONTRACT (q35_env in state.inc, loader <-> engine, 8-byte slots):
;   +432 ENV_AUDIO_PTR       audio PCM16 buffer VA (engine-published, 0 = not ready)
;   +440 ENV_AUDIO_CAP       audio buffer capacity in SAMPLES (engine-published)
;   +448 ENV_AUDIO_TRIG      trigger: loader writes 1 after copying samples
;   +456 ENV_AUDIO_CNT       sample count copied (engine consumes + clears)
;   +464 ENV_AUDIO_RESET     D7 session-start marker
;   +472 ENV_AUDIO_ENTRY     transcribe entry fn (engine-published)
;   +480 ENV_AUDIO_TEXT_PTR  result text VA (engine-published)
;   +488 ENV_AUDIO_TEXT_LEN  result text length (engine-published)
;   Dedicated block +432..+504: never overlaps the loader fn-pointer slots
;   +304..+352 (TLB invalidate, map pages, quiesce, nested byte, ...).
;   Loader rule: VA==0 or samples>cap -> 503. Else copy PCM16 samples to
;   [env+432], set [env+448]=1, [env+456]=count.
;   Slot resolution is deferred with engine consumption: the audio route is
;   pinned to the cohere endpoint until multi-slot binding lands.
;
; Parsing mirrors tests/test_audio_parse.py (host-side mirror): boundary=
; token out of raw headers (stop at CR/LF/space/quote/semicolon), file part
; found by filename= then CRLFCRLF header end, binary data up to the next
; \r\n--boundary delimiter bounded by body end; WAV walk over fmt/data
; chunks (LIST/fact and odd sizes skipped by even-size padding).
;
; Body cap note: requests live in the per-connection RX buffer
; (TCP_RX_BUF_CAP = 1114112, net/tcp_layout.inc); larger Content-Lengths are
; rejected with 413 upstream BEFORE this handler runs (http_openai .length).
; The cap fits a 512x512 PPM image_url body (~1.05 MB base64).
; ----------------------------------------------------------------------------
http_audio_handle:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,544                         ; [rsp] = expected closing delimiter
    cld                                 ; DF not guaranteed on handler entry
    mov rbx,rdi                         ; tcb
    mov r14,rsi                         ; body_ptr (headers are [r12, r14))
    mov r15d,edx                        ; body_len
    mov [rsp+528],r14
    mov [rsp+536],r15
    lea rax,[r12+9]
    cmp r14,rax
    jb .au_bmiss

    ; --- boundary= token out of the raw Content-Type header ---
    lea r13,[r14-9]                     ; last valid boundary= start (9 bytes)
    mov rdi,r12                         ; r12 = rx base, headers are [r12,r14)
.au_bscan:
    cmp rdi,r13
    ja .au_bmiss
    lea rsi,[k_boundary]
    xor eax,eax
.au_bcmp:
    movzx edx,byte [rdi+rax]
    cmp dl,[rsi+rax]
    jne .au_bnext
    inc eax
    cmp eax,k_boundary_len
    jb .au_bcmp
    lea rdi,[rdi+k_boundary_len]        ; token start
    mov rsi,rdi
.au_tscan:
    cmp rsi,r14
    jae .au_tend
    movzx eax,byte [rsi]
    cmp al,13                           ; CR
    je .au_tend
    cmp al,10                           ; LF
    je .au_tend
    cmp al,32                           ; space
    je .au_tend
    cmp al,34                           ; quote
    je .au_tend
    cmp al,59                           ; semicolon terminates the value
    je .au_tend
    inc rsi
    jmp .au_tscan
.au_tend:
    sub rsi,rdi
    jz .au_bmiss                        ; empty boundary token
    cmp rsi,256
    ja .au_bmiss                        ; bound delimiter on stack
    mov [http_aud_bptr],rdi
    mov [http_aud_blen],rsi

    ; --- file part: filename= -> CRLFCRLF -> data until \r\n--boundary ---
    cmp r15,9
    jb .au_bmiss
    lea r13,[r14+r15-9]
    mov rdi,r14
.au_fscan:
    cmp rdi,r13
    ja .au_bmiss
    lea rsi,[k_filename]
    xor eax,eax
.au_fcmp:
    movzx edx,byte [rdi+rax]
    cmp dl,[rsi+rax]
    jne .au_fnext
    inc eax
    cmp eax,k_filename_len
    jb .au_fcmp
    lea rdi,[rdi+k_filename_len]
    mov rsi,rdi
.au_hend:
    lea r13,[r14+r15-4]
    cmp rsi,r13
    ja .au_bmiss
    cmp dword [rsi],0x0a0d0a0d          ; CRLFCRLF ends the part headers
    je .au_hfound
    inc rsi
    jmp .au_hend
.au_hfound:
    add rsi,4                           ; first byte of the binary part data
    mov r12,rsi                         ; WAV pointer (rx base no longer needed)

    ; Build the expected closing delimiter "\r\n--" + boundary on the stack.
    lea rdi,[rsp]
    mov byte [rdi],13
    mov byte [rdi+1],10
    mov word [rdi+2],0x2d2d
    lea rdi,[rsp+4]
    mov rsi,[http_aud_bptr]
    mov rcx,[http_aud_blen]
    rep movsb
    mov r10,rdi
    sub r10,rsp                         ; delimiter length = 4 + blen
    mov rsi,r12
    lea r13,[r14+r15]
    sub r13,r10                         ; last valid delimiter start
.au_dscan:
    cmp rsi,r13
    ja .au_bmiss                        ; no closing boundary inside the body
    mov rdi,rsi
    xor ecx,ecx
.au_dcmp:
    cmp rcx,r10
    jae .au_dfound
    movzx eax,byte [rdi+rcx]
    cmp al,[rsp+rcx]
    jne .au_dnext
    inc rcx
    jmp .au_dcmp
.au_dnext:
    inc rsi
    jmp .au_dscan
.au_dfound:
    mov [rsp+512],rsi                   ; wav_end (before sub)
    sub rsi,r12                         ; data length (bounded by body end)
    mov [rsp+504],rsi                   ; save wav_len

    ; --- Optional multipart name="model" validation (outside [r12, wav_end)) ---
    mov r8,[rsp+528]                    ; body_ptr
    mov r9,[rsp+536]                    ; body_len
    cmp r9,16
    jb .au_model_done
    lea r13,[r8+r9-16]
    mov rdi,r8
.au_mscan:
    cmp rdi,r13
    ja .au_model_done
    cmp rdi,r12
    jb .au_mchk
    cmp rdi,[rsp+512]
    jae .au_mchk
    mov rdi,[rsp+512]                   ; skip binary WAV bytes
    jmp .au_mscan
.au_mchk:
    lea rsi,[k_mp_model]
    xor eax,eax
.au_mcmp:
    movzx edx,byte [rdi+rax]
    cmp dl,[rsi+rax]
    jne .au_mnext
    inc eax
    cmp eax,k_mp_model_len
    jb .au_mcmp
    ; Found name="model"; advance past CRLFCRLF to value start
    lea rsi,[rdi+k_mp_model_len]
    lea r13,[r8+r9-4]
.au_mhend:
    cmp rsi,r13
    ja .au_bmiss
    cmp dword [rsi],0x0a0d0a0d
    je .au_mhfound
    inc rsi
    jmp .au_mhend
.au_mhfound:
    add rsi,4                           ; model value start
    mov r14,rsi
    lea r13,[r8+r9]
    sub r13,r10                         ; r10 = closing delimiter len in [rsp]
.au_mdscan:
    cmp rsi,r13
    ja .au_bmiss
    xor ecx,ecx
.au_mdcmp:
    cmp rcx,r10
    jae .au_mdfound
    movzx eax,byte [rsi+rcx]
    cmp al,[rsp+rcx]
    jne .au_mdnext
    inc rcx
    jmp .au_mdcmp
.au_mdnext:
    inc rsi
    jmp .au_mdscan
.au_mdfound:
    sub rsi,r14                         ; model value len
.au_mtrim:
    test rsi,rsi
    jz .au_model_done                   ; empty -> treat as omitted
    movzx eax,byte [r14+rsi-1]
    cmp al,13
    je .au_mtrim_dec
    cmp al,10
    je .au_mtrim_dec
    cmp al,32
    je .au_mtrim_dec
    jmp .au_mtrim_done
.au_mtrim_dec:
    dec rsi
    jmp .au_mtrim
.au_mtrim_done:
    mov r15d,esi
    mov rdi,r14
    mov esi,r15d
    lea rdx,[k_aud_m_coh]
    call mux_slice_eq
    test eax,eax
    jnz .au_model_done
    mov rdi,r14
    mov esi,r15d
    lea rdx,[k_aud_m_alias]
    call mux_slice_eq
    test eax,eax
    jnz .au_model_done
    mov rdi,r14
    mov esi,r15d
    lea rdx,[k_aud_m_ep]
    call mux_slice_eq
    test eax,eax
    jnz .au_model_done
    mov rdi,r14
    mov esi,r15d
    call slot_find_by_model_slice
    cmp rax,2
    je .au_model_done
    mov rdi,r14
    mov esi,r15d
    call slot_find_by_endpoint_slice
    cmp rax,2
    je .au_model_done
    jmp .au_404
.au_mnext:
    inc rdi
    jmp .au_mscan
.au_model_done:
    mov rsi,[rsp+504]                   ; restore wav_len

    ; --- WAV walk: RIFF/WAVE + fmt/data chunks ---
    cmp rsi,12
    jb .au_bmiss
    cmp dword [r12],0x46464952          ; RIFF
    jne .au_bmiss
    cmp dword [r12+8],0x45564157        ; WAVE
    jne .au_bmiss
    mov r13d,esi                        ; part length (r13 = WAV length now)
    xor r8d,r8d                         ; fmt seen+valid
    xor r9d,r9d                         ; declared data size
    mov rdi,12
.au_wloop:
    lea rax,[r13-8]
    cmp rdi,rax
    ja .au_wdone
    mov eax,[r12+rdi+4]                 ; chunk size
    mov edx,edi
    add edx,8
    mov ecx,eax
    and ecx,-2                          ; payload padded to even bytes
    add edx,ecx
    cmp dword [r12+rdi],0x20746d66      ; fmt
    je .au_wfmt
    cmp dword [r12+rdi],0x61746164      ; data
    je .au_wdata
    mov rdi,rdx
    jmp .au_wloop
.au_wfmt:
    cmp eax,16
    jb .au_bmiss
    lea rax,[rdi+24]
    cmp rax,r13
    ja .au_bmiss                        ; fmt payload must fit in the part
    movzx eax,word [r12+rdi+8]          ; audioFormat
    cmp eax,1
    jne .au_bmiss
    movzx eax,word [r12+rdi+10]         ; channels
    cmp eax,1
    jne .au_bmiss
    mov eax,[r12+rdi+12]                ; sampleRate
    cmp eax,16000
    jne .au_bmiss
    movzx eax,word [r12+rdi+22]         ; bitsPerSample
    cmp eax,16
    jne .au_bmiss
    or r8d,1
    mov rdi,rdx
    jmp .au_wloop
.au_wdata:
    mov r9d,eax                         ; declared data size (chunk size from loop top)
    lea rax,[rdi+8]                     ; NOTE: no debug prints here - rdi is the chunk offset
    cmp rax,r13
    ja .au_bmiss
    mov [rsp+520],rax                   ; data payload offset
    mov rdi,rdx
    jmp .au_wloop
.au_wdone:
    test r8d,r8d
    jz .au_bmiss
    test r9d,r9d
    jz .au_bmiss
    mov rsi,r13
    sub rsi,[rsp+520]                   ; bytes present after data payload
    cmp r9,rsi
    cmova r9,rsi                        ; cap declared size at present bytes
    and r9,-2                           ; whole samples only
    jz .au_bmiss
    mov r13,r9                          ; sample bytes (r13 = data length)

    ; --- env contract: buffer VA + capacity; 503 until engine publishes ---
    shr r9,1                            ; r9 = total sample count (bytes/2)
    cmp qword [q35_env+432],0           ; ENV_AUDIO_PTR
    je .au_503
    mov rcx,[q35_env+440]               ; W = ENV_AUDIO_CAP (e.g. 40000 = 2.5s @ 16 kHz)
    test rcx,rcx
    jz .au_503
    cmp qword [q35_env+472],0           ; engine transcribe entry
    je .au_503
    mov rax,[rsp+520]                   ; part data payload offset
    add rax,r12                         ; + WAV pointer = pcm_base
    mov [rsp+0],rax                     ; [rsp+0]  = pcm_base
    mov [rsp+8],r9                      ; [rsp+8]  = total_samples
    mov [rsp+16],rcx                    ; [rsp+16] = W (window cap)
    mov rdx,rcx
    shr rdx,2                           ; fallback overlap = W/4 when W <= 8000
    cmp rcx,8000
    jbe .au_ov_ok
    mov edx,6400                        ; 0.4s seam overlap at 16 kHz (D7 2.1s stride)
.au_ov_ok:
    mov rax,rcx
    sub rax,rdx                         ; S = W - overlap (>= 1)
    mov [rsp+24],rax                    ; [rsp+24] = stride S
    mov qword [rsp+32],0                ; [rsp+32] = cur_off (samples)
    mov byte [rsp+40],1                 ; [rsp+40] = is_first_win
    mov byte [rsp+41],0                 ; [rsp+41] = is_last_win

.au_win_loop:
    mov r8,[rsp+8]                      ; total_samples
    mov rcx,[rsp+16]                    ; W
    cmp r8,rcx
    ja .au_win_multi
    xor edx,edx                         ; single window: win_off = 0
    mov r9,r8                           ; win_cnt = total_samples
    mov byte [rsp+41],1
    jmp .au_win_have
.au_win_multi:
    mov rdx,[rsp+32]                    ; cur_off
    mov rax,r8
    sub rax,rdx                         ; rem = total_samples - cur_off
    cmp rax,rcx
    ja .au_win_mid
    mov rdx,r8
    sub rdx,rcx                         ; snap final window to [total_samples - W, total_samples)
    mov r9,rcx
    mov byte [rsp+41],1
    jmp .au_win_have
.au_win_mid:
    mov r9,rcx
    mov rax,[rsp+24]
    add [rsp+32],rax                    ; cur_off += S
.au_win_have:
    mov rax,[rsp+0]
    lea rsi,[rax+rdx*2]                 ; window PCM16 start
    mov [rsp+48],rsi
    cld
    mov rdi,[q35_env+432]               ; PCM16 copy into the engine buffer
    mov rcx,r9
    shl rcx,1
    rep movsb
    mov qword [q35_env+448],1           ; ENV_AUDIO_TRIG
    mov [q35_env+456],r9                ; ENV_AUDIO_CNT
    mov qword [q35_env+464],0           ; ENV_AUDIO_RESET = 0 on continuation windows
    cmp byte [rsp+40],0
    je .au_noreset
    mov byte [rsp+40],0
    cmp byte [http_x_reset],0           ; D7: window 0 obeys X-Audio-Reset (default 1)
    je .au_noreset
    mov qword [q35_env+464],1           ; ENV_AUDIO_RESET
.au_noreset:

    ; --- serial dump: AU <count> <s0> <s1> <s2> <s3> (hndbg_* preserve regs) ---
    lea rdi,[k_hdAU]
    call hndbg_puts
    mov eax,r9d
    call hndbg_hex32
    lea rdi,[k_hdAUsp]
    call hndbg_puts
    mov rsi,[rsp+48]
    xor ecx,ecx
.au_dump:
    cmp ecx,4
    jae .au_dumped
    movsx eax,word [rsi+rcx*2]          ; sign-extended int16
    call hndbg_hex32
    lea rdi,[k_hdAUsp]
    call hndbg_puts
    inc ecx
    jmp .au_dump
.au_dumped:

    ; --- engine transcribe call (env+472 published by cohere engine) ---
    mov rax,[q35_env+472]
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    call rax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    cmp byte [rsp+41],0
    je .au_win_loop
    lea rdi,[http_resp_buf]
    lea r14,[rdi+HTTP_RESP_BUF_CAP-4]
    lea rsi,[k_aud_json0]
    call http_buf_puts
    mov rsi,[q35_env+480]
    mov edx,[q35_env+488]
    call json_escape_append
    lea rsi,[k_aud_json1]
    call http_buf_puts
    lea rcx,[http_resp_buf]
    mov r8,rdi
    sub r8,rcx
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    call http_send_simple
    jmp .au_out
.au_404:
    mov rdi,rbx
    lea rsi,[k_http_404]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_nomodel]
    mov r8d,K_ERR_NOMODEL_LEN
    call http_send_simple
    jmp .au_out
.au_503:
    mov rdi,rbx
    lea rsi,[k_http_503]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_audy]
    mov r8d,K_ERR_AUDY_LEN
    call http_send_simple
    jmp .au_out
.au_bmiss:
    mov rdi,rbx
    lea rsi,[k_http_400]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_aud]
    mov r8d,K_ERR_AUD_LEN
    call http_send_simple
.au_out:
    add rsp,544
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.au_bnext:                              ; boundary= mismatch: resync one byte
    inc rdi
    jmp .au_bscan
.au_fnext:                              ; filename= mismatch: resync one byte
    inc rdi
    jmp .au_fscan

%include "net/http_admin.inc"

; ----------------------------------------------------------------------------
%define HTTP_SEEN_HOST   1
%define HTTP_SEEN_LENGTH 2
%define HTTP_SEEN_AUTH   4
%define HTTP_AUTHORIZED  8
%define HTTP_EXPECT      16
%define HTTP_SEEN_CT     32
%define HTTP_CT_JSON     64

%ifdef QWEN35_ENGINE
; edi = caller supplied a system message. Return the HTTP tool permission.
http_tools_allowed:
    xor eax,eax
    test edi,edi
    jnz .done
    cmp byte [agent_http_tools],1
    jne .done
    movzx eax,byte [agent_tools_on]
.done:
    ret
%endif

; Generate two independent hardware-random words once during NIC startup.
; Keep protected routes closed if CPUID or either RDRAND retry loop fails.
http_init_token:
    cmp byte [http_token],0             ; network reinitialization in the same boot
    jne .ready
    push rbx
    lea rdi,[http_token]
    mov eax,1
    cpuid
    bt ecx,30
    jnc .unavailable
    lea rsi,[k_hex_digits]
    mov r8d,2
.word:
    mov ecx,10
.retry:
    rdrand rax
    jc .encode
    pause
    loop .retry
    jmp .unavailable
.encode:
    mov ecx,16
.nibble:
    rol rax,4
    mov edx,eax
    and edx,15
    mov dl,[rsi+rdx]
    mov [rdi],dl
    inc rdi
    loop .nibble
    dec r8d
    jnz .word
    mov byte [rdi],0
    pop rbx
    ret
.unavailable:
    mov byte [http_token],0
    pop rbx
.ready:
    ret

; Consume a space-terminated request-line word before r15.
http_request_word:
    mov rdx,rdi
.scan:
    cmp rdi,r15
    jae .bad
    mov al,[rdi]
    inc rdi
    cmp al,' '
    je .end
    jb .bad
    cmp al,126
    ja .bad
    jmp .scan
.end:
    lea rax,[rdi-1]
    sub rax,rdx
    jz .bad
    clc
    ret
.bad:
    stc
    ret

; http_try_handle(rdi=tcb) -> eax = 1 handled (response sent + closed) / 0 wait
; ----------------------------------------------------------------------------

; ============================================================================
; http_nested_begin/end - P1 nested ctx1 admission.
; begin: save outer generation's live globals (agent stats/callbacks/stream
; state, tok_ids, tc/gen/msgs buffers) and switch engine to ctx1.
; end: inverse restore + switch back to ctx0. Caller keeps net_in_infer=1.
; ============================================================================

hndbg_puts:
    push rax
    push rdx
    push rdi
.hps_lp:
    movzx eax,byte [rdi]
    test al,al
    jz .hps_done
    push rax
    push rdx
    mov dx,0x3fd
.hps_wait:
    in al,dx
    test al,32
    jz .hps_wait
    pop rdx
    pop rax
    push rdx
    mov dx,0x3f8
    out dx,al
    pop rdx
    inc rdi
    jmp .hps_lp
.hps_done:
    pop rdi
    pop rdx
    pop rax
    ret

hndbg_hex32:
    pushf
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    mov r8d,eax
    mov ecx,8
.hd_lp:
    rol r8d,4
    mov eax,r8d
    and eax,15
    cmp eax,10
    jb .hd_dig
    add eax,87
    jmp .hd_st
.hd_dig:
    add eax,48
.hd_st:
    push rax
    push rcx
    push rdx
    mov dx,0x3fd
.hd_wait:
    in al,dx
    test al,32
    jz .hd_wait
    pop rdx
    pop rcx
    pop rax
    push rdx
    mov dx,0x3f8
    out dx,al
    pop rdx
    dec ecx
    jnz .hd_lp
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    popf
    ret

http_nested_begin:
    push rbx
    push r12
    push r13
    push r14
    push r15
    ; Outer = the in-flight generation's TCB from its req struct.
    ; http_cur_tcb already points at the NEW request by dispatch time,
    ; so pinning it would leave the outer connection evictable.
    mov rax,[http_gen_req+HREQ_CB_CTX]
    mov [http_outer_tcb],rax
    lea rbx,[nested_scalars]
    mov eax,[http_gen_len]
    mov [rbx+0],rax
    mov eax,[http_utf8_len]
    mov [rbx+8],rax
    mov rax,[ag_tot_prompt_toks]
    mov [rbx+16],rax
    mov rax,[ag_tot_comp_toks]
    mov [rbx+24],rax
    mov rax,[ag_final_tps10]
    mov [rbx+32],rax
    mov rax,[ag_finish_reason]
    mov [rbx+40],rax
    mov rax,[ag_out_cb]
    mov [rbx+48],rax
    mov rax,[ag_out_ctx]
    mov [rbx+56],rax
    movzx eax,byte [ag_in_think]
    mov [rbx+64],rax
    mov eax,[ag_tag_len]
    mov [rbx+72],rax
    movzx eax,byte [ag_coding_shown]
    mov [rbx+80],rax
    movzx eax,byte [ag_step_http]
    mov [rbx+88],rax
    movzx eax,byte [ag_step_tools]
    mov [rbx+96],rax
    mov eax,[agent_tc_len]
    mov [rbx+104],rax
    movzx eax,byte [ag_tc_state]
    mov [rbx+112],rax
    movzx eax,byte [ag_tc_found]
    mov [rbx+120],rax
    movzx eax,byte [agent_need_im_end]
    mov [rbx+128],rax
    lea rdi,[rbx+136]
    lea rsi,[ag_tag_buf]
    mov ecx,32
    rep movsb
    lea rsi,[agent_tok_ids]
    lea rdi,[nested_save_tokids]
    mov ecx,16384
    rep movsd
    lea rsi,[agent_tc_buf]
    lea rdi,[nested_save_tcbuf]
    mov ecx,32768
    rep movsb
    lea rsi,[http_gen_buf]
    lea rdi,[nested_save_genbuf]
    mov ecx,32768
    rep movsb
    lea rsi,[http_msgs]
    lea rdi,[nested_save_msgs]
    mov ecx,64 * 24
    rep movsb
    mov eax,[g_http_cur_slot]
    mov [rbx+168],rax
    mov eax,[http_active_slot]
    mov [rbx+176],rax
    mov rax,[agent_fam_ptr]
    mov [rbx+184],rax
    mov byte [g_http_nested],1
    mov qword [q35_env+352],1
    cmp byte [g_wts2_present],0
    je .nb_ctx1
    mov edi,[http_active_slot]
    cmp edi,0
    jge .nb_sw
.nb_ctx1:
    mov edi,1
.nb_sw:
    mov r8d,edi
    cmp edi,[g_http_cur_slot]
    je .nb_sw_done
    call llm_hal_ctx_switch
    mov [g_http_cur_slot],r8d
.nb_sw_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

http_nested_end:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rax,[http_outer_tcb]
    mov [http_cur_tcb],rax
    mov qword [http_outer_tcb],0
    lea rdi,[agent_tok_ids]
    lea rsi,[nested_save_tokids]
    mov ecx,16384
    rep movsd
    lea rdi,[agent_tc_buf]
    lea rsi,[nested_save_tcbuf]
    mov ecx,32768
    rep movsb
    lea rdi,[http_gen_buf]
    lea rsi,[nested_save_genbuf]
    mov ecx,32768
    rep movsb
    lea rdi,[http_msgs]
    lea rsi,[nested_save_msgs]
    mov ecx,64 * 24
    rep movsb
    lea rbx,[nested_scalars]
    mov rax,[rbx+0]
    mov [http_gen_len],eax
    mov rax,[rbx+8]
    mov [http_utf8_len],eax
    mov rax,[rbx+16]
    mov [ag_tot_prompt_toks],rax
    mov rax,[rbx+24]
    mov [ag_tot_comp_toks],rax
    mov rax,[rbx+32]
    mov [ag_final_tps10],rax
    mov rax,[rbx+40]
    mov [ag_finish_reason],rax
    mov rax,[rbx+48]
    mov [ag_out_cb],rax
    mov rax,[rbx+56]
    mov [ag_out_ctx],rax
    mov rax,[rbx+64]
    mov [ag_in_think],al
    mov rax,[rbx+72]
    mov [ag_tag_len],eax
    mov rax,[rbx+80]
    mov [ag_coding_shown],al
    mov rax,[rbx+88]
    mov [ag_step_http],al
    mov rax,[rbx+96]
    mov [ag_step_tools],al
    mov rax,[rbx+104]
    mov [agent_tc_len],eax
    mov rax,[rbx+112]
    mov [ag_tc_state],al
    mov rax,[rbx+120]
    mov [ag_tc_found],al
    mov rax,[rbx+128]
    mov [agent_need_im_end],al
    lea rsi,[rbx+136]
    lea rdi,[ag_tag_buf]
    mov ecx,32
    rep movsb
    mov rax,[rbx+184]
    mov [agent_fam_ptr],rax
    mov rax,[rbx+176]
    mov [http_active_slot],eax
    mov r8d,[rbx+168]
    mov byte [g_http_nested],0
    mov qword [q35_env+352],0
    mov byte [g_http_gen_active],1
    cmp r8d,[g_http_cur_slot]
    je .ne_sw_done
    mov edi,r8d
    call llm_hal_ctx_switch
    mov [g_http_cur_slot],r8d
.ne_sw_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret


; ============================================================================
; P1 segmented ctx1 sequence (seqb): registration + quantum segments.
; http_seqb_register: copy B request, nested-begin (save outer, ctx1),
; run segment #1, nested-end. http_seqb_segment_once: same per quantum,
; driven from the outer agent loop every 16 tokens.
; ============================================================================
http_seqb_register:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rbx
    lea rsi,[http_msgs]
    lea rdi,[seqb_msgs]
    mov ecx,64 * 24
    rep movsb
    mov rax,[http_req_msg_count]
    mov [seqb_msg_count],rax
    mov rax,[http_req_max_tokens]
    mov [seqb_max_tokens],rax
    mov [seqb_tcb],r12
    mov byte [seqb_valid],1
    mov byte [seqb_started],0
    mov byte [seqb_done],0
    mov qword [seqb_generated],0
    mov qword [seqb_prompt_total],0
    mov dword [seqb_gen_len],0
    mov dword [seqb_utf8_len],0
    mov eax,[http_active_slot]
    mov [nested_scalars+200],rax
    call http_nested_begin
    call http_seqb_body
    call http_nested_end
    cmp byte [seqb_done],0
    je .reg_ret
    mov byte [seqb_valid],0
.reg_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

http_seqb_segment_once:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,16
    cmp byte [seqb_valid],0
    je .once_ret
    cmp byte [seqb_done],0
    jne .once_ret
    mov eax,[http_active_slot]
    mov [rsp+0],eax
    mov rax,[nested_scalars+200]
    mov [http_active_slot],eax
    call http_nested_begin
    call http_seqb_body
    call http_nested_end
    mov eax,[rsp+0]
    mov [http_active_slot],eax
    cmp byte [seqb_done],0
    je .once_ret
    mov byte [seqb_valid],0
.once_ret:
    add rsp,16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; One quantum for seqb. CTX1 ACTIVE + outer globals saved on entry.
http_seqb_body:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov byte [ag_seg_done],1
    cmp byte [seqb_started],0
    jne .body_resume
    ; First segment: install msgs, build req (budget = min(16, max)),
    ; run the normal HTTP wrapper (tokenize + reset ctx1 + prefill).
    lea rsi,[seqb_msgs]
    lea rdi,[http_msgs]
    mov ecx,64 * 24
    rep movsb
    mov dword [http_gen_len],0
    mov dword [http_utf8_len],0
    lea rdi,[seqb_req]
    lea rax,[http_msgs]
    mov [rdi+HREQ_MSGS_PTR],rax
    mov rax,[seqb_msg_count]
    mov [rdi+HREQ_MSG_COUNT],rax
    mov rax,[seqb_max_tokens]
    cmp rax,16
    jb .body_bud1
    mov eax,16
.body_bud1:
    mov [rdi+HREQ_MAX_TOKENS],rax
    lea rax,[http_buf_token_cb]
    mov [rdi+HREQ_STREAM_CB],rax
    mov rax,[seqb_tcb]
    mov [rdi+HREQ_CB_CTX],rax
    mov byte [ag_seg_mode],1
    mov byte [ag_seg_resume],0
    lea rdi,[seqb_req]
    lea rsi,[http_gen_stats]
    call agent_http_generate
    mov rax,[agent_fam_ptr]
    mov [nested_scalars+192],rax
    mov byte [seqb_started],1
    jmp .body_collect
.body_resume:
    mov rax,[nested_scalars+192]
    mov [agent_fam_ptr],rax
    mov eax,[seqb_gen_len]
    mov [http_gen_len],eax
    mov eax,[seqb_utf8_len]
    mov [http_utf8_len],eax
    mov rax,[seqb_generated]
    mov [ag_tot_comp_toks],rax
    mov rax,[seqb_prompt_total]
    mov [ag_tot_prompt_toks],rax
    mov eax,[seqb_last_token]
    mov [ag_seg_token],eax
    mov byte [ag_seg_mode],1
    mov byte [ag_seg_resume],1
    mov rax,[seqb_max_tokens]
    sub rax,[seqb_generated]
    cmp rax,16
    jb .body_bud2
    mov eax,16
.body_bud2:
    mov rsi,rax
    xor edi,edi
    lea rdx,[http_buf_token_cb]
    mov rcx,[seqb_tcb]
    xor r8d,r8d
    mov r9d,1
    call agent_run_steps
.body_collect:
    push rax
    push rsi
    lea rdi,[k_hndbgG]
    mov eax,[http_gen_len]
    lea rdi,[k_hndbgW]
    mov eax,[http_gen_buf]
    mov eax,[http_gen_buf+4]
    lea rdi,[k_hndbgT]
    mov eax,[ag_seg_token]
    pop rsi
    pop rax
    mov byte [ag_seg_mode],0
    mov byte [ag_seg_resume],0
    mov eax,[http_gen_len]
    mov [seqb_gen_len],eax
    mov eax,[http_utf8_len]
    mov [seqb_utf8_len],eax
    mov rax,[ag_tot_comp_toks]
    mov [seqb_generated],rax
    mov rax,[ag_tot_prompt_toks]
    mov [seqb_prompt_total],rax
    mov eax,[ag_seg_token]
    mov [seqb_last_token],eax
    cmp byte [ag_seg_done],0
    jne .body_fin_now
    mov rax,[seqb_generated]
    cmp rax,[seqb_max_tokens]
    jb .body_ret
    mov qword [ag_finish_reason],1
.body_fin_now:
    call http_seqb_finish
.body_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Build + send the non-streaming completion for seqb on its TCB. CTX1
; active, seqb buffers installed. Mirrors the .do_nonstream tail.
http_seqb_finish:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rax,[seqb_prompt_total]
    mov [http_gen_stats+HSTAT_PROMPT_TOKS],rax
    mov rax,[seqb_generated]
    mov [http_gen_stats+HSTAT_COMP_TOKS],rax
    mov rax,[ag_finish_reason]
    mov [http_gen_stats+HSTAT_FINISH],rax
    lea rdi,[http_resp_buf]
    lea r14,[rdi+HTTP_RESP_BUF_CAP-4]
    lea rsi,[k_cmpl_0a]
    call http_buf_puts
    cmp dword [http_active_slot],0
    jl .sf_nonslot
    push rdi
    mov edi,[http_active_slot]
    call slot_ctx_ptr
    pop rdi
    test rax,rax
    jz .sf_nonslot
    cmp byte [rax+SLOT_MODEL],0
    je .sf_nonslot
    lea rsi,[rax+SLOT_MODEL]
    jmp .sf_mn
.sf_nonslot:
%ifdef QWEN35_ENGINE
    mov rsi,[llm_info_cur+LLM_INFO_NAME_PTR]
    test rsi,rsi
    jnz .sf_mn
%endif
    lea rsi,[k_models_def]
.sf_mn:
    call http_buf_puts
    lea rsi,[k_cmpl_0b]
    call http_buf_puts
    lea rsi,[http_gen_buf]
    mov edx,[http_gen_len]
    call json_escape_append
    lea rsi,[k_cmpl_1]
    call http_buf_puts
    lea rsi,[k_fin_stop]
    cmp qword [ag_finish_reason],1
    jne .sf_fr_ok
    lea rsi,[k_fin_length]
.sf_fr_ok:
    call http_buf_puts
    lea rsi,[k_cmpl_2]
    call http_buf_puts
    mov rax,[seqb_prompt_total]
    call http_buf_u64
    lea rsi,[k_cmpl_3]
    call http_buf_puts
    mov rax,[seqb_generated]
    call http_buf_u64
    lea rsi,[k_cmpl_4]
    call http_buf_puts
    mov rax,[seqb_prompt_total]
    add rax,[seqb_generated]
    call http_buf_u64
    lea rsi,[k_cmpl_5]
    call http_buf_puts
    lea rcx,[http_resp_buf]
    mov r8,rdi
    sub r8,rcx
    mov rdi,[seqb_tcb]
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    call http_send_simple
    mov rax,[seqb_tcb]
    mov edi,[rax+TCB_RIP]
    mov rsi,[http_gen_stats+HSTAT_COMP_TOKS]
    mov rdx,[http_gen_stats+HSTAT_TPS10]
    call http_log_chat_done
    mov rdi,[seqb_tcb]
    call tcp_flush_and_close
    inc qword [http_req_count]
    mov byte [seqb_done],1
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret


; ============================================================================
; P1 seq-batched partner (seqb_batched): B (same slot 0, granite,
; non-streaming) lives in seq KV slice1 while A continues in slice0;
; each A decode step becomes one bm_decode_batch2 round advancing both.
; B text accumulates in the dedicated seqb_gen_buf (never http_gen_buf,
; which belongs to A's in-flight generation). EOS/length finish of B
; migrates A back to its ctx (llm_hal_seq_out_a) and A resumes single-
; seq decode. A finishing first migrates B to ctx1 (llm_hal_seq_out_b)
; and drives it to completion nested (http_seqb_drive_ctx1).
; ============================================================================

; http_seqb_batched_register: eax=1 handled (batched engaged or fallback
; first segment done), eax=0 not eligible (caller uses http_seqb_register).
http_seqb_batched_register:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    ; Same-slot gate: explicit slot 0, or legacy unconstrained (-1 =
    ; single-engine boot primary on ctx0). Anything else (slot >= 1)
    ; falls back to the segmented ctx1 path.
    ; Batched path is opt-in (env+392): nested-context flushes after
    ; prep can stall the GPU channel on some boots (HW-observed), so
    ; the proven segmented ctx1 path remains the default.
    cmp qword [q35_env+392],0
    je .breg_no
    cmp dword [http_active_slot],0
    je .breg_slot_ok
    cmp dword [http_active_slot],-1
    jne .breg_no
.breg_slot_ok:
    cmp dword [g_http_cur_slot],0
    jne .breg_no
    cmp byte [g_http_image],0
    jne .breg_no
    cmp byte [ag_step_tools],0
    jne .breg_no
    ; Outer must be an HTTP generation (not a TUI turn): batched rounds
    ; are driven from the HTTP decode loop (.seg_decnext is_http gate)
    ; and B would be stranded if a TUI turn finished first.
    cmp byte [ag_step_http],1
    jne .breg_no
    ; A must be past prefill (decode phase): migration copies A KV
    ; at [position]; B arriving during A chunked prefill falls back
    ; to the ctx-switch segmented path.
    mov rax,[q35_hud_metrics+HM_CTX_POS]
    cmp rax,[ag_tot_prompt_toks]
    jb .breg_no
    mov rax,[llm_info_cur+LLM_INFO_ARCH_PTR]
    test rax,rax
    jz .breg_no
    cmp byte [rax],0x67
    jne .breg_no
    cmp byte [rax+1],0x72
    jne .breg_no
    cmp byte [rax+2],0x61
    jne .breg_no
    cmp byte [rax+3],0x6e
    jne .breg_no
    cmp byte [rax+4],0x69
    jne .breg_no
    cmp byte [rax+5],0x74
    jne .breg_no
    cmp byte [rax+6],0x65
    jne .breg_no
    cmp byte [rax+7],0
    jne .breg_no
    mov r12,rbx
    lea rsi,[http_msgs]
    lea rdi,[seqb_msgs]
    mov ecx,64 * 24
    cld
    rep movsb
    mov rax,[http_req_msg_count]
    mov [seqb_msg_count],rax
    mov rax,[http_req_max_tokens]
    mov [seqb_max_tokens],rax
    mov [seqb_tcb],r12
    mov byte [seqb_valid],1
    mov byte [seqb_started],1
    mov byte [seqb_done],0
    mov byte [seqb_batched],1
    ; Pin A's TCB for the whole batched session: B dispatch overwrote
    ; http_cur_tcb, and without nested_begin nothing pins http_outer_tcb
    ; -> TCP idle eviction RSTs A mid-generation (seen on HW).
    mov rax,[http_gen_req+HREQ_CB_CTX]
    mov [http_outer_tcb],rax
    mov qword [seqb_generated],0
    mov qword [seqb_prompt_total],0
    mov dword [seqb_gen_len],0
    mov dword [seqb_utf8_len],0
    mov qword [seqb_posA],0
    mov qword [seqb_posB],0
    mov qword [seqb_cur_tok],0
    lea rax,[seqb_ids]
    mov [rsp+0],rax
    ; round20: DEFER the prompt emit + seq_prep+migracion to the next
    ; iteration boundary of the main decode loop (seqb_defer): the prep
    ; runs there with the channel quiesced, not nested inside this
    ; dispatch (A's token callback). B's first token comes out of the
    ; batched step at the boundary.
    mov byte [seqb_defer],1
    mov eax,1
    jmp .breg_ret
.breg_no:
    xor eax,eax
.breg_ret:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Append one B token's text to seqb_gen_buf. edi=tok -> eax=1.
http_seqb_batched_emit:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov edi,r12d
    call llm_hal_decode_piece
    mov r13,rax
    mov r14,rdx
    mov eax,[seqb_gen_len]
    mov ecx,HTTP_GEN_BUF_CAP
    sub ecx,eax
    jbe .bemit_cnt
    cmp r14,rcx
    cmova r14,rcx
    lea rdi,[seqb_gen_buf]
    add rdi,rax
    mov rsi,r13
    mov rcx,r14
    cld
    rep movsb
    mov eax,r14d
    add [seqb_gen_len],eax
.bemit_cnt:
    inc qword [seqb_generated]
    mov [seqb_last_token],r12d
    mov eax,1
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Build + send B's non-streaming completion from seqb buffers.
; esi = finish reason (0=stop, 1=length). Sets seqb_done.
http_seqb_batched_finish:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,esi
    ; round22 gated: post-smoke dump of what the batched stream produced
    movzx eax,byte [q35_env+384]
    test eax,eax
    jz .bfin_nodump
    lea rdi,[k_db2_out]
    call wm_chat_puts
    lea rsi,[seqb_gen_buf]
    mov ecx,[seqb_gen_len]
    cmp ecx,96
    jbe .bfin_ok
    mov ecx,96
.bfin_ok:
.bfin_lp:
    test ecx,ecx
    jz .bfin_end
    movzx eax,byte [rsi]
    inc rsi
    cmp al,10
    je .bfin_nl
    cmp al,32
    jae .bfin_chr
    mov al,46
    call wm_chat_emit
    jmp .bfin_next
.bfin_nl:
    call wm_chat_nl
    jmp .bfin_next
.bfin_chr:
    call wm_chat_emit
.bfin_next:
    dec ecx
    jmp .bfin_lp
.bfin_end:
    call wm_chat_nl
.bfin_nodump:
    mov rax,[seqb_prompt_total]
    mov [http_gen_stats+HSTAT_PROMPT_TOKS],rax
    mov rax,[seqb_generated]
    mov [http_gen_stats+HSTAT_COMP_TOKS],rax
    mov qword [http_gen_stats+HSTAT_FINISH],0
    cmp r12d,1
    jne .bfin_fr0
    mov qword [http_gen_stats+HSTAT_FINISH],1
.bfin_fr0:
    mov qword [http_gen_stats+HSTAT_TPS10],0
    lea rdi,[http_resp_buf]
    lea r14,[rdi+HTTP_RESP_BUF_CAP-4]
    lea rsi,[k_cmpl_0a]
    call http_buf_puts
%ifdef QWEN35_ENGINE
    mov rsi,[llm_info_cur+LLM_INFO_NAME_PTR]
    test rsi,rsi
    jnz .bfin_mn
%endif
    lea rsi,[k_models_def]
.bfin_mn:
    call http_buf_puts
    lea rsi,[k_cmpl_0b]
    call http_buf_puts
    lea rsi,[seqb_gen_buf]
    mov edx,[seqb_gen_len]
    call json_escape_append
    lea rsi,[k_cmpl_1]
    call http_buf_puts
    lea rsi,[k_fin_stop]
    cmp r12d,1
    jne .bfin_frok
    lea rsi,[k_fin_length]
.bfin_frok:
    call http_buf_puts
    lea rsi,[k_cmpl_2]
    call http_buf_puts
    mov rax,[seqb_prompt_total]
    call http_buf_u64
    lea rsi,[k_cmpl_3]
    call http_buf_puts
    mov rax,[seqb_generated]
    call http_buf_u64
    lea rsi,[k_cmpl_4]
    call http_buf_puts
    mov rax,[seqb_prompt_total]
    add rax,[seqb_generated]
    call http_buf_u64
    lea rsi,[k_cmpl_5]
    call http_buf_puts
    lea rcx,[http_resp_buf]
    mov r8,rdi
    sub r8,rcx
    mov rdi,[seqb_tcb]
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    call http_send_simple
    mov rax,[seqb_tcb]
    mov edi,[rax+TCB_RIP]
    mov rsi,[seqb_generated]
    xor edx,edx
    call http_log_chat_done
    mov rdi,[seqb_tcb]
    call tcp_flush_and_close
    inc qword [http_req_count]
    mov byte [seqb_done],1
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Drive B (already migrated to ctx1 buffers, seqb_cur_tok pending) to
; completion on ctx1 via the existing segmented body, staying inside
; one nested section so B text in http_gen_buf is continuous.
http_seqb_drive_ctx1:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov eax,[seqb_cur_tok]
    cmp eax,[llm_info_cur+LLM_INFO_TOK_IM_END]
    je .bdrv_eos
    mov ecx,[llm_info_cur+LLM_INFO_TOK_EOS]
    test ecx,ecx
    jz .bdrv_noeos
    cmp eax,ecx
    je .bdrv_eos
.bdrv_noeos:
    mov rax,[seqb_generated]
    cmp rax,[seqb_max_tokens]
    jae .bdrv_lenfin
    mov eax,[seqb_cur_tok]
    mov [seqb_last_token],eax
    mov byte [seqb_started],1
    mov byte [seqb_done],0
    mov qword [http_outer_tcb],0
    call http_nested_begin
    lea rsi,[seqb_gen_buf]
    lea rdi,[http_gen_buf]
    mov ecx,HTTP_GEN_BUF_CAP
    cld
    rep movsb
    mov eax,[seqb_gen_len]
    mov [http_gen_len],eax
    mov dword [http_utf8_len],0
.bdrv_lp:
    call http_seqb_body
    cmp byte [seqb_done],0
    jne .bdrv_done
    jmp .bdrv_lp
.bdrv_done:
    call http_nested_end
    mov byte [seqb_valid],0
    jmp .bdrv_ret
.bdrv_eos:
    xor esi,esi
    call http_seqb_batched_finish
    mov byte [seqb_valid],0
    jmp .bdrv_ret
.bdrv_lenfin:
    mov esi,1
    call http_seqb_batched_finish
    mov byte [seqb_valid],0
.bdrv_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; One batched round from A's decode loop. edi = A's current token.
; Returns eax=1 with [seqb_bat_nextA] = A's next token (adopt it), or
; eax=0: caller does a normal single decode_step this iteration (B
; finished/errored and A was migrated back to its ctx).
; round20: B's prompt emit + seq_prep+migracion, run at a main-loop
; boundary (deferred registration), NOT nested inside the dispatch.
http_seqb_batched_prep:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    cmp qword [q35_env+384],0
    je .prp_nodbg
    say k_db2_prp
    mov rax,[seqb_tcb]
    call hndbg_hex32
    call nl
.prp_nodbg:
    lea rax,[seqb_ids]
    mov [rsp+0],rax
    mov qword [rsp+8],4096
    lea r13,[seqb_msgs]
    xor r14d,r14d
    xor ecx,ecx
.breg_sys:
    cmp rcx,[seqb_msg_count]
    jae .breg_sys_done
    imul rax,rcx,24
    cmp qword [r13+rax],0
    jne .breg_sys_nxt
    mov r14d,1
    jmp .breg_sys_done
.breg_sys_nxt:
    inc rcx
    jmp .breg_sys
.breg_sys_done:
    mov edi,r14d
    call http_tools_allowed
    mov [rsp+16],rax
    test eax,eax
    jz .breg_msgs
    mov rdi,[agent_fam_ptr]
    xor esi,esi
    lea rdx,[k_agent_sys_prompt]
    mov ecx,K_AGENT_SYS_PROMPT_LEN
    mov r8,[rsp+0]
    mov r9,[rsp+8]
    call chat_fam_emit_turn
    sub [rsp+8],rax
    shl rax,2
    add [rsp+0],rax
.breg_msgs:
    xor rbp,rbp
.breg_msg_lp:
    cmp rbp,[seqb_msg_count]
    jae .breg_open
    imul rax,rbp,24
    mov esi,[r13+rax+0]
    mov rdx,[r13+rax+8]
    mov rcx,[r13+rax+16]
    mov rdi,[agent_fam_ptr]
    mov r8,[rsp+0]
    mov r9,[rsp+8]
    call chat_fam_emit_turn
    sub [rsp+8],rax
    shl rax,2
    add [rsp+0],rax
    inc rbp
    jmp .breg_msg_lp
.breg_open:
    mov rdi,[agent_fam_ptr]
    mov esi,1
    mov rdx,[rsp+0]
    mov rcx,[rsp+8]
    call chat_fam_emit_asst_open
    sub [rsp+8],rax
    shl rax,2
    add [rsp+0],rax
    mov rax,[rsp+0]
    lea rcx,[seqb_ids]
    sub rax,rcx
    shr rax,2
    mov [seqb_prompt_total],rax
    lea rdi,[seqb_ids]
    mov rsi,[seqb_prompt_total]
    lea rdx,[seqb_cur_tok]
    lea rcx,[seqb_posB]
    call llm_hal_seq_prep
    test rax,rax
    js .breg_fallback
    mov [seqb_posA],rax
    mov eax,[seqb_cur_tok]
    mov [seqb_last_token],eax
    mov eax,1
    jmp .prep_done
.breg_fallback:
    mov byte [seqb_batched],0
    mov byte [seqb_started],0
    call http_nested_begin
    call http_seqb_body
    call http_nested_end
    cmp byte [seqb_done],0
    je .breg_fb_ok
    mov byte [seqb_valid],0
.breg_fb_ok:
    mov eax,1
    jmp .prep_done
.prep_done:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

http_seqb_batched_step:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [seqb_bat_ids],edi
    mov eax,[seqb_cur_tok]
    cmp eax,[llm_info_cur+LLM_INFO_TOK_IM_END]
    je .bstep_finstop
    mov ecx,[llm_info_cur+LLM_INFO_TOK_EOS]
    test ecx,ecx
    jz .bstep_noeos
    cmp eax,ecx
    je .bstep_finstop
.bstep_noeos:
    mov rax,[seqb_generated]
    cmp rax,[seqb_max_tokens]
    jae .bstep_finlen
    mov edi,[seqb_cur_tok]
    call http_seqb_batched_emit
    mov rax,[seqb_generated]
    cmp rax,[seqb_max_tokens]
    jae .bstep_finlen
    mov eax,[seqb_cur_tok]
    mov [seqb_bat_ids+4],eax
    lea rdi,[seqb_bat_ids]
    lea rsi,[seqb_bat_out]
    mov rdx,[seqb_posA]
    mov rcx,[seqb_posB]
    call llm_hal_decode_batch2
    test eax,eax
    js .bstep_fail
    inc qword [seqb_posA]
    inc qword [seqb_posB]
    mov eax,[seqb_bat_out+4]
    mov [seqb_cur_tok],rax
    mov eax,[seqb_bat_out]
    mov [seqb_bat_nextA],eax
    mov eax,1
    jmp .bstep_ret
.bstep_finlen:
    mov esi,1
    call http_seqb_batched_finish
    jmp .bstep_migout
.bstep_finstop:
    xor esi,esi
    call http_seqb_batched_finish
.bstep_migout:
    mov rdi,[seqb_posA]
    call llm_hal_seq_out_a
    mov byte [seqb_batched],0
    mov byte [seqb_valid],0
    xor eax,eax
    jmp .bstep_ret
.bstep_fail:
    mov byte [seqb_batched],0
    mov rdi,[seqb_posB]
    call llm_hal_seq_out_b
    call http_seqb_drive_ctx1
    xor eax,eax
.bstep_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

http_try_handle:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,80
    ; Method and path slices, body length, header end offset, formatted Host.
    mov rbx,rdi
    mov [http_cur_tcb],rbx
    mov r12,[rbx+TCB_RX_PTR]
    mov r13d,[rbx+TCB_RX_LEN]
    cmp r13d,TCP_RX_BUF_CAP
    ja .too_large
    cmp r13d,4
    jb .wait
    lea r15,[r12+r13-4]
    mov rdi,r12
.find_end:
    cmp dword [rdi],0x0a0d0a0d
    je .found_hdr
    inc rdi
    cmp rdi,r15
    jbe .find_end
    cmp r13d,16384
    jb .wait
    jmp .bad_req

.found_hdr:
    lea r15,[rdi+2]                     ; first byte of terminating empty line
    lea rax,[rdi+4]
    sub rax,r12
    cmp eax,16384
    ja .bad_req
    mov [rsp+40],rax
    mov qword [rsp+32],0
    mov qword [http_x_endpoint_ptr],0
    mov dword [http_x_endpoint_len],0
    mov qword [http_x_sha_ptr],0
    mov dword [http_x_sha_len],0
    mov byte [http_x_reset],1           ; D7: default fresh session unless X-Audio-Reset: 0
    xor ebp,ebp                         ; HTTP_SEEN_* flags

    mov [rsp],r12
    mov rdi,r12
    call http_request_word
    jc .bad_req
    mov [rsp+8],rax
    mov [rsp+16],rdi
    call http_request_word
    jc .bad_req
    mov [rsp+24],rax
    ; Ignore query parameters for routing.
    mov rdx,[rsp+16]
    xor ecx,ecx
.query:
    cmp rcx,rax
    jae .version
    cmp byte [rdx+rcx],'?'
    je .end_path
    inc ecx
    jmp .query
.end_path:
    mov [rsp+24],rcx
.version:
    lea r14,[rdi+10]
    cmp r14,r15
    ja .bad_req
    mov rax,'HTTP/1.1'
    cmp [rdi],rax
    jne .bad_req
    cmp word [rdi+8],0x0a0d
    jne .bad_req

    lea rdi,[rsp+48]
    mov esi,[net_ip]
    call net_fmt_ip
    mov dword [rax],':808'
    mov word [rax+4],'0'

.header:
    cmp r14,r15
    je .headers_done
    mov r8,r14                          ; field name
.name:
    cmp r14,r15
    jae .bad_req
    mov al,[r14]
    inc r14
    cmp al,':'
    je .value
    ; HTTP field-name is a nonempty ASCII token.
    cmp al,33
    jb .bad_req
    cmp al,126
    ja .bad_req
    lea rsi,[k_hdr_separators]
    movzx edx,al
    bt dword [rsi],edx
    jc .bad_req
    jmp .name
.value:
    mov rcx,r14
    sub rcx,r8                          ; length including colon
    cmp ecx,1
    je .bad_req
    mov r10,r14
.scan_value:
    cmp r14,r15
    jae .bad_req
    mov al,[r14]
    inc r14
    cmp al,13
    je .cr
    cmp al,9
    je .scan_value
    cmp al,32
    jb .bad_req
    cmp al,127
    jne .scan_value
    jmp .bad_req
.cr:
    lea r11,[r14-1]                     ; exclusive value end
    cmp r14,r15
    jae .bad_req
    cmp byte [r14],10
    jne .bad_req
    inc r14
.trim_left:
    cmp r10,r11
    jae .classify
    cmp byte [r10],' '
    je .skip_left
    cmp byte [r10],9
    jne .trim_right
.skip_left:
    inc r10
    jmp .trim_left
.trim_right:
    cmp byte [r11-1],' '
    je .skip_right
    cmp byte [r11-1],9
    jne .classify
.skip_right:
    dec r11
    jmp .trim_right                     ; first non-OWS byte bounds this loop

.classify:
    mov rdi,r8
%macro http_field 2
    cmp ecx,%1_len
    jne %%next
    lea rsi,[%1]
    call http_istarts
    test eax,eax
    jnz %2
%%next:
%endmacro
    http_field k_hdr_host,.host
    http_field k_hdr_cl,.length
    http_field k_hdr_ct,.content_type
    http_field k_hdr_auth,.auth
    http_field k_hdr_x_ep,.x_endpoint
    http_field k_hdr_x_sha,.x_sha
    http_field k_hdr_x_reset,.x_reset
    http_field k_hdr_transfer,.bad_req
    http_field k_hdr_expect,.expect
    jmp .header

.host:
    test ebp,HTTP_SEEN_HOST
    jnz .bad_req
    or ebp,HTTP_SEEN_HOST
    mov rdi,r10
    mov rsi,r11
    sub rsi,r10
    lea rdx,[rsp+48]
    call http_slice_eq
    test eax,eax
    jz .bad_req
    jmp .header
.length:
    test ebp,HTTP_SEEN_LENGTH
    jnz .bad_req
    or ebp,HTTP_SEEN_LENGTH
    cmp r10,r11
    je .bad_req
    mov ecx,TCP_RX_BUF_CAP
    sub ecx,[rsp+40]                    ; exact space after the final CRLF
    xor eax,eax
.digit:
    movzx edx,byte [r10]
    sub edx,'0'
    cmp edx,9
    ja .bad_req
    imul eax,10                         ; previous value <= TCP_RX_BUF_CAP
    add eax,edx
    cmp eax,ecx
    ja .too_large
    inc r10
    cmp r10,r11
    jb .digit
    mov [rsp+32],rax
    jmp .header
.content_type:
    test ebp,HTTP_SEEN_CT
    jnz .bad_req
    or ebp,HTTP_SEEN_CT
    mov rax,r11
    sub rax,r10
    cmp rax,16
    jb .header
    mov rdi,r10
    lea rsi,[k_ct_json]
    mov ecx,16
    call http_istarts
    test eax,eax
    jz .header
    mov rax,r11
    sub rax,r10
    cmp rax,16
    je .ct_ok
    mov al,[r10+16]
    cmp al,';'
    je .ct_ok
    cmp al,' '
    je .ct_ok
    cmp al,9
    jne .header
.ct_ok:
    or ebp,HTTP_CT_JSON
    jmp .header
.auth:
    test ebp,HTTP_SEEN_AUTH
    jnz .bad_req
    or ebp,HTTP_SEEN_AUTH
    sub r11,r10
    cmp r11,39
    jne .header
    mov rdi,r10
    lea rsi,[k_bearer]
    mov ecx,7
    call http_istarts
    test eax,eax
    jz .header
    cmp byte [http_token],0
    je .header                          ; no hardware entropy
    lea rsi,[http_token]
    xor edx,edx
    xor ecx,ecx
.compare_token:
    mov al,[r10+rcx+7]
    xor al,[rsi+rcx]
    or dl,al
    inc ecx
    cmp ecx,32
    jb .compare_token
    test dl,dl
    jnz .header
    or ebp,HTTP_AUTHORIZED
    jmp .header
.expect:
    mov rdi,r10
    mov rax,r11
    sub rax,r10
    cmp eax,12
    jne .bad_req
    lea rsi,[k_expect_100]
    mov ecx,12
    call http_istarts
    test eax,eax
    jz .bad_req
    or ebp,HTTP_EXPECT
    jmp .header

.x_endpoint:
    cmp qword [http_x_endpoint_ptr],0
    jne .bad_req
    mov [http_x_endpoint_ptr],r10
    mov rax,r11
    sub rax,r10
    mov [http_x_endpoint_len],eax
    jmp .header
.x_sha:
    cmp qword [http_x_sha_ptr],0
    jne .bad_req
    mov [http_x_sha_ptr],r10
    mov rax,r11
    sub rax,r10
    mov [http_x_sha_len],eax
    jmp .header
.x_reset:
    mov byte [http_x_reset],1
    cmp r10,r11
    jae .header
    cmp byte [r10],48                   ; "0" -> continue existing D7 accumulator
    jne .header
    mov byte [http_x_reset],0
    jmp .header

.headers_done:
    test ebp,HTTP_SEEN_HOST
    jz .bad_req
    ; Phase-1 cooperative multiplexing: while a generation is running,
    ; non-GET methods (chat/admin writes) wait in their TCP buffers —
    ; full net_poll from generation callbacks re-offers them between
    ; chunks. GETs dispatch immediately so other endpoints stay
    ; manageable mid-generation. NOTE: this must stay ABOVE the OPTIONS
    ; check (its jz .chk_get would jump over a block placed below it).
    cmp byte [g_http_gen_active],0
    je .route_all
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    lea rdx,[k_m_get]
    call http_slice_eq
    test eax,eax
    jnz .route_all
    ; P1 nested admission: an authorized POST /v1/chat/completions may run
    ; to completion on engine ctx1 inside this generation (state saved /
    ; restored at .json_ok/.fin_infer). Depth 1 only; admin writes and
    ; everything else still defer. A-streaming generations stay exclusive
    ; (SSE token path shares more globals than the non-stream path).
    cmp byte [g_http_nested],0
    jne .wait
    cmp byte [seqb_valid],0
    jne .wait
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    lea rdx,[k_m_post]
    call http_slice_eq
    test eax,eax
    jz .wait
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_chat]
    call http_slice_eq
    test eax,eax
    jz .wait
    test ebp,HTTP_AUTHORIZED
    jz .wait
    lea rax,[http_sse_token_cb]
    cmp [http_gen_req+HREQ_STREAM_CB],rax
    je .wait
    jmp .route_all
.route_all:
    ; OPTIONS has no cross-origin permissions.
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    lea rdx,[k_m_options]
    call http_slice_eq
    test eax,eax
    jz .chk_get
    mov rdi,rbx
    lea rsi,[k_http_204_opts]
    mov edx,K_HTTP_204_OPTS_LEN
    call tcp_send
    jmp .finish_conn

.chk_get:
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    lea rdx,[k_m_get]
    call http_slice_eq
    test eax,eax
    jz .chk_post

    ; GET /health
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_health]
    call http_slice_eq
    test eax,eax
    jz .chk_admin_status
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    lea rcx,[k_health]
    mov r8d,K_HEALTH_LEN
    call http_send_simple
    jmp .finish_conn

.chk_admin_status:
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_admin_status]
    call http_slice_eq
    test eax,eax
    jz .chk_models
    test ebp,HTTP_AUTHORIZED
    jz .unauthorized
    mov rdi,rbx
    call http_admin_status
    jmp .finish_conn

.chk_models:
    ; GET /v1/models (dynamic GGUF model name when available!)
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_models]
    call http_slice_eq
    test eax,eax
    jz .chk_apps
    test ebp,HTTP_AUTHORIZED
    jz .unauthorized
%ifdef QWEN35_ENGINE
    mov rdi,rbx
    call http_models_dyn
    test eax,eax
    jnz .finish_conn
    lea rdi,[http_resp_buf]
    lea r14,[rdi+512]
    lea rsi,[k_models_0]
    call http_buf_puts
    mov rsi,[llm_info_cur+LLM_INFO_NAME_PTR]
    test rsi,rsi
    jnz .mod_nm
    lea rsi,[k_models_def]
.mod_nm:
    call http_buf_puts
    lea rsi,[k_models_1]
    call http_buf_puts
    lea rcx,[http_resp_buf]
    mov r8,rdi
    sub r8,rcx
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    call http_send_simple
%else
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    lea rcx,[k_models_json]
    mov r8d,K_MODELS_JSON_LEN
    call http_send_simple
%endif
    jmp .finish_conn

.chk_apps:
%ifdef QWEN35_ENGINE
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_preview]
    call http_slice_eq
    test eax,eax
    jz .app_name
    test ebp,HTTP_AUTHORIZED
    jz .unauthorized
    lea rcx,[web_ui_ram_buf]
    mov r8d,[web_ui_ram_len]
    jmp .sandbox_page
.app_name:
    ; GET /apps/<name> -> serve lang="web" HTML/JS app directly from RAM-FS!
    cmp qword [rsp+24],7
    jb .chk_root
    mov rdi,[rsp+16]
    lea rsi,[k_p_apps_pre]
    mov ecx,6
    call http_istarts
    test eax,eax
    jz .chk_root
    test ebp,HTTP_AUTHORIZED
    jz .unauthorized
    mov rdi,[rsp+16]
    add rdi,6
    mov esi,[rsp+24]
    sub esi,6
    call app_fs_find_web
    test rax,rax
    jz .not_found
    mov rcx,rax
    mov r8d,edx
.sandbox_page:
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_sandbox]
    call http_send_simple
    jmp .finish_conn
%endif

.chk_root:
    ; GET / or GET /index.html
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_root]
    call http_slice_eq
    test eax,eax
    jnz .serve_ui
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_index]
    call http_slice_eq
    test eax,eax
    jz .chk_put
.serve_ui:
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_html]
    lea rcx,[k_web_ui_html]
    mov r8d,K_WEB_UI_HTML_LEN
    call http_send_simple
    jmp .finish_conn

.chk_post:
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    lea rdx,[k_m_post]
    call http_slice_eq
    test eax,eax
    jz .chk_put

    ; POST /v1/chat/completions
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_chat]
    call http_slice_eq
    test eax,eax
    jz .chk_admin_create

    post_guard http_handle_chat

.chk_admin_create:
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_admin_endpoints]
    call http_slice_eq
    test eax,eax
    jz .chk_embeddings
    post_guard http_admin_create

.chk_embeddings:
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_embeddings]
    call http_slice_eq
    test eax,eax
    jz .chk_asr
    post_guard http_handle_embeddings

.chk_asr:
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_asr]
    call http_slice_eq
    test eax,eax
    jz .chk_tts
.audio_handle:
    ; P4 (Agent C): multipart WAV upload -> parse + env trigger + dumps;
    ; response stays 503 until the engine consumes the trigger.
    post_guard_noct http_audio_handle

.chk_tts:
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_tts]
    call http_slice_eq
    test eax,eax
    jz .chk_images
    post_guard http_handle_modality

.chk_images:
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_images]
    call http_slice_eq
    test eax,eax
    jz .chk_ocr
    post_guard http_handle_modality

.chk_ocr:
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_ocr]
    call http_slice_eq
    test eax,eax
    jz .not_found
    post_guard http_handle_modality

.chk_put:
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    lea rdx,[k_m_put]
    call http_slice_eq
    test eax,eax
    jz .chk_delete
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    call http_path_slot_weights
    cmp eax,0
    jl .not_found
    mov [adm_path_slot],eax
    post_guard_noct http_admin_put_weights

.chk_delete:
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    lea rdx,[k_m_delete]
    call http_slice_eq
    test eax,eax
    jz .not_found
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    call http_path_slot_endpoint
    cmp eax,0
    jl .not_found
    test ebp,HTTP_AUTHORIZED
    jz .unauthorized
    mov rdi,rbx
    mov esi,eax
    call http_admin_delete
    jmp .finish_conn

.too_large:
    lea rsi,[k_http_413]
    lea rcx,[k_err_large]
    mov r8d,K_ERR_LARGE_LEN
    jmp .error
.unsupported_media:
    lea rsi,[k_http_415]
    lea rcx,[k_err_ct]
    mov r8d,K_ERR_CT_LEN
    jmp .error
.unauthorized:
    lea rsi,[k_http_401]
    lea rcx,[k_err_auth]
    mov r8d,K_ERR_AUTH_LEN
    jmp .error
.bad_req:
    lea rsi,[k_http_400]
    lea rcx,[k_err_badreq]
    mov r8d,K_ERR_BADREQ_LEN
.error:
    mov rdi,rbx
    lea rdx,[k_ct_json]
    call http_send_simple
    jmp .finish_conn

.not_found:
    mov rdi,rbx
    lea rsi,[k_http_404]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_notfound]
    mov r8d,K_ERR_NOTFOUND_LEN
    call http_send_simple

.finish_conn:
    or byte [rbx+TCB_FLAGS],TCB_F_HTTP_DONE
    inc qword [http_req_count]
    mov rdi,rbx
    call tcp_flush_and_close
    mov eax,1
    jmp .out

.wait:
    xor eax,eax
.out:
    add rsp,80
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret