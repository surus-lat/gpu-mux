; tests/native_http_mux.asm - native ELF64 harness for the gpu-mux M1
; control plane. Plays a fixed sequence of HTTP requests through the real
; http_try_handle (Bearer auth, /admin/*, slot routing, multimodal routes)
; against the shipped parser in net/http_openai.inc + hal/slot_mux.inc.
; Responses go to stdout concatenated; tests/test_http_mux.py splits them.
bits 64
default rel
global _start
%define QWEN35_ENGINE
%define LLM_INFO_NAME_PTR 0
%define TH_YOU_FG 0
%macro say 1
%endmacro
%include "net/tcp_layout.inc"

section .text
%include "net/http_openai.inc"

_start:
    cmp qword [rsp],1
    je .with_token
    mov rsi,[rsp+16]
    cmp byte [rsi],'n'
    je .slot
.with_token:
    lea rsi,[fixture_token]
    lea rdi,[http_token]
    mov ecx,32
    rep movsb
.slot:
    mov edi,12288
    call slot_table_init
    lea rdi,[fixture_generate]
    call http_register_engine
    lea rbx,[net_tcp_conns]
    lea r12,[rx]
    lea r13,[req_table]
.rep_loop:
    mov rsi,[r13]
    test rsi,rsi
    jz .done
    mov rcx,[r13+8]
    mov r14,rcx
    lea rdi,[rx]
    rep movsb
    lea rdi,[rbx]
    xor eax,eax
    mov ecx,TCP_TCB_SIZE
    rep stosb
    mov byte [rbx+TCB_STATE],TCP_ESTABLISHED
    mov [rbx+TCB_RX_PTR],r12
    mov [rbx+TCB_RX_LEN],r14d
    mov rdi,rbx
    call http_try_handle
    add r13,16
    jmp .rep_loop
.done:
    xor edi,edi
    cmp byte [rx+TCP_RX_BUF_CAP],0xa5
    je exit_process
    mov edi,1
exit_process:
    mov eax,60
    syscall

fixture_generate:
    mov eax,1
    ret

tcp_send:
    mov eax,1
    mov edi,1
    syscall
    cmp rax,rdx
    jne .tcp_fail
    mov eax,1
    ret
.tcp_fail:
    mov edi,1
    mov eax,60
    syscall

net_fmt_ip:
    mov rax,'10.0.0.1'
    mov [rdi],rax
    lea rax,[rdi+8]
    mov byte [rax],0
    ret

app_fs_find_web:
    lea rax,[fixture_app]
    mov edx,2
    ret

agent_http_generate:
agent_run_steps:
    ret
llm_hal_ctx_switch:
    ret
net_poll:
net_poll_rx_only:
tcp_flush_and_close:
nl:
ui_set_fg:
puts:
print_dec:
emit:
    ret

section .rodata
%include "net/net_data.inc"
%include "net/web_ui.inc"
fixture_token: db '0123456789abcdef0123456789abcdef'
fixture_app: db 'ok'

req_status_noauth:
    db `GET /admin/status HTTP/1.1\r\nHost: 10.0.0.1:8080\r\n\r\n`
req_status_noauth_len equ $ - req_status_noauth

req_status:
    db `GET /admin/status HTTP/1.1\r\nHost: 10.0.0.1:8080\r\nAuthorization: Bearer 0123456789abcdef0123456789abcdef\r\n\r\n`
req_status_len equ $ - req_status

req_create:
    db `POST /admin/endpoints HTTP/1.1\r\nHost: 10.0.0.1:8080\r\nAuthorization: Bearer 0123456789abcdef0123456789abcdef\r\nContent-Type: application/json\r\nContent-Length: 99\r\n\r\n`
    db '{"endpoint_id":"ep-test","model":"m1","family":"qwen3","vram_quota_bytes":209715200,"ctx_max":8192}'
req_create_len equ $ - req_create

req_create_big:
    db `POST /admin/endpoints HTTP/1.1\r\nHost: 10.0.0.1:8080\r\nAuthorization: Bearer 0123456789abcdef0123456789abcdef\r\nContent-Type: application/json\r\nContent-Length: 101\r\n\r\n`
    db '{"endpoint_id":"ep-big","model":"big","family":"qwen3","vram_quota_bytes":25769803776,"ctx_max":8192}'
req_create_big_len equ $ - req_create_big

req_put:
    db `PUT /admin/slots/0/weights HTTP/1.1\r\nHost: 10.0.0.1:8080\r\nAuthorization: Bearer 0123456789abcdef0123456789abcdef\r\nX-Expected-Sha256: 6bc286b1244900caf29cc27a0fc29ecfb20f09463bee621a0a23d59bb24e92c4\r\nContent-Length: 256\r\n\r\n`
    db `GGUF`
    times 252 db 0xAB
req_put_len equ $ - req_put

req_put_badslot:
    db `PUT /admin/slots/9/weights HTTP/1.1\r\nHost: 10.0.0.1:8080\r\nAuthorization: Bearer 0123456789abcdef0123456789abcdef\r\nContent-Length: 4\r\n\r\n`
    db `GGUF`
req_put_badslot_len equ $ - req_put_badslot

req_create_c:
    db `POST /admin/endpoints HTTP/1.1\r\nHost: 10.0.0.1:8080\r\nAuthorization: Bearer 0123456789abcdef0123456789abcdef\r\nContent-Type: application/json\r\nContent-Length: 97\r\n\r\n`
    db '{"endpoint_id":"ep-c","model":"m3c","family":"qwen3","vram_quota_bytes":209715200,"ctx_max":8192}'
req_create_c_len equ $ - req_create_c
req_put1:
    db `PUT /admin/slots/1/weights HTTP/1.1\r\nHost: 10.0.0.1:8080\r\nAuthorization: Bearer 0123456789abcdef0123456789abcdef\r\nX-Expected-Sha256: 6bc286b1244900caf29cc27a0fc29ecfb20f09463bee621a0a23d59bb24e92c4\r\nContent-Length: 256\r\n\r\n`
    db `GGUF`
    times 252 db 0xAB
req_put1_len equ $ - req_put1
req_chat_xep_c:
    db `POST /v1/chat/completions HTTP/1.1\r\nHost: 10.0.0.1:8080\r\nAuthorization: Bearer 0123456789abcdef0123456789abcdef\r\nContent-Type: application/json\r\nContent-Length: 45\r\nX-Endpoint-Id: ep-c\r\n\r\n`
    db '{"messages":[{"role":"user","content":"hi"}]}'
req_chat_xep_c_len equ $ - req_chat_xep_c

req_models:
    db `GET /v1/models HTTP/1.1\r\nHost: 10.0.0.1:8080\r\nAuthorization: Bearer 0123456789abcdef0123456789abcdef\r\n\r\n`
req_models_len equ $ - req_models

req_chat:
    db `POST /v1/chat/completions HTTP/1.1\r\nHost: 10.0.0.1:8080\r\nAuthorization: Bearer 0123456789abcdef0123456789abcdef\r\nContent-Type: application/json\r\nContent-Length: 58\r\n\r\n`
    db '{"model":"m1","messages":[{"role":"user","content":"hi"}]}'
req_chat_len equ $ - req_chat

req_chat_404:
    db `POST /v1/chat/completions HTTP/1.1\r\nHost: 10.0.0.1:8080\r\nAuthorization: Bearer 0123456789abcdef0123456789abcdef\r\nContent-Type: application/json\r\nContent-Length: 60\r\n\r\n`
    db '{"model":"nope","messages":[{"role":"user","content":"hi"}]}'
req_chat_404_len equ $ - req_chat_404

req_chat_xep:
    db `POST /v1/chat/completions HTTP/1.1\r\nHost: 10.0.0.1:8080\r\nAuthorization: Bearer 0123456789abcdef0123456789abcdef\r\nX-Endpoint-Id: ep-test\r\nContent-Type: application/json\r\nContent-Length: 45\r\n\r\n`
    db '{"messages":[{"role":"user","content":"hi"}]}'
req_chat_xep_len equ $ - req_chat_xep

req_emb:
    db `POST /v1/embeddings HTTP/1.1\r\nHost: 10.0.0.1:8080\r\nAuthorization: Bearer 0123456789abcdef0123456789abcdef\r\nContent-Type: application/json\r\nContent-Length: 30\r\n\r\n`
    db '{"model":"m1","input":"hello"}'
req_emb_len equ $ - req_emb

req_asr:
    db `POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 10.0.0.1:8080\r\nAuthorization: Bearer 0123456789abcdef0123456789abcdef\r\nContent-Type: application/json\r\nContent-Length: 14\r\n\r\n`
    db '{"model":"m1"}'
req_asr_len equ $ - req_asr

req_delete:
    db `DELETE /admin/endpoints/0 HTTP/1.1\r\nHost: 10.0.0.1:8080\r\nAuthorization: Bearer 0123456789abcdef0123456789abcdef\r\n\r\n`
req_delete_len equ $ - req_delete

align 8, db 0
req_table:
    dq req_status_noauth, req_status_noauth_len
    dq req_status, req_status_len
    dq req_create, req_create_len
    dq req_create, req_create_len
    dq req_create_big, req_create_big_len
    dq req_put, req_put_len
    dq req_put_badslot, req_put_badslot_len
    dq req_create_c, req_create_c_len
    dq req_put1, req_put1_len
    dq req_chat_xep_c, req_chat_xep_c_len
    dq req_models, req_models_len
    dq req_chat, req_chat_len
    dq req_chat_404, req_chat_404_len
    dq req_emb, req_emb_len
    dq req_asr, req_asr_len
    dq req_chat_xep, req_chat_xep_len
    dq req_delete, req_delete_len
    dq req_status, req_status_len
    dq 0, 0

section .data
rx: times TCP_RX_BUF_CAP db 0
    db 0xa5

section .bss
%imacro reserve_align 1
    resb (-($-$$)) & (%1-1)
%endmacro
%include "state.inc"
