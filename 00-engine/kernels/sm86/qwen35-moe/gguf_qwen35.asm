; GGUF v3, little endian. Strings point into a read-only file mapping.
; Index records retain every tensor extent and the physical packed row stride.
%define MAX_TENSORS 4096
%define MAX_META 1024
struc tensor
    .name: resq 1                   ; pointer to length-prefixed name
    .k: resd 1
    .n: resd 1
    .experts: resd 1
    .type: resd 1
    .row: resq 1
    .offset: resq 1
    .bytes: resq 1
    .imma: resq 1                   ; optional row-planar Q8 copy
endstruc
section .bss
tensor_index: resb MAX_TENSORS * tensor_size
extra_tensors: resb 512 * tensor_size
extra_tensor_count: resq 1
metadata: resq MAX_META * 2         ; key, pointer to type tag
tensor_count: resq 1
meta_count: resq 1
file_base: resq 1
file_end: resq 1
data_base: resq 1
data_bytes: resq 1
is_qwen4: resb 1
is_granite: resb 1
gg_eos_id: resd 1
prim_file_base: resq 1
prim_file_end: resq 1
arch2_present: resb 1
arch2_same: resb 1
ctx_arch: resb 1
prim_is_granite: resb 1
prim_is_qwen4: resb 1
imma_buf: resq 1
imma_buf_sz: resq 1
is_vision: resb 1
is_cohere: resb 1
vis_w_va: resq 1
vis_x_va: resq 1
vis_y_va: resq 1
vis_reg_base: resq 1
vis_patch_off: resq 1
vis_xb: resq 1
vis_lnb: resq 1
vis_qb: resq 1
vis_kb: resq 1
vis_vb: resq 1
vis_zero: resq 1
vis_tva: resq 1
vis_qh: resq 1
vis_kh: resq 1
vis_vt: resq 1
vis_scores: resq 1
vis_attnp: resq 1
vis_attnpad: resq 1
vis_sys: resq 1
vis_hcnt: resq 1
vis_p1: resq 1
vis_p2: resq 1
vis_fc1t: resq 1
vis_fc1b: resq 1
vis_tap0: resq 1
vis_tap1: resq 1
vis_tap2: resq 1
vis_imgfeat: resq 1
vis_dsout0: resq 1
vis_dsout1: resq 1
vis_dsout2: resq 1
g_img_pos: resq 1
img_inj_lo: resq 1
img_inj_cnt: resq 1
img_inj_dst: resq 1
img_inj_srcoff: resq 1
g_img_inject: resb 1
g_ppm_buf: resq 1
g_ppm_data: resq 1
g_ppm_ready: resb 1
g_ppm_w: resd 1
g_ppm_h: resd 1
blob_mode: resb 1
blob_win: resq 1
vram_blob: resb 1
blob_hdr: resq 4
; --- Co-residence (Cohere slot on a text boot): dual parser state ---
coh_mode: resb 1
tmp_index: resb MAX_TENSORS * tensor_size
shadow_index: resb MAX_TENSORS * tensor_size
tmp_meta: resq MAX_META * 2
main_tc: resq 1
main_mc: resq 1
main_data_base: resq 1
main_file_base: resq 1
main_file_end: resq 1
main_is_cohere: resb 1
main_is_qwen4: resb 1
main_is_granite: resb 1
main_is_vision: resb 1
main_use_imma: resb 1
main_kv_half: resb 1
main_eos: resq 1
main_data_bytes: resq 1
main_extra_tc: resq 1
main_gpu_up: resb 1
shadow_tc: resq 1
shadow_data_base: resq 1
shadow_data_bytes: resq 1
coh_fb_ptr: resq 1
coh_win_ptr: resq 1
coh_tw_ptr: resq 1
coh_sig: resd 40000
coh_re: resd 512
coh_im: resd 512
coh_pow: resd 257
coh_mel: resd 251*128
coh_mean: resd 128
coh_var: resd 128
coh_tmp: resd 1
coh_frm: resd 1
coh_bufA: resq 1
coh_bufT: resq 1
coh_bufP: resq 1
coh_w_pw1: resq 1
coh_w_pw2: resq 1
coh_w_out: resq 1
coh_p_conv0w: resq 1
coh_p_conv0b: resq 1
coh_p_dw1w: resq 1
coh_p_dw1b: resq 1
coh_p_dw2w: resq 1
coh_p_dw2b: resq 1
coh_p_pw1b: resq 1
coh_p_pw2b: resq 1
coh_p_outb: resq 1
coh_gw: resq 1
coh_gx: resq 1
coh_gy: resq 1
coh_gm: resd 1
coh_gk: resd 1
coh_gbatch: resd 1
coh_bias_ptr: resq 1
coh_brows: resd 1
coh_bcols: resd 1
coh_mask_from: resd 1
coh_tr_src: resq 1
coh_tr_dst: resq 1
coh_tr_C: resd 1
coh_tr_T: resd 1
coh_tr_F: resd 1
coh_tr_dir: resd 1
coh_tr_SS: resd 1
coh_tr_DS: resd 1
coh_bstride: resd 1
coh_dw_Tin: resd 1
coh_dw_Fin: resd 1
coh_dw_Tout: resd 1
coh_dw_Fout: resd 1
coh_dw_valid: resd 1
coh_dw_w: resq 1
coh_dw_b: resq 1
coh_c: resd 1
coh_oh: resd 1
coh_ow: resd 1
coh_tt: resd 1
coh_tf: resd 1
coh_tc: resd 1
coh_bi: resd 1
coh_bj: resd 1
coh_enc_ptr: resq 1
coh_sx_ptr: resq 1
coh_gw0: resq 1
coh_gx0: resq 1
coh_q_ptr: resq 1
coh_k_ptr: resq 1
coh_v_ptr: resq 1
coh_att_ptr: resq 1
coh_cos_ptr: resq 1
coh_sin_ptr: resq 1
coh_qk_t: resd 1
coh_qk_h: resd 1
coh_rt_i: resd 1
coh_rt_t: resd 1
coh_rt_inv: resd 1
coh_rt_tmp: resd 1
coh_rt_val: resd 1
coh_at_h: resd 1
coh_at_t: resd 1
coh_at_s: resd 1
coh_at_d: resd 1
coh_at_sum: resd 1
coh_at_max: resd 1
coh_scores: resd 256
coh_pw_ptr: resq 1
coh_wbig_ptr: resq 1
; --- D7 (long audio): session accumulator + weight cache ---
coh_sess_ptr:    resq 1       ; 96 KiB accumulator VA (sysmem coherent)
coh_sess_len:    resq 1       ; bytes currently in accumulator
coh_wc_cur:      resq 1       ; weight-cache bump cursor (VRAM)
coh_wc_p:        resq 1       ; weight-cache tensor entry ptr
coh_wc_n:        resq 1       ; weight-cache remaining tensor count
coh_wcache_base: resq 1       ; VRAM blob VA (mirrors tensor data layout)
coh_wcache_done: resd 1       ; 1 once the init staging pass completes
coh_seA:  resq 1              ; D7 append scratch: acc base / eff len / new
coh_seL:  resq 1
coh_seN:  resq 1
coh_seNL: resq 1
coh_seP:  resq 1
coh_seW:  resq 1
coh_seJ:  resq 1
coh_seW2: resq 1
coh_seS:  resq 1
coh_seM:  resq 1
coh_encproj_ptr: resq 1
coh_ck_ptr: resq 1
coh_dec_x_ptr: resq 1
coh_dx_ptr: resq 1
coh_dq_ptr: resq 1
coh_dk_ptr: resq 1
coh_dv_ptr: resq 1
coh_datt_ptr: resq 1
coh_dout_ptr: resq 1
coh_dgate_ptr: resq 1
coh_dup_ptr: resq 1
coh_xv_ptr: resq 1
coh_sk_ptr: resq 1
coh_sv_ptr: resq 1
coh_dlogits_ptr: resq 1
coh_amax: resd 1
coh_amaxid: resd 1
coh_amb: resd 1
coh_ami: resd 1
coh_emb_ram: resq 1
coh_emb_vram: resq 1
coh_att_srcK: resq 1
coh_att_srcV: resq 1
coh_dec_j: resd 1
coh_dec_pos: resd 1
coh_da_h: resd 1
coh_da_s: resd 1
coh_da_d: resd 1
coh_da_kvh: resd 1
coh_att_ns: resd 1
coh_att_kvstride: resd 1
coh_att_grp: resd 1
coh_emb_b: resd 1
coh_emb_k: resd 1
coh_rp_j: resd 1
coh_dg_m: resd 1
coh_dg_k: resd 1
coh_dcos: resd 64
coh_dsin: resd 64
coh_pscores: resd 256
coh_Tv: resd 1
coh_nsamp: resd 1
coh_nvalid: resd 1
coh_ntot: resd 1
coh_T0: resd 1
coh_T1: resd 1
coh_T2: resd 1
coh_t0valid: resd 1
coh_v1valid: resd 1
coh_v2valid: resd 1
coh_from_wav: resd 1
coh_inited: resd 1
coh_boot_halt: resd 1
coh_from_boot: resd 1
coh_audio_ptr: resq 1
coh_text_ptr: resq 1
coh_tokoff_ptr: resq 1
coh_tokcnt: resd 1
coh_dt_i: resd 1
coh_seq: resd 300
coh_glu_ptr: resq 1
coh_conv_ptr: resq 1
coh_dw_ptr: resq 1
coh_dwb_ptr: resq 1
coh_gl_t: resd 1
coh_gl_a: resd 1
coh_enc_i: resd 1
coh_name_buf: resb 80
coh_gl_d: resd 1
coh_dw_t: resd 1
coh_dw_c: resd 1
coh_dw_tap: resd 1
coh_rn_src: resq 1
coh_ff2_ptr: resq 1
coh_w_ff1g: resq 1
coh_w_ff1u: resq 1
coh_w_ff1d: resq 1
coh_w_ff2g: resq 1
coh_w_ff2u: resq 1
coh_w_ff2d: resq 1
coh_w_attnq: resq 1
coh_w_attnk: resq 1
coh_w_attnv: resq 1
coh_w_attno: resq 1
coh_gkorig: resd 1
coh_gk_stride: resd 1
coh_gq4: resd 1
coh_gflags: resd 1
coh_sk_s: resd 1
coh_sk_n: resd 1
coh_sk_b: resd 1
coh_sk_c: resd 1
coh_rn_i: resd 1
coh_rn_j: resd 1
coh_emb_type: resd 1
alignb 8
coh_silu_tmp: resq 1
coh_sk_out: resq 1
coh_gy0: resq 1
ple_file_base: resq 1
ple_file_end: resq 1
ple_table_base: resq 1
ple_table_rows: resq 1
ple_row_bytes: resq 1
section .rodata
meta_width: db 1,1,2,2,4,4,4,1,0,0,8,8,8
align 4
; Each pair describes elements and bytes per GGML block (types 0..30).
packing: dw 1,4, 1,2, 32,18, 32,20, 0,0, 0,0, 32,22, 32,24, 32,34, 32,36
         dw 256,84, 256,110, 256,144, 256,176, 256,210
         dw 0,0, 0,0, 0,0, 0,0, 0,0, 32,18, 0,0, 0,0, 256,136
         dw 0,0, 0,0, 0,0, 0,0, 0,0, 0,0, 1,2
key_alignment: db 'general.alignment',0
key_arch: db 'general.architecture',0
key_eos: db 'tokenizer.ggml.eos_token_id',0
arch_dense: db 'qwen35',0
arch_moe: db 'qwen35moe',0
arch_vision: db 'granite_vision',0
arch_qwen4: db 'qwen4exp',0
arch_granite: db 'granite',0
arch_cohere: db 'cohere_asr_v2',0
ple_tensor_name: db 'per_layer_token_embd.weight',0
bad_gguf: db 'Invalid or unsupported GGUF header, tensor layout or architecture',10,0
section .text
; RSI is the cursor. Check the whole read before advancing.
%macro NEED 1
    mov rdx, [file_end]
    sub rdx, rsi
    cmp rdx, %1
    jb fail_gguf
%endmacro
gg_string:
    NEED 8
    lodsq
    NEED rax
    add rsi, rax
    ret
gg_open:
    call sys_openat_ro
    test rax,rax
    js fail_gguf
    mov r12,rax
    sub rsp,144
    mov edi,r12d
    mov rsi,rsp
    call sys_fstat
    test rax,rax
    js fail_gguf
    mov r13,[rsp+48]
    add rsp,144
    cmp r13,24
    jb fail_gguf
    mov rdi,r13
    mov rsi,r12
    call sys_mmap_file
    test rax,rax
    js fail_gguf
    mov [file_base],rax
    add r13,rax
    mov [file_end],r13
    mov rdi,r12
    call sys_close
gg_parse_at:
    mov rsi,[file_base]
    lodsd
    cmp eax,0x46554747
    jne fail_gguf
    lodsd
    cmp eax,3
    jne fail_gguf
    lodsq
    cmp rax,MAX_TENSORS
    ja fail_gguf
    test eax,eax
    jz fail_gguf
    mov [tensor_count],rax
    lodsq
    cmp rax,MAX_META
    ja fail_gguf
    mov [meta_count],rax
    mov r14,rax
    lea r15,[metadata]
.meta:
    test r14,r14
    jz .tensors
    mov [r15],rsi
    call gg_string
    mov [r15+8],rsi
    NEED 4
    lodsd
    mov ecx,1
    cmp eax,9
    jne .values
    NEED 12
    lodsd
    mov rcx,[rsi]
    add rsi,8
.values:
    cmp eax,12
    ja fail_gguf
    cmp eax,8
    je .strings
    lea rdi,[meta_width]
    movzx eax,byte [rdi+rax]
    test eax,eax
    jz fail_gguf
    mul rcx
    test rdx,rdx
    jnz fail_gguf
    NEED rax
    add rsi,rax
    jmp .next
.strings:
    test rcx,rcx
    jz .next
    call gg_string
    dec rcx
    jmp .strings
.next:
    add r15,16
    dec r14
    jmp .meta
.tensors:
    lea r15,[tensor_index]
    mov r14,[tensor_count]
.tensor:
    mov [r15+tensor.name],rsi
    call gg_string
    NEED 4
    lodsd
    lea ecx,[rax-1]
    cmp ecx,2
    ja fail_gguf
    mov ecx,eax
    mov dword [r15+tensor.n],1
    mov dword [r15+tensor.experts],1
    xor edi,edi
.dim:
    NEED 8
    lodsq
    test rax,rax
    jz fail_gguf
    cmp rax,0x7fffffff
    ja fail_gguf
    mov [r15+tensor.k+rdi*4],eax
    inc edi
    loop .dim
    NEED 12
    lodsd
    cmp eax,30
    ja fail_gguf
    mov [r15+tensor.type],eax
    lea rdi,[packing]
    lea rdi,[rdi+rax*4]
    movzx ecx,word [rdi]
    test ecx,ecx
    jz fail_gguf
    mov eax,[r15+tensor.k]
    xor edx,edx
    div ecx
    test edx,edx
    jnz fail_gguf
    movzx ecx,word [rdi+2]
    imul rax,rcx
    mov [r15+tensor.row],rax
    mov ecx,[r15+tensor.n]
    mul rcx
    test rdx,rdx
    jnz fail_gguf
    mov ecx,[r15+tensor.experts]
    mul rcx
    test rdx,rdx
    jnz fail_gguf
    mov [r15+tensor.bytes],rax
    lodsq
    mov [r15+tensor.offset],rax
    add r15,tensor_size
    dec r14
    jnz .tensor
    mov r13,rsi
    lea rdi,[key_alignment]
    call gg_meta
    mov ecx,32
    test rax,rax
    jz .align
    cmp dword [rax],4
    jne fail_gguf
    mov ecx,[rax+4]
    test ecx,ecx
    jz fail_gguf
    lea edx,[rcx-1]
    test edx,ecx
    jnz fail_gguf
.align:
    sub r13,[file_base]
    lea r13,[r13+rcx-1]
    neg rcx
    and r13,rcx
    add r13,[file_base]
    mov [data_base],r13
    mov rax,[file_end]
    sub rax,r13
    jc fail_gguf
    mov [data_bytes],rax
    lea r15,[tensor_index]
    mov r14,[tensor_count]
.span:
    mov rcx,rax
    sub rcx,[r15+tensor.offset]
    jc fail_gguf
    cmp rcx,[r15+tensor.bytes]
    jb fail_gguf
    add r15,tensor_size
    dec r14
    jnz .span
    lea rdi,[key_arch]
    call gg_meta
    test rax,rax
    jz fail_gguf
    cmp dword [rax],8
    jne fail_gguf
    lea rsi,[rax+4]
    mov byte [is_qwen4],0
    mov byte [is_granite],0
    mov byte [is_vision],0
    mov byte [is_cohere],0
    mov byte [kv_half],1
    mov qword [extra_tensor_count],0
    lea rdi,[arch_dense]
    call gg_equal
    je .ok
    lea rdi,[arch_moe]
    call gg_equal
    je .ok
    lea rdi,[arch_qwen4]
    call gg_equal
    je .q4_ok
    lea rdi,[arch_vision]
    call gg_equal
    je .vis_ok
    lea rdi,[arch_cohere]
    call gg_equal
    je .coh_ok
    lea rdi,[arch_granite]
    call gg_equal
    jne fail_gguf
    mov byte [is_granite],1
    mov byte [use_imma],0
    mov byte [kv_half],0
    jmp .ok
.q4_ok:
    mov byte [is_qwen4],1
    jmp .ok
.vis_ok:
    mov byte [is_vision],1
    jmp .ok
.coh_ok:
    mov byte [is_cohere],1
    mov byte [use_imma],0
    mov byte [kv_half],0
.ok:
    ; GGUF eos id for the decode stop check; absent/non-u32 stays 0.
    lea rdi,[key_eos]
    call gg_meta
    test rax,rax
    jz .eos_done
    cmp dword [rax],4
    jne .eos_done
    mov eax,[rax+4]
    mov [gg_eos_id],eax
.eos_done:
    ret
; Create a row-contiguous sub-tensor descriptor in extra_tensors[].
; RDI = src tensor*, ESI = first row, EDX = row count -> RAX = new tensor*
gg_make_slice:
    mov rax,[extra_tensor_count]
    cmp rax,512
    jae fail_gguf
    inc qword [extra_tensor_count]
    imul rax,tensor_size
    lea rcx,[extra_tensors+rax]
    mov rax,[rdi+tensor.name]
    mov [rcx+tensor.name],rax
    mov eax,[rdi+tensor.k]
    mov [rcx+tensor.k],eax
    mov [rcx+tensor.n],edx
    mov dword [rcx+tensor.experts],1
    mov eax,[rdi+tensor.type]
    mov [rcx+tensor.type],eax
    mov r8,[rdi+tensor.row]
    mov [rcx+tensor.row],r8
    mov eax,esi
    imul rax,r8
    add rax,[rdi+tensor.offset]
    mov [rcx+tensor.offset],rax
    mov eax,edx
    imul rax,r8
    mov [rcx+tensor.bytes],rax
    mov qword [rcx+tensor.imma],0
    mov rax,rcx
    ret
; Parse an in-memory PLE GGUF shard (RDI = base, RSI = byte_size).
; Finds per_layer_token_embd.weight (IQ4_NL, type 20) and sets ple_table_base/rows/row_bytes.
gg_parse_ple_mem:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [ple_file_base],rdi
    lea rax,[rdi+rsi]
    mov [ple_file_end],rax
    mov rsi,rdi
    cmp qword [ple_file_end],rdi
    jbe fail_gguf
    mov rdx,[ple_file_end]
    sub rdx,rsi
    cmp rdx,24
    jb fail_gguf
    lodsd
    cmp eax,0x46554747
    jne fail_gguf
    lodsd
    cmp eax,3
    jne fail_gguf
    lodsq                           ; n_tensors
    mov r12,rax
    lodsq                           ; n_meta
    mov r14,rax
    mov r15d,32                     ; default alignment
.pmeta:
    test r14,r14
    jz .ptensors
    ; key string
    mov rbx,rsi
    lodsq
    add rsi,rax
    lodsd                           ; value type
    mov ecx,1
    cmp eax,9
    jne .pval
    lodsd
    mov rcx,[rsi]
    add rsi,8
.pval:
    cmp eax,8
    je .pstr
    ; check general.alignment (type 4)
    cmp eax,4
    jne .pskip
    cmp rcx,1
    jne .pskip
    push rax                        ; gg_equal clobbers rcx and al: keep
    push rcx                        ; the type and count for .pskip
    push rsi
    mov rsi,rbx
    lea rdi,[key_alignment]
    call gg_equal
    pop rsi
    pop rcx
    pop rax
    jne .pskip
    mov r15d,[rsi]
.pskip:
    lea rdi,[meta_width]
    movzx eax,byte [rdi+rax]
    mul rcx
    add rsi,rax
    jmp .pnext
.pstr:
    test rcx,rcx
    jz .pnext
    lodsq
    add rsi,rax
    dec rcx
    jmp .pstr
.pnext:
    dec r14
    jmp .pmeta
.ptensors:
    xor r8d,r8d                     ; found_off
    xor r9d,r9d                     ; found_rows
    xor r10d,r10d                   ; found_row_bytes
    xor r11d,r11d                   ; found_flag
.ptloop:
    test r12,r12
    jz .pdone
    mov rbx,rsi                     ; length-prefixed name
    lodsq
    add rsi,rax
    lodsd                           ; ndim
    mov ecx,eax
    push rbp
    xor ebp,ebp                     ; ne0
    mov eax,1                       ; ne1
    xor edi,edi
.pdim:
    mov rdx,[rsi]
    add rsi,8
    cmp edi,0
    jne .pd1
    mov rbp,rdx
    jmp .pdn
.pd1:
    cmp edi,1
    jne .pdn
    mov rax,rdx
.pdn:
    inc edi
    dec ecx
    jnz .pdim
    mov rdx,rbp
    pop rbp
    ; now rdx = ne0 (128), rax = ne1 (160003584)
    push rdx
    push rax
    lodsd                           ; type
    mov ecx,eax
    lodsq                           ; offset
    mov r13,rax
    pop rax                         ; ne1
    pop rdx                         ; ne0
    push rax                        ; gg_equal clobbers al: keep ne1
    push rsi
    push rcx
    mov rsi,rbx
    lea rdi,[ple_tensor_name]
    call gg_equal
    pop rcx
    pop rsi
    pop rax
    jne .ptnext
    cmp ecx,20                      ; IQ4_NL
    jne fail_gguf
    ; row_bytes = (ne0 / 32) * 18
    shr rdx,5
    imul rdx,18
    mov r8,r13
    mov r9,rax
    mov r10,rdx
    mov r11d,1
.ptnext:
    dec r12
    jmp .ptloop
.pdone:
    test r11d,r11d
    jz fail_gguf
    ; align data_base relative to ple_file_base
    mov rcx,r15
    sub rsi,[ple_file_base]
    lea rsi,[rsi+rcx-1]
    neg rcx
    and rsi,rcx
    add rsi,[ple_file_base]
    add rsi,r8
    mov [ple_table_base],rsi
    mov [ple_table_rows],r9
    mov [ple_row_bytes],r10
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%ifndef BAREMETAL_BRIDGE
; Open and mmap a PLE GGUF shard from filesystem path in RDI.
gg_open_ple:
    push r12
    push r13
    call sys_openat_ro
    test rax,rax
    js fail_gguf
    mov r12,rax
    sub rsp,144
    mov edi,r12d
    mov rsi,rsp
    call sys_fstat
    test rax,rax
    js fail_gguf
    mov r13,[rsp+48]
    add rsp,144
    mov rdi,r13
    mov rsi,r12
    call sys_mmap_file
    test rax,rax
    js fail_gguf
    push rax
    mov rdi,r12
    call sys_close
    pop rdi
    mov rsi,r13
    call gg_parse_ple_mem
    pop r13
    pop r12
    ret
%endif
; Compare C string RDI and length-prefixed mapped string RSI. Preserve inputs.
gg_equal:
    xor ecx,ecx
.loop:
    cmp rcx,[rsi]
    je .end
    mov al,[rdi+rcx]
    test al,al
    jz .short
    cmp al,[rsi+rcx+8]
    jne .ret
    inc rcx
    jmp .loop
.end:
    cmp byte [rdi+rcx],0
.ret:
    ret
.short:
    cmp rcx,[rsi]
    ret
gg_meta:
    lea r8,[metadata]
    mov r9,[meta_count]
    mov r10d,16
    jmp gg_lookup
gg_tensor:
    cmp byte [coh_mode],0
    je .gt_main
    lea r8,[shadow_index]
    mov r9,[shadow_tc]
    mov r10d,tensor_size
    jmp gg_lookup
.gt_main:
    lea r8,[tensor_index]
    mov r9,[tensor_count]
    mov r10d,tensor_size
gg_lookup:
    test r9,r9
    jz .absent
    mov rsi,[r8]
    call gg_equal
    je .found
    add r8,r10
    dec r9
    jmp gg_lookup
.absent:
    xor eax,eax
    ret
.found:
    mov rax,r8
    cmp r10d,16
    cmove rax,[r8+8]
    ret
fail_gguf:
    lea rdi,[bad_gguf]
    jmp fatal
