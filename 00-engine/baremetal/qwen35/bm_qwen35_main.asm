; ============================================================================
; bm_qwen35_main.asm - Zero-Linux Bare-Metal Engine Bridge for Qwen3.5 / 3.6
;
; Linked at fixed VA 0x400000 alongside unmodified qwen35-moe kernels.o,
; math.o, and tokenizer.o. Pure model engine driver: parses GGUF (reading
; general.name & general.architecture dynamically), auto-sizes 64K FP16 KV,
; uploads weights to RTX 3090 GDDR6X, populates BOOTX64.EFI's model-agnostic
; hal/llm_ops.inc vtable, and hands control to os_main_run!
; ============================================================================

bits 64
default rel

%define CHUNK 512
%define BAREMETAL_BRIDGE 1
%include "nvrm_consts.inc"

extern exp_f64
extern sass_begin,sass_end

%macro DECLARE_TYPES 1
extern %1 %+ _f32,%1 %+ _f16,%1 %+ _q8,%1 %+ _q4k,%1 %+ _q5k,%1 %+ _q6k,%1 %+ _iq4xs,%1 %+ _bf16
%endmacro
DECLARE_TYPES k_gemv
DECLARE_TYPES k_embed
DECLARE_TYPES k_moe_expert_gate_up_swiglu
DECLARE_TYPES k_moe_expert_down_accum
extern k_argmax_tiles,k_argmax_token,k_l2_128,k_norm,k_add,k_swiglu,k_attn_gate,k_shared_gate,k_conv4,k_delta128
extern k_moe_router_topk_sm86,k_rope,k_attn128,k_attn256
extern k_embed_q8_fast,k_gemv_q8_1w,k_gemv_q8_4w,k_gemv_q8_swiglu_1w,k_gemv_q8_swiglu_4w,k_silu
extern k_gemv_q4k_1w,k_moe_gate_up_swiglu_q4k,k_moe_down_q5k_accum,k_moe_down_q4k_accum,k_gemv_q6k_1w,k_gemv_f32_4w
extern k_rmsnorm_256,k_conv4_l2_fused,k_delta128_fast,k_rmsnorm_swiglu_heads
extern k_vit_ln,k_vit_bias,k_vit_add,k_vit_gelu,k_vit_gelu_erf,k_vit_softmax
extern k_quant_q8_1_vec,k_matvec_q6_k_q8_1,k_moe_gate_up_dp4a,k_moe_gate_up_dp4a_softmax
extern k_flash256_half
extern k_gemv_q8_planar
extern k_shared_gu_q8_dp4a
extern k_router_rank256,k_router_gemv2048
extern k_gemv_q8_dp4a,k_norm_quant256
extern k_qk_norm_rope_kv_half,k_attn_gate_128_half,k_attn_gate_256_half,k_attn_gate_256_prefill_half
extern k_qk_norm_rope_kv,k_attn_gate_128,k_attn_gate_256
extern k_qk_rope_kv,k_qk_rope_kv_half,k_attn128,k_attn256
extern k_argmax_fast_p1,k_argmax_fast_p2,k_vec_add_128,k_moe_router_topk_256
extern k_gemm_imma_16x16_sk4_q8_0
extern k_q8_planar
extern k_quant_q8_batch,k_gemm_imma_q8_0,k_gemm_imma_64x128_q8_0
extern k_gemm_q8_0_hmma_sm86,k_gemm_f32_hmma_sm86,k_gemm_q5k_hmma_sm86,k_gemm_q6k_hmma_sm86,k_gemm_bf16_hmma_sm86
extern k_attn_gate_256_stripes,k_attn_merge_stripes
extern k_moe_bucket_512,k_moe_grouped_q4k_hmma,k_moe_grouped_q5k_gu_hmma,k_moe_grouped_iq4xs_hmma,k_moe_grouped_q5k_hmma,k_moe_grouped_q4k_down_hmma,k_moe_scatter_add
extern k_moe_bucket_p1_cnt,k_moe_bucket_p2_scan,k_moe_bucket_p3_scatter
extern k_delta_gates_precompute,k_delta128_prefill,k_attn_gate_256_prefill
extern k_hc_broadcast,k_hc_norm4,k_hc_down_silu,k_hc_gate_mean,k_hc_write
extern k_ple_gate_bcast,k_ple_conv_add,k_moe_gate_up_swiglu_iq4xs,k_mtp_eh_combine,k_rmsnorm_sigmoid_heads
extern k_gemv_q5k_1w,k_mtp_pack_eh,k_vram_copy_128
extern k_gemv_q8_b4,k_gemv_q5k_b4,k_gemv_q6k_b4,k_gemv_q8_b2,k_gemv_q5k_b2,k_gemv_q6k_b2

; Bare-metal environment table passed by BOOTX64.EFI in RDI
%define ENV_GGUF_BASE       0
%define ENV_GGUF_SIZE       8
%define ENV_GPU_ALLOC       16
%define ENV_GPU_DMA_COPY    24
%define ENV_GPU_SUBMIT      32
%define ENV_GPU_WAIT_U64    40
%define ENV_GPU_FILL_QMD    48
%define ENV_EMIT            56
%define ENV_EMIT_SER        64
%define ENV_UI_ENTER        72
%define ENV_READ_LINE       80
%define ENV_SET_FG          88
%define ENV_REBOOT          96
%define ENV_POWEROFF        104
%define ENV_TIMER_PORT      112
%define ENV_TUI_INIT        120
%define ENV_TUI_CLEAR       128
%define ENV_HUD_REFRESH     136
%define ENV_HUD_METRICS     144
%define ENV_VRAM_FREE       152
%define ENV_NET_POLL        160
%define ENV_NET_REGISTER    168
%define ENV_NET_INFO        176
%define ENV_NET_POLL_RX     184
%define ENV_NET_ANNOUNCE    192
%define ENV_NET_INIT        200
%define ENV_LLM_OPS         208
%define ENV_OS_RUN          216
%define ENV_PLE_BASE        224
%define ENV_PLE_SIZE        232
%define ENV_VIS_BASE        256
%define ENV_VIS_SIZE        264
%define ENV_BLOB_READ       272
%define ENV_BLOB0_VRAM    280
%define ENV_BLOB1_VRAM    288
%define ENV_VIS_VRAM      296
%define BLOB_WINDOW_BYTES   (32*1024*1024)

; Shared HUD metrics struct offsets (matches ui/tui_hud.inc)
%define HM_CTX_POS          0
%define HM_CTX_MAX          8
%define HM_CUR_TPS10        16
%define HM_PEAK_TPS10       24
%define HM_TOTAL_GEN        32
%define HM_TURNS            40
%define HM_LAYERS           48
%define HM_EXPERTS          56
%define HM_WTS_MB           64
%define HM_KV_MB            72
%define HM_INFERRING        80
%define HM_THINK_ON         84
%define HM_IS_35B           88

; hal/llm_ops.inc vtable & llm_info_t offsets
%define LLM_OPS_RESET           0
%define LLM_OPS_ENCODE          8
%define LLM_OPS_DECODE_PIECE    16
%define LLM_OPS_PREFILL         24
%define LLM_OPS_GREEDY_HEAD     32
%define LLM_OPS_DECODE_STEP     40
%define LLM_OPS_COMMIT_LAST     48
%define LLM_OPS_GET_INFO        56
%define LLM_OPS_CTX_SWITCH      64
%define LLM_OPS_CTX_RESET       72

%define LLM_INFO_NAME_PTR       0
%define LLM_INFO_ARCH_PTR       8
%define LLM_INFO_CTX_POS        16
%define LLM_INFO_CTX_MAX        24
%define LLM_INFO_N_LAYERS       32
%define LLM_INFO_N_EXPERTS      40
%define LLM_INFO_TOK_IM_START   48
%define LLM_INFO_TOK_IM_END     52
%define LLM_INFO_TOK_THINK_S    56
%define LLM_INFO_TOK_THINK_E    60
%define LLM_INFO_FAMILY_ID      64
%define LLM_INFO_FLAGS          68
%define LLM_INFO_SHORT_PTR      72
%define LLM_INFO_WTS_MB         80
%define LLM_INFO_KV_MB          88
%define LLM_INFO_TOK_TR_OPEN    96
%define LLM_INFO_TOK_TR_CLOSE   100
%define LLM_INFO_TOK_EOS       104

global bm_qwen35_entry
global sys_write_all
global str_len

; ============================================================================
; Entry point pinned at exact 0x400000 (.text.entry)
; RDI = pointer to bm_env in BOOTX64.EFI
; ============================================================================
section .text.entry
bm_qwen35_entry:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [bm_env_ptr],rdi
    mov [bm_saved_rsp],rsp
    fninit

    ; Default engine configuration (auto-sized FP16 KV up to 64K, IMMA Tensor Cores)
    mov byte [use_imma],1
    mov rax,[bm_env_ptr]
    cmp qword [rax+240],0
    je .imma_keep
    mov byte [use_imma],0
.imma_keep:
    mov byte [kv_half],1
    mov dword [device],0
    mov qword [max_seq],8192
    mov qword [gen_count],192
    mov byte [no_think],1
    mov byte [raw_mode],0
    mov dword [temperature],0

    lea rdi,[k_bm_open]
    call sys_write_str
    mov rax,[bm_env_ptr]
    cmp qword [rax+ENV_GGUF_BASE],0
    je .gg_novram
    mov byte [vram_blob],1
.gg_novram:
    mov rax,[bm_env_ptr]
    cmp qword [rax+ENV_BLOB_READ],0
    je .gg_ram
    mov byte [blob_mode],1
    mov rdi,BLOB_WINDOW_BYTES
    mov esi,2|8|16
    call alloc_checked
    mov [blob_win],rax
    xor edi,edi
    xor esi,esi
    mov rdx,[blob_win]
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_GGUF_SIZE]
    cmp rcx,BLOB_WINDOW_BYTES
    jbe .gg_rsz
    mov ecx,BLOB_WINDOW_BYTES
.gg_rsz:
    call bm_blob_read
    mov [vis_y_va],rax
    mov rax,[blob_win]
    mov [file_base],rax
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_GGUF_SIZE]
    add rax,[blob_win]
    mov [file_end],rax
    cmp byte [blob_mode],0
    je .gg_done
    push rbx
    push rcx
    push rsi
    push r12
    mov al,87
    call bm_emit_ser
    mov eax,[vis_y_va]
    call eng_hex32
    mov rsi,[blob_win]
    lea r12,[k_vis_win_offsets]
    xor ecx,ecx
.gg_wlp:
    cmp ecx,5
    jae .gg_wdone
    mov eax,[r12+rcx*4]
    mov eax,[rsi+rax]
    call eng_hex32
    inc ecx
    jmp .gg_wlp
.gg_wdone:
    mov al,10
    call bm_emit_ser
    pop r12
    pop rsi
    pop rcx
    pop rbx
    call gg_parse_at
    jmp .gg_done
.gg_ram:
    lea rdi,[k_dummy_path]
    call gg_open
.gg_done:
    cmp byte [is_cohere],1
    je cohere_entry
    mov rax,[file_base]
    mov [prim_file_base],rax
    mov rax,[file_end]
    mov [prim_file_end],rax
    mov rax,[bm_env_ptr]
    mov rdi,[rax+ENV_PLE_BASE]
    mov rsi,[rax+ENV_PLE_SIZE]
    test rdi,rdi
    jz .bm_no_ple
    test rsi,rsi
    jz .bm_no_ple
    cmp byte [is_qwen4],0
    je .bm_no_ple
    call gg_parse_ple_mem
.bm_no_ple:

    lea rdi,[k_bm_init]
    call sys_write_str
    call graph_init
    call bm_extract_gguf_meta

    ; Auto-size max_seq (64K -> 32K -> 16K -> 8K -> 4K -> 2K) to exact free VRAM!
    mov rax,[bm_env_ptr]
    mov rbx,[rax+ENV_VRAM_FREE]
    mov rcx,[data_bytes]
    add rcx,260*1024*1024               ; activations + DeltaNet + alignment headroom
    cmp byte [is_qwen4],0
    je .bm_q35_est
    add rcx,320*1024*1024               ; Qwen4 HC/PLE/MTP activation + rollback buffers
    mov rdx,800*1024*1024               ; ~690 MiB IMMA Q8 planar views on Qwen4-35B-A3B
    jmp .imma_est
.bm_q35_est:
    mov rdx,350*1024*1024
    cmp qword [experts],0
    je .imma_est
    mov rdx,1460*1024*1024              ; ~1.43 GiB IMMA Q8 planar views on 35B MoE
.imma_est:
    add rcx,rdx
    xor r8d,r8d                         ; r8 = free bytes available for FP16 KV
    cmp rbx,rcx
    jbe .ctx_floor
    mov r8,rbx
    sub r8,rcx
    ; bytes_per_token = (nlayer - nlinear + mtp_ready) * 2 (K+V) * kvwidth * 2 (FP16)
    mov rax,[nlayer]
    sub rax,[nlinear]
    movzx edx,byte [mtp_ready]
    add rax,rdx
    shl rax,2
    imul rax,[kvwidth]                  ; rax = bytes_per_tok (20-22 KiB on 35B!)
    mov rcx,65536
.ctx_try:
    mov rdx,rax
    imul rdx,rcx
    cmp rdx,r8
    jbe .ctx_pick
    shr rcx,1
    cmp rcx,2048
    jae .ctx_try
.ctx_floor:
    mov ecx,2048
.ctx_pick:
    mov [max_seq],rcx
    mov rax,[kvwidth]
    imul rax,rcx
    shl rax,1                           ; FP16 KV bytes per K or V buffer
    mov [kv_bytes],rax

    call tokenizer_init
    ; Optional non-fatal lookup of native <tool_response> / </tool_response> special IDs
    call tok_tr_refresh
    jmp bm_tr_cont
tok_tr_refresh:
    mov dword [bm_tok_tr_open],0
    mov dword [bm_tok_tr_close],0
    lea rsi,[k_tok_tr_open]
    mov edx,15
    call vslot
    test edx,edx
    jz .no_tro
    dec edx
    mov [bm_tok_tr_open],edx
.no_tro:
    lea rsi,[k_tok_tr_close]
    mov edx,16
    call vslot
    test edx,edx
    jz .no_trc
    dec edx
    mov [bm_tok_tr_close],edx
.no_trc:
    ret
bm_tr_cont:
    lea rdi,[k_bm_upload]
    call sys_write_str
    xor edi,edi
    call device_init

    lea rdi,[k_bm_alloc]
    call sys_write_str
    call graph_alloc

    lea rdi,[k_bm_ready]
    call sys_write_str

    ; P2b: probe secondary-arch blob (env+240) once at init. Parse it to
    ; learn its arch flags + data_base, then restore primary metadata.
    cmp byte [blob_mode],0
    jne .probe_blob_gate
    mov rax,[bm_env_ptr]
    cmp qword [rax+240],0
    je .no_arch2
    jmp .probe_go
.probe_blob_gate:
    mov rax,[bm_env_ptr]
    cmp qword [rax+248],0
    je .no_arch2
.probe_go:
    mov byte [arch2_present],1
    mov al,[is_granite]
    mov [prim_is_granite],al
    mov al,[is_qwen4]
    mov [prim_is_qwen4],al
    cmp byte [blob_mode],0
    jne .probe_blob_src
    mov rax,[bm_env_ptr]
    mov rax,[rax+240]
    mov [file_base],rax
    mov rax,[bm_env_ptr]
    mov rax,[rax+248]
    mov rcx,[file_base]
    add rax,rcx
    mov [file_end],rax
    jmp .probe_parsed
.probe_blob_src:
    mov edi,2
    xor esi,esi
    mov rdx,[blob_win]
    mov rax,[bm_env_ptr]
    mov rcx,[rax+248]
    cmp rcx,BLOB_WINDOW_BYTES
    jbe .probe_bsz
    mov ecx,BLOB_WINDOW_BYTES
.probe_bsz:
    call bm_blob_read
    mov rax,[blob_win]
    mov [file_base],rax
    mov rax,[bm_env_ptr]
    mov rax,[rax+248]
    add rax,[blob_win]
    mov [file_end],rax
.probe_parsed:
    call gg_parse_at
    call graph_init
    mov rax,[data_base]
    cmp byte [vram_blob],0
    jne .probe_nostore
    mov [ctx_wts+8],rax
.probe_nostore:
    sub rax,[blob_win]
    mov [blob_hdr+16],rax
    cmp byte [vram_blob],0
    je .probe_nostage
    mov rdi,[data_bytes]
    xor esi,esi
    call alloc_checked
    mov [ctx_wts+8],rax
    mov r12,rax
    mov r13,[data_base]
    mov r14,[data_bytes]
.probe_uplp:
    mov r15d,16<<20
    cmp r14,r15
    cmovb r15,r14
    mov rdi,[stage]
    mov rsi,r13
    mov rdx,r15
    call stream_to_gpu
    mov rdi,r12
    mov rsi,[stage]
    mov rdx,r15
    call gpu_dma_copy
    add r12,r15
    add r13,r15
    sub r14,r15
    jnz .probe_uplp
    mov rdi,[stage]
    mov rsi,[ctx_wts+8]
    mov rdx,16
    call gpu_dma_copy
    sfence
    mov al,0x53
    call bm_emit_ser
    mov rax,[data_base]
    mov eax,[rax]
    call eng_hex32
    mov rsi,[stage]
    mov eax,[rsi]
    call eng_hex32
    mov eax,[rsi+4]
    call eng_hex32
    mov rax,[data_base]
    mov eax,[rax+4]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.probe_nostage:
    mov al,[is_granite]
    cmp al,[prim_is_granite]
    jne .arch2_diff
    mov al,[is_qwen4]
    cmp al,[prim_is_qwen4]
    jne .arch2_diff
    mov byte [arch2_same],1
    jmp .arch2_restore
.arch2_diff:
    mov byte [arch2_same],0
.arch2_restore:
    cmp byte [blob_mode],0
    jne .restore_blob
    mov rax,[prim_file_base]
    mov [file_base],rax
    mov rax,[prim_file_end]
    mov [file_end],rax
    jmp .restore_parse
.restore_blob:
    xor edi,edi
    xor esi,esi
    mov rdx,[blob_win]
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_GGUF_SIZE]
    cmp rcx,BLOB_WINDOW_BYTES
    jbe .rsz
    mov ecx,BLOB_WINDOW_BYTES
.rsz:
    call bm_blob_read
    mov rax,[blob_win]
    mov [file_base],rax
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_GGUF_SIZE]
    add rax,[blob_win]
    mov [file_end],rax
.restore_parse:
    call gg_parse_at
    call graph_init
    call tokenizer_init
    call tok_tr_refresh
.no_arch2:
; vis_find_tensor(rsi=name, rcx=len) -> rax=tensor ptr or 0.
; Preserves rbx,rbp,r12-r15. Searches tensor_index by length-prefixed name.
    call vis_pipeline
    jmp vis_after_pipeline
vis_find_tensor:
    push rbx
    push r12
    push r13
    cld
    mov r12,rsi
    mov r13,rcx
    xor ebx,ebx
.vft_lp:
    cmp rbx,[tensor_count]
    jae .vft_no
    lea rax,[tensor_index]
    mov rcx,rbx
    imul rcx,rcx,tensor_size
    add rax,rcx
    mov rcx,[rax+tensor.name]
    cmp [rcx],r13
    jne .vft_next
    lea rsi,[rcx+8]
    mov rdi,r12
    mov rcx,r13
    repe cmpsb
    je .vft_found
.vft_next:
    inc rbx
    jmp .vft_lp
.vft_found:
    lea rax,[tensor_index]
    mov rcx,rbx
    imul rcx,rcx,tensor_size
    add rax,rcx
    pop r13
    pop r12
    pop rbx
    ret
.vft_no:
    xor eax,eax
    pop r13
    pop r12
    pop rbx
    ret

; ppm_parse(rsi=buf): if P6 header valid, set [g_ppm_data] + [g_ppm_ready]=1.
ppm_parse:
    push rbx
    push r12
    mov rbx,rsi
    cmp byte [rbx],0x50
    jne .ppm_ret
    cmp byte [rbx+1],0x36
    jne .ppm_ret
    lea rsi,[rbx+2]
    xor r12d,r12d
.ppm_loop:
.ppm_skip:
    mov al,[rsi]
    cmp al,35
    je .ppm_cmt
    cmp al,32
    je .ppm_skinc
    cmp al,10
    je .ppm_skinc
    cmp al,13
    je .ppm_skinc
    cmp al,9
    je .ppm_skinc
    jmp .ppm_num
.ppm_skinc:
    inc rsi
    jmp .ppm_skip
.ppm_cmt:
    inc rsi
    cmp byte [rsi],10
    jne .ppm_cmt
    jmp .ppm_skinc
.ppm_num:
    xor eax,eax
.ppm_dig:
    movzx edx,byte [rsi]
    sub edx,0x30
    cmp edx,9
    ja .ppm_numdone
    imul eax,eax,10
    add eax,edx
    inc rsi
    jmp .ppm_dig
.ppm_numdone:
    inc r12d
    cmp r12d,3
    jb .ppm_loop
    mov al,[rsi]
    cmp al,13
    jne .ppm_nocr
    inc rsi
    mov al,[rsi]
.ppm_nocr:
    cmp al,10
    je .ppm_cr
    cmp al,32
    jne .ppm_ok
.ppm_cr:
    inc rsi
.ppm_ok:
    mov [g_ppm_data],rsi
    mov byte [g_ppm_ready],1
.ppm_ret:
    pop r12
    pop rbx
    ret

vis_pipeline:
    ; P3-2b slice: vision patch-embed GEMM smoke test (env+256 gated).
    ; Parses the vision GGUF from the 4th superblock slot, uploads
    ; patch_emb.weight to VRAM, fills a deterministic LCG patch matrix
    ; in coherent sysmem, runs k_gemv_q8_1w (batch=1024, M=1152,
    ; K=768), dumps output row0 first 8 floats (hex bits) after a 'VP'
    ; marker, then restores the primary-arch parse. Diagnostic for
    ; P3-2b bring-up; replaced by the real docling path later.
    mov rax,[bm_env_ptr]
    cmp qword [rax+ENV_VIS_BASE],0
    jne .vis_go
    cmp byte [blob_mode],0
    je vis_pipe_ret
    mov rax,[bm_env_ptr]
    cmp qword [rax+ENV_VIS_SIZE],0
    je vis_pipe_ret
.vis_go:
    cld
    push rbx
    push r12
    push r13
    push r14
    push r15
    cmp qword [g_ppm_buf],0
    jne .ppm_have
    mov rdi,800000
    mov esi,2|8|16
    call alloc_checked
    mov [g_ppm_buf],rax
    mov rcx,[bm_env_ptr]
    mov [rcx+296],rax
    cmp byte [g_ppm_ready],0
    jne .ppm_have
    mov rdi,[g_ppm_buf]
    lea rsi,[k_ppm_hdr]
    mov ecx,15
    rep movsb
    xor r8d,r8d
.ppm_gy:
    xor r9d,r9d
.ppm_gx:
    xor r10d,r10d
.ppm_c:
    mov eax,r9d
    mov edx,r8d
    add edx,edx
    add eax,edx
    mov edx,r10d
    imul edx,edx,85
    add eax,edx
    and eax,255
    mov [rdi],al
    inc rdi
    inc r10d
    cmp r10d,3
    jb .ppm_c
    inc r9d
    cmp r9d,512
    jb .ppm_gx
    inc r8d
    cmp r8d,512
    jb .ppm_gy
    mov rsi,[g_ppm_buf]
    call ppm_parse
.ppm_have:
    cmp byte [blob_mode],0
    jne .vis_blob_src
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_VIS_BASE]
    mov [file_base],rax
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_VIS_SIZE]
    mov rcx,[file_base]
    add rax,rcx
    mov [file_end],rax
    jmp .vis_parsed
.vis_blob_src:
    mov edi,3
    xor esi,esi
    mov rdx,[blob_win]
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_VIS_SIZE]
    cmp rcx,BLOB_WINDOW_BYTES
    jbe .vsz
    mov ecx,BLOB_WINDOW_BYTES
.vsz:
    call bm_blob_read
    mov rax,[blob_win]
    mov [file_base],rax
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_VIS_SIZE]
    add rax,[blob_win]
    mov [file_end],rax
.vis_parsed:
    call gg_parse_at
    cmp byte [blob_mode],0
    je .vis_nothdr
    mov rax,[data_base]
    sub rax,[blob_win]
    mov [blob_hdr+24],rax
.vis_nothdr:
    xor r12d,r12d
    lea r13,[tensor_index]
.vis_find:
    cmp r12,[tensor_count]
    jae .vis_notfound
    mov rax,[r13+tensor.name]
    cmp qword [rax],16
    jne .vis_next
    lea rsi,[rax+8]
    lea rdi,[k_vis_patch_name]
    mov ecx,16
    repe cmpsb
    je .vis_found
.vis_next:
    add r13,tensor_size
    inc r12
    jmp .vis_find
.vis_found:
    mov rax,[r13+tensor.offset]
    mov [vis_patch_off],rax
    cmp byte [vram_blob],0
    je .vis_found_ram
    cmp qword [vis_reg_base],0
    jne .vis_have_region
    mov rdi,[data_bytes]
    xor esi,esi
    call alloc_checked
    mov [vis_reg_base],rax
    mov r12,rax
    mov r13,[data_base]
    mov r14,[data_bytes]
.vis_slp:
    mov r15d,16<<20
    cmp r14,r15
    cmovb r15,r14
    mov rdi,[stage]
    mov rsi,r13
    mov rdx,r15
    call stream_to_gpu
    mov rdi,r12
    mov rsi,[stage]
    mov rdx,r15
    call gpu_dma_copy
    add r12,r15
    add r13,r15
    sub r14,r15
    jnz .vis_slp
.vis_have_region:
    mov rax,[vis_reg_base]
    add rax,[vis_patch_off]
    mov [vis_w_va],rax
    jmp .vis_allocxy
.vis_found_ram:
    mov r14,[r13+tensor.offset]
    add r14,[data_base]
    mov r15,[r13+tensor.bytes]
    mov rdi,r15
    xor esi,esi
    call alloc_checked
    mov [vis_w_va],rax
    mov r12,rax
    cmp byte [blob_mode],0
    jne .vis_upblob_init
    mov r13,r14
    jmp .vis_upr14
.vis_upblob_init:
    mov rax,r13
    sub rax,[blob_win]
    mov r13,rax
.vis_upr14:
    mov r14,r15
.vis_uplp:
    mov r15d,16<<20
    cmp r14,r15
    cmovb r15,r14
    cmp byte [blob_mode],0
    jne .vis_uprd
    mov rdi,[stage]
    mov rsi,r13
    mov rdx,r15
    call stream_to_gpu
    jmp .vis_updma
.vis_uprd:
    mov edi,3
    mov rsi,r13
    mov rdx,[stage]
    mov rcx,r15
    call bm_blob_read
.vis_updma:
    mov rdi,r12
    mov rsi,[stage]
    mov rdx,r15
    call gpu_dma_copy
    add r12,r15
    add r13,r15
    sub r14,r15
    jnz .vis_uplp
.vis_allocxy:
    mov rdi,1024*1024*4
    mov esi,2|8|16
    call alloc_checked
    mov [vis_x_va],rax
    mov rdi,1024*1152*4
    mov esi,2|8|16
    call alloc_checked
    mov [vis_y_va],rax
    mov rbx,[vis_x_va]
    xor r8d,r8d
.vp_prow:
    xor ecx,ecx
.vp_pk:
    mov edx,ecx
    shr edx,8
    mov eax,ecx
    shr eax,4
    and eax,15
    mov r9d,r8d
    shr r9d,5
    shl r9d,4
    add eax,r9d
    mov r9d,ecx
    and r9d,15
    mov esi,r8d
    and esi,31
    shl esi,4
    add esi,r9d
    cmp byte [g_ppm_ready],0
    jne .vp_buf
    imul edx,edx,85
    lea eax,[rax+rax]
    add edx,eax
    add edx,esi
    and edx,255
    jmp .vp_val
.vp_buf:
    shl eax,9
    add eax,esi
    lea eax,[rax+rax*2]
    add eax,edx
    mov edx,[g_ppm_data]
    movzx edx,byte [rdx+rax]
.vp_val:
    cvtsi2ss xmm0,edx
    mulss xmm0,[k_vis_patch_scale]
    subss xmm0,[k_vis_one]
    movss [rbx],xmm0
    add rbx,4
    inc ecx
    cmp ecx,768
    jb .vp_pk
    add rbx,1024
    inc r8d
    cmp r8d,1024
    jb .vp_prow
    sfence
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,6
    rep stosq
    mov rax,[vis_w_va]
    mov [args+0x00],rax
    mov rax,[vis_x_va]
    mov [args+0x08],rax
    mov rax,[vis_y_va]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],1024
    mov dword [args+0x20],1088
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],64
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_1w
    mov esi,288
    call launch_ex
    call flush_graph
    mov al,'V'
    call bm_emit_ser
    mov al,'P'
    call bm_emit_ser
    mov rbx,[vis_y_va]
    xor ecx,ecx
.vis_dlp:
    cmp ecx,8
    jae .vis_ddone
    mov eax,[rbx+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_dlp
.vis_ddone:
    mov al,10
    call bm_emit_ser
    cmp byte [vram_blob],0
    je .vis_restore
    ; ---- P3-2b layer0 front: bias+pos, LN1, QKV+bias (dumps L/Q) ----
    mov rdi,1024*1152*4
    xor esi,esi
    call alloc_checked
    mov [vis_xb],rax
    mov rdi,1024*2048*4
    xor esi,esi
    call alloc_checked
    mov [vis_lnb],rax
    mov rdi,32768
    mov esi,2|8|16
    call alloc_checked
    mov [vis_zero],rax
    cld
    mov rdi,[vis_zero]
    xor eax,eax
    mov ecx,4096
    rep stosq
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,1024*1152*4
    xor esi,esi
    call alloc_checked
    mov [vis_qb],rax
    mov rdi,1024*1152*4
    xor esi,esi
    call alloc_checked
    mov [vis_kb],rax
    mov rdi,1024*1152*4
    xor esi,esi
    call alloc_checked
    mov [vis_vb],rax
    mov rdi,[vis_xb]
    mov rsi,[vis_y_va]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vis_patch_bias]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vis_pos_emb]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_qh],0
    jne .hoisted_done
    cld
    mov rdi,16*1024*96*4
    xor esi,esi
    call alloc_checked
    mov [vis_qh],rax
    mov rdi,16*1024*96*4
    xor esi,esi
    call alloc_checked
    mov [vis_kh],rax
    mov rdi,16*1024*96*4
    xor esi,esi
    call alloc_checked
    mov [vis_vt],rax
    mov rdi,16*1024*96*4
    xor esi,esi
    call alloc_checked
    mov [vis_attnp],rax
    mov rdi,1024*1024*4
    xor esi,esi
    call alloc_checked
    mov [vis_scores],rax
    mov rdi,1024*2048*4
    xor esi,esi
    call alloc_checked
    mov [vis_attnpad],rax
    mov rdi,1024*2048*4
    mov esi,2|8|16
    call alloc_checked
    mov [vis_sys],rax
    mov rdi,1024*4304*4
    xor esi,esi
    call alloc_checked
    mov [vis_fc1t],rax
    mov rdi,1024*5120*4
    xor esi,esi
    call alloc_checked
    mov [vis_fc1b],rax
    mov rdi,1024*1152*4
    xor esi,esi
    call alloc_checked
    mov [vis_tap0],rax
    mov rdi,1024*1152*4
    xor esi,esi
    call alloc_checked
    mov [vis_tap1],rax
    mov rdi,1024*1152*4
    xor esi,esi
    call alloc_checked
    mov [vis_tap2],rax
    mov rdi,256*2048*4
    xor esi,esi
    call alloc_checked
    mov [vis_imgfeat],rax
    mov rdi,256*2048*4
    xor esi,esi
    call alloc_checked
    mov [vis_dsout0],rax
    mov rdi,256*2048*4
    xor esi,esi
    call alloc_checked
    mov [vis_dsout1],rax
    mov rdi,256*2048*4
    xor esi,esi
    call alloc_checked
    mov [vis_dsout2],rax
.hoisted_done:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl0_ln1w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl0_ln1b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL0:
    cmp ecx,8
    jae .vis_ldoneL0
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL0
.vis_ldoneL0:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL0:
    cmp ecx,8
    jae .vis_l2doneL0
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL0
.vis_l2doneL0:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL0:
    cmp ecx,8
    jae .vis_l3doneL0
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL0
.vis_l3doneL0:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl0_qw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl0_qb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl0_kw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl0_kb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK1_lp:
    cmp ecx,8
    jae .dbgK1_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK1_lp
.dbgK1_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl0_vw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl0_vb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV1_lp:
    cmp ecx,8
    jae .dbgV1_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV1_lp
.dbgV1_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL0:
    cmp ecx,8
    jae .vis_qddoneL0
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL0
.vis_qddoneL0:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL0_q_h:
    xor r9d,r9d
.attL0_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL0_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL0_q_d
    inc r9d
    cmp r9d,1024
    jb .attL0_q_t
    inc r8d
    cmp r8d,16
    jb .attL0_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq1_lp:
    cmp ecx,8
    jae .dbgq1_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq1_lp
.dbgq1_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL0_k_h:
    xor r9d,r9d
.attL0_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL0_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL0_k_d
    inc r9d
    cmp r9d,1024
    jb .attL0_k_t
    inc r8d
    cmp r8d,16
    jb .attL0_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk1_lp:
    cmp ecx,8
    jae .dbgk1_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk1_lp
.dbgk1_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL0_v_h:
    xor r9d,r9d
.attL0_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL0_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL0_v_d
    inc r9d
    cmp r9d,1024
    jb .attL0_v_t
    inc r8d
    cmp r8d,16
    jb .attL0_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu1_lp:
    cmp ecx,8
    jae .dbgu1_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu1_lp
.dbgu1_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL0_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi1_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi1_lp:
    cmp ecx,8
    jae .dbgi1_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi1_lp
.dbgi1_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj1_lp:
    cmp ecx,8
    jae .dbgj1_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj1_lp
.dbgj1_dn:
    mov al,10
    call bm_emit_ser
.dbgi1_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip1
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip1:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL0_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL0_slp:
    cmp ecx,8
    jae .attL0_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL0_slp
.attL0_sdone:
    mov al,10
    call bm_emit_ser
.attL0_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs1_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs1_lp:
    cmp ecx,8
    jae .dbgs1_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs1_lp
.dbgs1_dn:
    mov al,10
    call bm_emit_ser
.dbgs1_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL0_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL0_alp:
    cmp ecx,8
    jae .attL0_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL0_alp
.attL0_adone:
    mov al,10
    call bm_emit_ser
.attL0_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL0_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL0_c_h:
    xor r9d,r9d
.attL0_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL0_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL0_c_d
    inc r9d
    cmp r9d,1024
    jb .attL0_c_t
    inc r8d
    cmp r8d,16
    jb .attL0_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL0_tlp:
    cmp ecx,8
    jae .attL0_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL0_tlp
.attL0_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl0_outw]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl0_outb]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL0_rlp:
    cmp ecx,8
    jae .attL0_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL0_rlp
.attL0_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl0_ln2w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl0_ln2b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL0_nlp:
    cmp ecx,8
    jae .bhL0_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL0_nlp
.bhL0_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl0_fc1w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL0_flp:
    cmp ecx,8
    jae .bhL0_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL0_flp
.bhL0_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL0_zlp:
    cmp ecx,8
    jae .bhL0_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL0_zlp
.bhL0_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl0_fc1b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL0_dlp:
    cmp ecx,8
    jae .bhL0_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL0_dlp
.bhL0_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL0_glp:
    cmp ecx,8
    jae .bhL0_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL0_glp
.bhL0_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL0_plp:
    cmp ecx,8
    jae .bhL0_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL0_plp
.bhL0_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl0_fc2w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL0_elp:
    cmp ecx,8
    jae .bhL0_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL0_elp
.bhL0_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL0_wlp:
    cmp ecx,8
    jae .bhL0_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL0_wlp
.bhL0_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl0_fc2b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL0_clp:
    cmp ecx,8
    jae .bhL0_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL0_clp
.bhL0_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL0_blp:
    cmp ecx,8
    jae .bhL0_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL0_blp
.bhL0_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 0 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl1_ln1w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl1_ln1b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL1:
    cmp ecx,8
    jae .vis_ldoneL1
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL1
.vis_ldoneL1:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL1:
    cmp ecx,8
    jae .vis_l2doneL1
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL1
.vis_l2doneL1:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL1:
    cmp ecx,8
    jae .vis_l3doneL1
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL1
.vis_l3doneL1:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl1_qw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl1_qb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl1_kw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl1_kb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK2_lp:
    cmp ecx,8
    jae .dbgK2_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK2_lp
.dbgK2_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl1_vw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl1_vb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV2_lp:
    cmp ecx,8
    jae .dbgV2_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV2_lp
.dbgV2_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL1:
    cmp ecx,8
    jae .vis_qddoneL1
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL1
.vis_qddoneL1:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL1_q_h:
    xor r9d,r9d
.attL1_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL1_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL1_q_d
    inc r9d
    cmp r9d,1024
    jb .attL1_q_t
    inc r8d
    cmp r8d,16
    jb .attL1_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq2_lp:
    cmp ecx,8
    jae .dbgq2_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq2_lp
.dbgq2_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL1_k_h:
    xor r9d,r9d
.attL1_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL1_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL1_k_d
    inc r9d
    cmp r9d,1024
    jb .attL1_k_t
    inc r8d
    cmp r8d,16
    jb .attL1_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk2_lp:
    cmp ecx,8
    jae .dbgk2_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk2_lp
.dbgk2_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL1_v_h:
    xor r9d,r9d
.attL1_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL1_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL1_v_d
    inc r9d
    cmp r9d,1024
    jb .attL1_v_t
    inc r8d
    cmp r8d,16
    jb .attL1_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu2_lp:
    cmp ecx,8
    jae .dbgu2_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu2_lp
.dbgu2_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL1_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi2_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi2_lp:
    cmp ecx,8
    jae .dbgi2_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi2_lp
.dbgi2_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj2_lp:
    cmp ecx,8
    jae .dbgj2_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj2_lp
.dbgj2_dn:
    mov al,10
    call bm_emit_ser
.dbgi2_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip2
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip2:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL1_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL1_slp:
    cmp ecx,8
    jae .attL1_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL1_slp
.attL1_sdone:
    mov al,10
    call bm_emit_ser
.attL1_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs2_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs2_lp:
    cmp ecx,8
    jae .dbgs2_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs2_lp
.dbgs2_dn:
    mov al,10
    call bm_emit_ser
.dbgs2_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL1_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL1_alp:
    cmp ecx,8
    jae .attL1_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL1_alp
.attL1_adone:
    mov al,10
    call bm_emit_ser
.attL1_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL1_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL1_c_h:
    xor r9d,r9d
.attL1_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL1_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL1_c_d
    inc r9d
    cmp r9d,1024
    jb .attL1_c_t
    inc r8d
    cmp r8d,16
    jb .attL1_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL1_tlp:
    cmp ecx,8
    jae .attL1_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL1_tlp
.attL1_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl1_outw]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl1_outb]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL1_rlp:
    cmp ecx,8
    jae .attL1_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL1_rlp
.attL1_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl1_ln2w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl1_ln2b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL1_nlp:
    cmp ecx,8
    jae .bhL1_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL1_nlp
.bhL1_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl1_fc1w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL1_flp:
    cmp ecx,8
    jae .bhL1_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL1_flp
.bhL1_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL1_zlp:
    cmp ecx,8
    jae .bhL1_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL1_zlp
.bhL1_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl1_fc1b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL1_dlp:
    cmp ecx,8
    jae .bhL1_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL1_dlp
.bhL1_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL1_glp:
    cmp ecx,8
    jae .bhL1_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL1_glp
.bhL1_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL1_plp:
    cmp ecx,8
    jae .bhL1_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL1_plp
.bhL1_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl1_fc2w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL1_elp:
    cmp ecx,8
    jae .bhL1_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL1_elp
.bhL1_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL1_wlp:
    cmp ecx,8
    jae .bhL1_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL1_wlp
.bhL1_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl1_fc2b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL1_clp:
    cmp ecx,8
    jae .bhL1_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL1_clp
.bhL1_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL1_blp:
    cmp ecx,8
    jae .bhL1_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL1_blp
.bhL1_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 1 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl2_ln1w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl2_ln1b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL2:
    cmp ecx,8
    jae .vis_ldoneL2
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL2
.vis_ldoneL2:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL2:
    cmp ecx,8
    jae .vis_l2doneL2
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL2
.vis_l2doneL2:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL2:
    cmp ecx,8
    jae .vis_l3doneL2
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL2
.vis_l3doneL2:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl2_qw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl2_qb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl2_kw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl2_kb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK3_lp:
    cmp ecx,8
    jae .dbgK3_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK3_lp
.dbgK3_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl2_vw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl2_vb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV3_lp:
    cmp ecx,8
    jae .dbgV3_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV3_lp
.dbgV3_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL2:
    cmp ecx,8
    jae .vis_qddoneL2
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL2
.vis_qddoneL2:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL2_q_h:
    xor r9d,r9d
.attL2_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL2_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL2_q_d
    inc r9d
    cmp r9d,1024
    jb .attL2_q_t
    inc r8d
    cmp r8d,16
    jb .attL2_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq3_lp:
    cmp ecx,8
    jae .dbgq3_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq3_lp
.dbgq3_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL2_k_h:
    xor r9d,r9d
.attL2_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL2_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL2_k_d
    inc r9d
    cmp r9d,1024
    jb .attL2_k_t
    inc r8d
    cmp r8d,16
    jb .attL2_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk3_lp:
    cmp ecx,8
    jae .dbgk3_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk3_lp
.dbgk3_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL2_v_h:
    xor r9d,r9d
.attL2_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL2_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL2_v_d
    inc r9d
    cmp r9d,1024
    jb .attL2_v_t
    inc r8d
    cmp r8d,16
    jb .attL2_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu3_lp:
    cmp ecx,8
    jae .dbgu3_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu3_lp
.dbgu3_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL2_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi3_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi3_lp:
    cmp ecx,8
    jae .dbgi3_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi3_lp
.dbgi3_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj3_lp:
    cmp ecx,8
    jae .dbgj3_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj3_lp
.dbgj3_dn:
    mov al,10
    call bm_emit_ser
.dbgi3_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip3
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip3:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL2_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL2_slp:
    cmp ecx,8
    jae .attL2_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL2_slp
.attL2_sdone:
    mov al,10
    call bm_emit_ser
.attL2_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs3_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs3_lp:
    cmp ecx,8
    jae .dbgs3_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs3_lp
.dbgs3_dn:
    mov al,10
    call bm_emit_ser
.dbgs3_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL2_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL2_alp:
    cmp ecx,8
    jae .attL2_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL2_alp
.attL2_adone:
    mov al,10
    call bm_emit_ser
.attL2_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL2_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL2_c_h:
    xor r9d,r9d
.attL2_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL2_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL2_c_d
    inc r9d
    cmp r9d,1024
    jb .attL2_c_t
    inc r8d
    cmp r8d,16
    jb .attL2_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL2_tlp:
    cmp ecx,8
    jae .attL2_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL2_tlp
.attL2_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl2_outw]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl2_outb]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL2_rlp:
    cmp ecx,8
    jae .attL2_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL2_rlp
.attL2_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl2_ln2w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl2_ln2b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL2_nlp:
    cmp ecx,8
    jae .bhL2_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL2_nlp
.bhL2_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl2_fc1w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL2_flp:
    cmp ecx,8
    jae .bhL2_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL2_flp
.bhL2_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL2_zlp:
    cmp ecx,8
    jae .bhL2_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL2_zlp
.bhL2_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl2_fc1b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL2_dlp:
    cmp ecx,8
    jae .bhL2_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL2_dlp
.bhL2_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL2_glp:
    cmp ecx,8
    jae .bhL2_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL2_glp
.bhL2_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL2_plp:
    cmp ecx,8
    jae .bhL2_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL2_plp
.bhL2_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl2_fc2w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL2_elp:
    cmp ecx,8
    jae .bhL2_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL2_elp
.bhL2_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL2_wlp:
    cmp ecx,8
    jae .bhL2_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL2_wlp
.bhL2_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl2_fc2b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL2_clp:
    cmp ecx,8
    jae .bhL2_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL2_clp
.bhL2_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL2_blp:
    cmp ecx,8
    jae .bhL2_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL2_blp
.bhL2_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 2 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl3_ln1w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl3_ln1b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL3:
    cmp ecx,8
    jae .vis_ldoneL3
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL3
.vis_ldoneL3:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL3:
    cmp ecx,8
    jae .vis_l2doneL3
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL3
.vis_l2doneL3:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL3:
    cmp ecx,8
    jae .vis_l3doneL3
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL3
.vis_l3doneL3:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl3_qw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl3_qb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl3_kw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl3_kb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK4_lp:
    cmp ecx,8
    jae .dbgK4_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK4_lp
.dbgK4_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl3_vw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl3_vb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV4_lp:
    cmp ecx,8
    jae .dbgV4_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV4_lp
.dbgV4_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL3:
    cmp ecx,8
    jae .vis_qddoneL3
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL3
.vis_qddoneL3:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL3_q_h:
    xor r9d,r9d
.attL3_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL3_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL3_q_d
    inc r9d
    cmp r9d,1024
    jb .attL3_q_t
    inc r8d
    cmp r8d,16
    jb .attL3_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq4_lp:
    cmp ecx,8
    jae .dbgq4_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq4_lp
.dbgq4_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL3_k_h:
    xor r9d,r9d
.attL3_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL3_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL3_k_d
    inc r9d
    cmp r9d,1024
    jb .attL3_k_t
    inc r8d
    cmp r8d,16
    jb .attL3_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk4_lp:
    cmp ecx,8
    jae .dbgk4_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk4_lp
.dbgk4_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL3_v_h:
    xor r9d,r9d
.attL3_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL3_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL3_v_d
    inc r9d
    cmp r9d,1024
    jb .attL3_v_t
    inc r8d
    cmp r8d,16
    jb .attL3_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu4_lp:
    cmp ecx,8
    jae .dbgu4_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu4_lp
.dbgu4_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL3_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi4_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi4_lp:
    cmp ecx,8
    jae .dbgi4_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi4_lp
.dbgi4_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj4_lp:
    cmp ecx,8
    jae .dbgj4_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj4_lp
.dbgj4_dn:
    mov al,10
    call bm_emit_ser
.dbgi4_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip4
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip4:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL3_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL3_slp:
    cmp ecx,8
    jae .attL3_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL3_slp
.attL3_sdone:
    mov al,10
    call bm_emit_ser
.attL3_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs4_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs4_lp:
    cmp ecx,8
    jae .dbgs4_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs4_lp
.dbgs4_dn:
    mov al,10
    call bm_emit_ser
.dbgs4_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL3_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL3_alp:
    cmp ecx,8
    jae .attL3_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL3_alp
.attL3_adone:
    mov al,10
    call bm_emit_ser
.attL3_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL3_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL3_c_h:
    xor r9d,r9d
.attL3_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL3_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL3_c_d
    inc r9d
    cmp r9d,1024
    jb .attL3_c_t
    inc r8d
    cmp r8d,16
    jb .attL3_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL3_tlp:
    cmp ecx,8
    jae .attL3_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL3_tlp
.attL3_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl3_outw]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl3_outb]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL3_rlp:
    cmp ecx,8
    jae .attL3_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL3_rlp
.attL3_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl3_ln2w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl3_ln2b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL3_nlp:
    cmp ecx,8
    jae .bhL3_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL3_nlp
.bhL3_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl3_fc1w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL3_flp:
    cmp ecx,8
    jae .bhL3_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL3_flp
.bhL3_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL3_zlp:
    cmp ecx,8
    jae .bhL3_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL3_zlp
.bhL3_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl3_fc1b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL3_dlp:
    cmp ecx,8
    jae .bhL3_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL3_dlp
.bhL3_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL3_glp:
    cmp ecx,8
    jae .bhL3_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL3_glp
.bhL3_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL3_plp:
    cmp ecx,8
    jae .bhL3_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL3_plp
.bhL3_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl3_fc2w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL3_elp:
    cmp ecx,8
    jae .bhL3_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL3_elp
.bhL3_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL3_wlp:
    cmp ecx,8
    jae .bhL3_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL3_wlp
.bhL3_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl3_fc2b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL3_clp:
    cmp ecx,8
    jae .bhL3_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL3_clp
.bhL3_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL3_blp:
    cmp ecx,8
    jae .bhL3_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL3_blp
.bhL3_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 3 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl4_ln1w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl4_ln1b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL4:
    cmp ecx,8
    jae .vis_ldoneL4
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL4
.vis_ldoneL4:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL4:
    cmp ecx,8
    jae .vis_l2doneL4
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL4
.vis_l2doneL4:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL4:
    cmp ecx,8
    jae .vis_l3doneL4
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL4
.vis_l3doneL4:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl4_qw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl4_qb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl4_kw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl4_kb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK5_lp:
    cmp ecx,8
    jae .dbgK5_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK5_lp
.dbgK5_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl4_vw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl4_vb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV5_lp:
    cmp ecx,8
    jae .dbgV5_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV5_lp
.dbgV5_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL4:
    cmp ecx,8
    jae .vis_qddoneL4
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL4
.vis_qddoneL4:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL4_q_h:
    xor r9d,r9d
.attL4_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL4_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL4_q_d
    inc r9d
    cmp r9d,1024
    jb .attL4_q_t
    inc r8d
    cmp r8d,16
    jb .attL4_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq5_lp:
    cmp ecx,8
    jae .dbgq5_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq5_lp
.dbgq5_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL4_k_h:
    xor r9d,r9d
.attL4_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL4_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL4_k_d
    inc r9d
    cmp r9d,1024
    jb .attL4_k_t
    inc r8d
    cmp r8d,16
    jb .attL4_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk5_lp:
    cmp ecx,8
    jae .dbgk5_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk5_lp
.dbgk5_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL4_v_h:
    xor r9d,r9d
.attL4_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL4_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL4_v_d
    inc r9d
    cmp r9d,1024
    jb .attL4_v_t
    inc r8d
    cmp r8d,16
    jb .attL4_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu5_lp:
    cmp ecx,8
    jae .dbgu5_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu5_lp
.dbgu5_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL4_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi5_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi5_lp:
    cmp ecx,8
    jae .dbgi5_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi5_lp
.dbgi5_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj5_lp:
    cmp ecx,8
    jae .dbgj5_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj5_lp
.dbgj5_dn:
    mov al,10
    call bm_emit_ser
.dbgi5_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip5
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip5:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL4_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL4_slp:
    cmp ecx,8
    jae .attL4_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL4_slp
.attL4_sdone:
    mov al,10
    call bm_emit_ser
.attL4_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs5_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs5_lp:
    cmp ecx,8
    jae .dbgs5_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs5_lp
.dbgs5_dn:
    mov al,10
    call bm_emit_ser
.dbgs5_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL4_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL4_alp:
    cmp ecx,8
    jae .attL4_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL4_alp
.attL4_adone:
    mov al,10
    call bm_emit_ser
.attL4_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL4_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL4_c_h:
    xor r9d,r9d
.attL4_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL4_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL4_c_d
    inc r9d
    cmp r9d,1024
    jb .attL4_c_t
    inc r8d
    cmp r8d,16
    jb .attL4_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL4_tlp:
    cmp ecx,8
    jae .attL4_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL4_tlp
.attL4_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl4_outw]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl4_outb]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL4_rlp:
    cmp ecx,8
    jae .attL4_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL4_rlp
.attL4_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl4_ln2w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl4_ln2b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL4_nlp:
    cmp ecx,8
    jae .bhL4_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL4_nlp
.bhL4_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl4_fc1w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL4_flp:
    cmp ecx,8
    jae .bhL4_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL4_flp
.bhL4_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL4_zlp:
    cmp ecx,8
    jae .bhL4_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL4_zlp
.bhL4_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl4_fc1b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL4_dlp:
    cmp ecx,8
    jae .bhL4_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL4_dlp
.bhL4_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL4_glp:
    cmp ecx,8
    jae .bhL4_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL4_glp
.bhL4_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL4_plp:
    cmp ecx,8
    jae .bhL4_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL4_plp
.bhL4_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl4_fc2w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL4_elp:
    cmp ecx,8
    jae .bhL4_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL4_elp
.bhL4_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL4_wlp:
    cmp ecx,8
    jae .bhL4_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL4_wlp
.bhL4_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl4_fc2b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL4_clp:
    cmp ecx,8
    jae .bhL4_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL4_clp
.bhL4_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL4_blp:
    cmp ecx,8
    jae .bhL4_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL4_blp
.bhL4_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 4 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl5_ln1w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl5_ln1b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL5:
    cmp ecx,8
    jae .vis_ldoneL5
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL5
.vis_ldoneL5:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL5:
    cmp ecx,8
    jae .vis_l2doneL5
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL5
.vis_l2doneL5:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL5:
    cmp ecx,8
    jae .vis_l3doneL5
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL5
.vis_l3doneL5:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl5_qw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl5_qb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl5_kw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl5_kb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK6_lp:
    cmp ecx,8
    jae .dbgK6_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK6_lp
.dbgK6_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl5_vw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl5_vb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV6_lp:
    cmp ecx,8
    jae .dbgV6_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV6_lp
.dbgV6_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL5:
    cmp ecx,8
    jae .vis_qddoneL5
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL5
.vis_qddoneL5:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL5_q_h:
    xor r9d,r9d
.attL5_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL5_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL5_q_d
    inc r9d
    cmp r9d,1024
    jb .attL5_q_t
    inc r8d
    cmp r8d,16
    jb .attL5_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq6_lp:
    cmp ecx,8
    jae .dbgq6_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq6_lp
.dbgq6_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL5_k_h:
    xor r9d,r9d
.attL5_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL5_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL5_k_d
    inc r9d
    cmp r9d,1024
    jb .attL5_k_t
    inc r8d
    cmp r8d,16
    jb .attL5_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk6_lp:
    cmp ecx,8
    jae .dbgk6_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk6_lp
.dbgk6_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL5_v_h:
    xor r9d,r9d
.attL5_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL5_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL5_v_d
    inc r9d
    cmp r9d,1024
    jb .attL5_v_t
    inc r8d
    cmp r8d,16
    jb .attL5_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu6_lp:
    cmp ecx,8
    jae .dbgu6_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu6_lp
.dbgu6_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL5_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi6_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi6_lp:
    cmp ecx,8
    jae .dbgi6_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi6_lp
.dbgi6_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj6_lp:
    cmp ecx,8
    jae .dbgj6_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj6_lp
.dbgj6_dn:
    mov al,10
    call bm_emit_ser
.dbgi6_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip6
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip6:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL5_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL5_slp:
    cmp ecx,8
    jae .attL5_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL5_slp
.attL5_sdone:
    mov al,10
    call bm_emit_ser
.attL5_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs6_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs6_lp:
    cmp ecx,8
    jae .dbgs6_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs6_lp
.dbgs6_dn:
    mov al,10
    call bm_emit_ser
.dbgs6_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL5_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL5_alp:
    cmp ecx,8
    jae .attL5_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL5_alp
.attL5_adone:
    mov al,10
    call bm_emit_ser
.attL5_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL5_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL5_c_h:
    xor r9d,r9d
.attL5_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL5_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL5_c_d
    inc r9d
    cmp r9d,1024
    jb .attL5_c_t
    inc r8d
    cmp r8d,16
    jb .attL5_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL5_tlp:
    cmp ecx,8
    jae .attL5_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL5_tlp
.attL5_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl5_outw]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl5_outb]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL5_rlp:
    cmp ecx,8
    jae .attL5_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL5_rlp
.attL5_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl5_ln2w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl5_ln2b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL5_nlp:
    cmp ecx,8
    jae .bhL5_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL5_nlp
.bhL5_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl5_fc1w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL5_flp:
    cmp ecx,8
    jae .bhL5_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL5_flp
.bhL5_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL5_zlp:
    cmp ecx,8
    jae .bhL5_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL5_zlp
.bhL5_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl5_fc1b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL5_dlp:
    cmp ecx,8
    jae .bhL5_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL5_dlp
.bhL5_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL5_glp:
    cmp ecx,8
    jae .bhL5_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL5_glp
.bhL5_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL5_plp:
    cmp ecx,8
    jae .bhL5_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL5_plp
.bhL5_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl5_fc2w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL5_elp:
    cmp ecx,8
    jae .bhL5_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL5_elp
.bhL5_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL5_wlp:
    cmp ecx,8
    jae .bhL5_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL5_wlp
.bhL5_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl5_fc2b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL5_clp:
    cmp ecx,8
    jae .bhL5_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL5_clp
.bhL5_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL5_blp:
    cmp ecx,8
    jae .bhL5_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL5_blp
.bhL5_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 5 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl6_ln1w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl6_ln1b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL6:
    cmp ecx,8
    jae .vis_ldoneL6
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL6
.vis_ldoneL6:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL6:
    cmp ecx,8
    jae .vis_l2doneL6
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL6
.vis_l2doneL6:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL6:
    cmp ecx,8
    jae .vis_l3doneL6
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL6
.vis_l3doneL6:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl6_qw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl6_qb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl6_kw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl6_kb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK7_lp:
    cmp ecx,8
    jae .dbgK7_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK7_lp
.dbgK7_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl6_vw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl6_vb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV7_lp:
    cmp ecx,8
    jae .dbgV7_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV7_lp
.dbgV7_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL6:
    cmp ecx,8
    jae .vis_qddoneL6
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL6
.vis_qddoneL6:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL6_q_h:
    xor r9d,r9d
.attL6_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL6_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL6_q_d
    inc r9d
    cmp r9d,1024
    jb .attL6_q_t
    inc r8d
    cmp r8d,16
    jb .attL6_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq7_lp:
    cmp ecx,8
    jae .dbgq7_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq7_lp
.dbgq7_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL6_k_h:
    xor r9d,r9d
.attL6_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL6_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL6_k_d
    inc r9d
    cmp r9d,1024
    jb .attL6_k_t
    inc r8d
    cmp r8d,16
    jb .attL6_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk7_lp:
    cmp ecx,8
    jae .dbgk7_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk7_lp
.dbgk7_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL6_v_h:
    xor r9d,r9d
.attL6_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL6_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL6_v_d
    inc r9d
    cmp r9d,1024
    jb .attL6_v_t
    inc r8d
    cmp r8d,16
    jb .attL6_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu7_lp:
    cmp ecx,8
    jae .dbgu7_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu7_lp
.dbgu7_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL6_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi7_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi7_lp:
    cmp ecx,8
    jae .dbgi7_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi7_lp
.dbgi7_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj7_lp:
    cmp ecx,8
    jae .dbgj7_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj7_lp
.dbgj7_dn:
    mov al,10
    call bm_emit_ser
.dbgi7_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip7
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip7:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL6_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL6_slp:
    cmp ecx,8
    jae .attL6_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL6_slp
.attL6_sdone:
    mov al,10
    call bm_emit_ser
.attL6_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs7_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs7_lp:
    cmp ecx,8
    jae .dbgs7_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs7_lp
.dbgs7_dn:
    mov al,10
    call bm_emit_ser
.dbgs7_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL6_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL6_alp:
    cmp ecx,8
    jae .attL6_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL6_alp
.attL6_adone:
    mov al,10
    call bm_emit_ser
.attL6_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL6_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL6_c_h:
    xor r9d,r9d
.attL6_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL6_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL6_c_d
    inc r9d
    cmp r9d,1024
    jb .attL6_c_t
    inc r8d
    cmp r8d,16
    jb .attL6_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL6_tlp:
    cmp ecx,8
    jae .attL6_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL6_tlp
.attL6_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl6_outw]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl6_outb]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL6_rlp:
    cmp ecx,8
    jae .attL6_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL6_rlp
.attL6_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl6_ln2w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl6_ln2b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL6_nlp:
    cmp ecx,8
    jae .bhL6_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL6_nlp
.bhL6_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl6_fc1w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL6_flp:
    cmp ecx,8
    jae .bhL6_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL6_flp
.bhL6_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL6_zlp:
    cmp ecx,8
    jae .bhL6_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL6_zlp
.bhL6_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl6_fc1b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL6_dlp:
    cmp ecx,8
    jae .bhL6_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL6_dlp
.bhL6_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL6_glp:
    cmp ecx,8
    jae .bhL6_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL6_glp
.bhL6_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL6_plp:
    cmp ecx,8
    jae .bhL6_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL6_plp
.bhL6_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl6_fc2w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL6_elp:
    cmp ecx,8
    jae .bhL6_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL6_elp
.bhL6_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL6_wlp:
    cmp ecx,8
    jae .bhL6_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL6_wlp
.bhL6_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl6_fc2b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL6_clp:
    cmp ecx,8
    jae .bhL6_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL6_clp
.bhL6_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL6_blp:
    cmp ecx,8
    jae .bhL6_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL6_blp
.bhL6_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 6 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl7_ln1w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl7_ln1b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL7:
    cmp ecx,8
    jae .vis_ldoneL7
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL7
.vis_ldoneL7:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL7:
    cmp ecx,8
    jae .vis_l2doneL7
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL7
.vis_l2doneL7:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL7:
    cmp ecx,8
    jae .vis_l3doneL7
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL7
.vis_l3doneL7:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl7_qw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl7_qb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl7_kw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl7_kb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK8_lp:
    cmp ecx,8
    jae .dbgK8_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK8_lp
.dbgK8_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl7_vw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl7_vb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV8_lp:
    cmp ecx,8
    jae .dbgV8_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV8_lp
.dbgV8_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL7:
    cmp ecx,8
    jae .vis_qddoneL7
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL7
.vis_qddoneL7:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL7_q_h:
    xor r9d,r9d
.attL7_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL7_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL7_q_d
    inc r9d
    cmp r9d,1024
    jb .attL7_q_t
    inc r8d
    cmp r8d,16
    jb .attL7_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq8_lp:
    cmp ecx,8
    jae .dbgq8_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq8_lp
.dbgq8_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL7_k_h:
    xor r9d,r9d
.attL7_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL7_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL7_k_d
    inc r9d
    cmp r9d,1024
    jb .attL7_k_t
    inc r8d
    cmp r8d,16
    jb .attL7_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk8_lp:
    cmp ecx,8
    jae .dbgk8_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk8_lp
.dbgk8_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL7_v_h:
    xor r9d,r9d
.attL7_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL7_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL7_v_d
    inc r9d
    cmp r9d,1024
    jb .attL7_v_t
    inc r8d
    cmp r8d,16
    jb .attL7_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu8_lp:
    cmp ecx,8
    jae .dbgu8_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu8_lp
.dbgu8_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL7_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi8_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi8_lp:
    cmp ecx,8
    jae .dbgi8_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi8_lp
.dbgi8_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj8_lp:
    cmp ecx,8
    jae .dbgj8_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj8_lp
.dbgj8_dn:
    mov al,10
    call bm_emit_ser
.dbgi8_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip8
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip8:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL7_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL7_slp:
    cmp ecx,8
    jae .attL7_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL7_slp
.attL7_sdone:
    mov al,10
    call bm_emit_ser
.attL7_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs8_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs8_lp:
    cmp ecx,8
    jae .dbgs8_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs8_lp
.dbgs8_dn:
    mov al,10
    call bm_emit_ser
.dbgs8_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL7_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL7_alp:
    cmp ecx,8
    jae .attL7_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL7_alp
.attL7_adone:
    mov al,10
    call bm_emit_ser
.attL7_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL7_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL7_c_h:
    xor r9d,r9d
.attL7_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL7_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL7_c_d
    inc r9d
    cmp r9d,1024
    jb .attL7_c_t
    inc r8d
    cmp r8d,16
    jb .attL7_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL7_tlp:
    cmp ecx,8
    jae .attL7_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL7_tlp
.attL7_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl7_outw]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl7_outb]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL7_rlp:
    cmp ecx,8
    jae .attL7_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL7_rlp
.attL7_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl7_ln2w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl7_ln2b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL7_nlp:
    cmp ecx,8
    jae .bhL7_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL7_nlp
.bhL7_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl7_fc1w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL7_flp:
    cmp ecx,8
    jae .bhL7_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL7_flp
.bhL7_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL7_zlp:
    cmp ecx,8
    jae .bhL7_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL7_zlp
.bhL7_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl7_fc1b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL7_dlp:
    cmp ecx,8
    jae .bhL7_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL7_dlp
.bhL7_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL7_glp:
    cmp ecx,8
    jae .bhL7_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL7_glp
.bhL7_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL7_plp:
    cmp ecx,8
    jae .bhL7_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL7_plp
.bhL7_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl7_fc2w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL7_elp:
    cmp ecx,8
    jae .bhL7_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL7_elp
.bhL7_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL7_wlp:
    cmp ecx,8
    jae .bhL7_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL7_wlp
.bhL7_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl7_fc2b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL7_clp:
    cmp ecx,8
    jae .bhL7_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL7_clp
.bhL7_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL7_blp:
    cmp ecx,8
    jae .bhL7_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL7_blp
.bhL7_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 7 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl8_ln1w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl8_ln1b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL8:
    cmp ecx,8
    jae .vis_ldoneL8
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL8
.vis_ldoneL8:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL8:
    cmp ecx,8
    jae .vis_l2doneL8
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL8
.vis_l2doneL8:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL8:
    cmp ecx,8
    jae .vis_l3doneL8
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL8
.vis_l3doneL8:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl8_qw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl8_qb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl8_kw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl8_kb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK9_lp:
    cmp ecx,8
    jae .dbgK9_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK9_lp
.dbgK9_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl8_vw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl8_vb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV9_lp:
    cmp ecx,8
    jae .dbgV9_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV9_lp
.dbgV9_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL8:
    cmp ecx,8
    jae .vis_qddoneL8
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL8
.vis_qddoneL8:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL8_q_h:
    xor r9d,r9d
.attL8_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL8_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL8_q_d
    inc r9d
    cmp r9d,1024
    jb .attL8_q_t
    inc r8d
    cmp r8d,16
    jb .attL8_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq9_lp:
    cmp ecx,8
    jae .dbgq9_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq9_lp
.dbgq9_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL8_k_h:
    xor r9d,r9d
.attL8_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL8_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL8_k_d
    inc r9d
    cmp r9d,1024
    jb .attL8_k_t
    inc r8d
    cmp r8d,16
    jb .attL8_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk9_lp:
    cmp ecx,8
    jae .dbgk9_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk9_lp
.dbgk9_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL8_v_h:
    xor r9d,r9d
.attL8_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL8_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL8_v_d
    inc r9d
    cmp r9d,1024
    jb .attL8_v_t
    inc r8d
    cmp r8d,16
    jb .attL8_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu9_lp:
    cmp ecx,8
    jae .dbgu9_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu9_lp
.dbgu9_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL8_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi9_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi9_lp:
    cmp ecx,8
    jae .dbgi9_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi9_lp
.dbgi9_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj9_lp:
    cmp ecx,8
    jae .dbgj9_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj9_lp
.dbgj9_dn:
    mov al,10
    call bm_emit_ser
.dbgi9_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip9
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip9:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL8_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL8_slp:
    cmp ecx,8
    jae .attL8_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL8_slp
.attL8_sdone:
    mov al,10
    call bm_emit_ser
.attL8_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs9_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs9_lp:
    cmp ecx,8
    jae .dbgs9_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs9_lp
.dbgs9_dn:
    mov al,10
    call bm_emit_ser
.dbgs9_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL8_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL8_alp:
    cmp ecx,8
    jae .attL8_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL8_alp
.attL8_adone:
    mov al,10
    call bm_emit_ser
.attL8_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL8_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL8_c_h:
    xor r9d,r9d
.attL8_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL8_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL8_c_d
    inc r9d
    cmp r9d,1024
    jb .attL8_c_t
    inc r8d
    cmp r8d,16
    jb .attL8_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL8_tlp:
    cmp ecx,8
    jae .attL8_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL8_tlp
.attL8_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl8_outw]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl8_outb]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL8_rlp:
    cmp ecx,8
    jae .attL8_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL8_rlp
.attL8_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl8_ln2w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl8_ln2b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL8_nlp:
    cmp ecx,8
    jae .bhL8_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL8_nlp
.bhL8_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl8_fc1w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL8_flp:
    cmp ecx,8
    jae .bhL8_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL8_flp
.bhL8_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL8_zlp:
    cmp ecx,8
    jae .bhL8_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL8_zlp
.bhL8_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl8_fc1b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL8_dlp:
    cmp ecx,8
    jae .bhL8_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL8_dlp
.bhL8_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL8_glp:
    cmp ecx,8
    jae .bhL8_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL8_glp
.bhL8_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL8_plp:
    cmp ecx,8
    jae .bhL8_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL8_plp
.bhL8_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl8_fc2w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL8_elp:
    cmp ecx,8
    jae .bhL8_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL8_elp
.bhL8_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL8_wlp:
    cmp ecx,8
    jae .bhL8_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL8_wlp
.bhL8_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl8_fc2b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL8_clp:
    cmp ecx,8
    jae .bhL8_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL8_clp
.bhL8_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL8_blp:
    cmp ecx,8
    jae .bhL8_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL8_blp
.bhL8_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 8 done ----
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'a'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.tap8_lp:
    cmp ecx,8
    jae .tap8_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .tap8_lp
.tap8_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[vis_tap0]
    mov rsi,[vis_xb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl9_ln1w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl9_ln1b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL9:
    cmp ecx,8
    jae .vis_ldoneL9
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL9
.vis_ldoneL9:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL9:
    cmp ecx,8
    jae .vis_l2doneL9
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL9
.vis_l2doneL9:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL9:
    cmp ecx,8
    jae .vis_l3doneL9
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL9
.vis_l3doneL9:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl9_qw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl9_qb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl9_kw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl9_kb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK10_lp:
    cmp ecx,8
    jae .dbgK10_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK10_lp
.dbgK10_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl9_vw]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl9_vb]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV10_lp:
    cmp ecx,8
    jae .dbgV10_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV10_lp
.dbgV10_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL9:
    cmp ecx,8
    jae .vis_qddoneL9
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL9
.vis_qddoneL9:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL9_q_h:
    xor r9d,r9d
.attL9_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL9_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL9_q_d
    inc r9d
    cmp r9d,1024
    jb .attL9_q_t
    inc r8d
    cmp r8d,16
    jb .attL9_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq10_lp:
    cmp ecx,8
    jae .dbgq10_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq10_lp
.dbgq10_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL9_k_h:
    xor r9d,r9d
.attL9_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL9_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL9_k_d
    inc r9d
    cmp r9d,1024
    jb .attL9_k_t
    inc r8d
    cmp r8d,16
    jb .attL9_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk10_lp:
    cmp ecx,8
    jae .dbgk10_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk10_lp
.dbgk10_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL9_v_h:
    xor r9d,r9d
.attL9_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL9_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL9_v_d
    inc r9d
    cmp r9d,1024
    jb .attL9_v_t
    inc r8d
    cmp r8d,16
    jb .attL9_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu10_lp:
    cmp ecx,8
    jae .dbgu10_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu10_lp
.dbgu10_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL9_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi10_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi10_lp:
    cmp ecx,8
    jae .dbgi10_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi10_lp
.dbgi10_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj10_lp:
    cmp ecx,8
    jae .dbgj10_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj10_lp
.dbgj10_dn:
    mov al,10
    call bm_emit_ser
.dbgi10_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip10
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip10:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL9_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL9_slp:
    cmp ecx,8
    jae .attL9_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL9_slp
.attL9_sdone:
    mov al,10
    call bm_emit_ser
.attL9_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs10_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs10_lp:
    cmp ecx,8
    jae .dbgs10_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs10_lp
.dbgs10_dn:
    mov al,10
    call bm_emit_ser
.dbgs10_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL9_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL9_alp:
    cmp ecx,8
    jae .attL9_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL9_alp
.attL9_adone:
    mov al,10
    call bm_emit_ser
.attL9_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL9_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL9_c_h:
    xor r9d,r9d
.attL9_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL9_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL9_c_d
    inc r9d
    cmp r9d,1024
    jb .attL9_c_t
    inc r8d
    cmp r8d,16
    jb .attL9_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL9_tlp:
    cmp ecx,8
    jae .attL9_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL9_tlp
.attL9_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl9_outw]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl9_outb]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL9_rlp:
    cmp ecx,8
    jae .attL9_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL9_rlp
.attL9_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl9_ln2w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl9_ln2b]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL9_nlp:
    cmp ecx,8
    jae .bhL9_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL9_nlp
.bhL9_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl9_fc1w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL9_flp:
    cmp ecx,8
    jae .bhL9_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL9_flp
.bhL9_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL9_zlp:
    cmp ecx,8
    jae .bhL9_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL9_zlp
.bhL9_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl9_fc1b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL9_dlp:
    cmp ecx,8
    jae .bhL9_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL9_dlp
.bhL9_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL9_glp:
    cmp ecx,8
    jae .bhL9_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL9_glp
.bhL9_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL9_plp:
    cmp ecx,8
    jae .bhL9_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL9_plp
.bhL9_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl9_fc2w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL9_elp:
    cmp ecx,8
    jae .bhL9_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL9_elp
.bhL9_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL9_wlp:
    cmp ecx,8
    jae .bhL9_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL9_wlp
.bhL9_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl9_fc2b]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL9_clp:
    cmp ecx,8
    jae .bhL9_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL9_clp
.bhL9_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL9_blp:
    cmp ecx,8
    jae .bhL9_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL9_blp
.bhL9_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 9 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl10_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl10_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL10:
    cmp ecx,8
    jae .vis_ldoneL10
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL10
.vis_ldoneL10:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL10:
    cmp ecx,8
    jae .vis_l2doneL10
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL10
.vis_l2doneL10:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL10:
    cmp ecx,8
    jae .vis_l3doneL10
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL10
.vis_l3doneL10:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl10_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl10_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl10_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl10_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK11_lp:
    cmp ecx,8
    jae .dbgK11_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK11_lp
.dbgK11_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl10_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl10_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV11_lp:
    cmp ecx,8
    jae .dbgV11_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV11_lp
.dbgV11_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL10:
    cmp ecx,8
    jae .vis_qddoneL10
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL10
.vis_qddoneL10:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL10_q_h:
    xor r9d,r9d
.attL10_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL10_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL10_q_d
    inc r9d
    cmp r9d,1024
    jb .attL10_q_t
    inc r8d
    cmp r8d,16
    jb .attL10_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq11_lp:
    cmp ecx,8
    jae .dbgq11_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq11_lp
.dbgq11_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL10_k_h:
    xor r9d,r9d
.attL10_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL10_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL10_k_d
    inc r9d
    cmp r9d,1024
    jb .attL10_k_t
    inc r8d
    cmp r8d,16
    jb .attL10_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk11_lp:
    cmp ecx,8
    jae .dbgk11_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk11_lp
.dbgk11_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL10_v_h:
    xor r9d,r9d
.attL10_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL10_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL10_v_d
    inc r9d
    cmp r9d,1024
    jb .attL10_v_t
    inc r8d
    cmp r8d,16
    jb .attL10_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu11_lp:
    cmp ecx,8
    jae .dbgu11_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu11_lp
.dbgu11_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL10_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi11_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi11_lp:
    cmp ecx,8
    jae .dbgi11_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi11_lp
.dbgi11_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj11_lp:
    cmp ecx,8
    jae .dbgj11_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj11_lp
.dbgj11_dn:
    mov al,10
    call bm_emit_ser
.dbgi11_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip11
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip11:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL10_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL10_slp:
    cmp ecx,8
    jae .attL10_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL10_slp
.attL10_sdone:
    mov al,10
    call bm_emit_ser
.attL10_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs11_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs11_lp:
    cmp ecx,8
    jae .dbgs11_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs11_lp
.dbgs11_dn:
    mov al,10
    call bm_emit_ser
.dbgs11_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL10_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL10_alp:
    cmp ecx,8
    jae .attL10_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL10_alp
.attL10_adone:
    mov al,10
    call bm_emit_ser
.attL10_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL10_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL10_c_h:
    xor r9d,r9d
.attL10_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL10_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL10_c_d
    inc r9d
    cmp r9d,1024
    jb .attL10_c_t
    inc r8d
    cmp r8d,16
    jb .attL10_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL10_tlp:
    cmp ecx,8
    jae .attL10_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL10_tlp
.attL10_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl10_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl10_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL10_rlp:
    cmp ecx,8
    jae .attL10_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL10_rlp
.attL10_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl10_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl10_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL10_nlp:
    cmp ecx,8
    jae .bhL10_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL10_nlp
.bhL10_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl10_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL10_flp:
    cmp ecx,8
    jae .bhL10_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL10_flp
.bhL10_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL10_zlp:
    cmp ecx,8
    jae .bhL10_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL10_zlp
.bhL10_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl10_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL10_dlp:
    cmp ecx,8
    jae .bhL10_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL10_dlp
.bhL10_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL10_glp:
    cmp ecx,8
    jae .bhL10_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL10_glp
.bhL10_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL10_plp:
    cmp ecx,8
    jae .bhL10_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL10_plp
.bhL10_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl10_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL10_elp:
    cmp ecx,8
    jae .bhL10_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL10_elp
.bhL10_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL10_wlp:
    cmp ecx,8
    jae .bhL10_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL10_wlp
.bhL10_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl10_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL10_clp:
    cmp ecx,8
    jae .bhL10_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL10_clp
.bhL10_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL10_blp:
    cmp ecx,8
    jae .bhL10_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL10_blp
.bhL10_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 10 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl11_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl11_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL11:
    cmp ecx,8
    jae .vis_ldoneL11
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL11
.vis_ldoneL11:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL11:
    cmp ecx,8
    jae .vis_l2doneL11
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL11
.vis_l2doneL11:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL11:
    cmp ecx,8
    jae .vis_l3doneL11
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL11
.vis_l3doneL11:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl11_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl11_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl11_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl11_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK12_lp:
    cmp ecx,8
    jae .dbgK12_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK12_lp
.dbgK12_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl11_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl11_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV12_lp:
    cmp ecx,8
    jae .dbgV12_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV12_lp
.dbgV12_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL11:
    cmp ecx,8
    jae .vis_qddoneL11
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL11
.vis_qddoneL11:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL11_q_h:
    xor r9d,r9d
.attL11_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL11_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL11_q_d
    inc r9d
    cmp r9d,1024
    jb .attL11_q_t
    inc r8d
    cmp r8d,16
    jb .attL11_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq12_lp:
    cmp ecx,8
    jae .dbgq12_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq12_lp
.dbgq12_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL11_k_h:
    xor r9d,r9d
.attL11_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL11_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL11_k_d
    inc r9d
    cmp r9d,1024
    jb .attL11_k_t
    inc r8d
    cmp r8d,16
    jb .attL11_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk12_lp:
    cmp ecx,8
    jae .dbgk12_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk12_lp
.dbgk12_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL11_v_h:
    xor r9d,r9d
.attL11_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL11_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL11_v_d
    inc r9d
    cmp r9d,1024
    jb .attL11_v_t
    inc r8d
    cmp r8d,16
    jb .attL11_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu12_lp:
    cmp ecx,8
    jae .dbgu12_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu12_lp
.dbgu12_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL11_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi12_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi12_lp:
    cmp ecx,8
    jae .dbgi12_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi12_lp
.dbgi12_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj12_lp:
    cmp ecx,8
    jae .dbgj12_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj12_lp
.dbgj12_dn:
    mov al,10
    call bm_emit_ser
.dbgi12_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip12
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip12:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL11_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL11_slp:
    cmp ecx,8
    jae .attL11_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL11_slp
.attL11_sdone:
    mov al,10
    call bm_emit_ser
.attL11_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs12_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs12_lp:
    cmp ecx,8
    jae .dbgs12_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs12_lp
.dbgs12_dn:
    mov al,10
    call bm_emit_ser
.dbgs12_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL11_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL11_alp:
    cmp ecx,8
    jae .attL11_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL11_alp
.attL11_adone:
    mov al,10
    call bm_emit_ser
.attL11_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL11_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL11_c_h:
    xor r9d,r9d
.attL11_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL11_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL11_c_d
    inc r9d
    cmp r9d,1024
    jb .attL11_c_t
    inc r8d
    cmp r8d,16
    jb .attL11_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL11_tlp:
    cmp ecx,8
    jae .attL11_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL11_tlp
.attL11_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl11_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl11_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL11_rlp:
    cmp ecx,8
    jae .attL11_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL11_rlp
.attL11_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl11_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl11_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL11_nlp:
    cmp ecx,8
    jae .bhL11_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL11_nlp
.bhL11_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl11_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL11_flp:
    cmp ecx,8
    jae .bhL11_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL11_flp
.bhL11_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL11_zlp:
    cmp ecx,8
    jae .bhL11_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL11_zlp
.bhL11_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl11_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL11_dlp:
    cmp ecx,8
    jae .bhL11_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL11_dlp
.bhL11_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL11_glp:
    cmp ecx,8
    jae .bhL11_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL11_glp
.bhL11_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL11_plp:
    cmp ecx,8
    jae .bhL11_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL11_plp
.bhL11_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl11_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL11_elp:
    cmp ecx,8
    jae .bhL11_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL11_elp
.bhL11_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL11_wlp:
    cmp ecx,8
    jae .bhL11_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL11_wlp
.bhL11_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl11_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL11_clp:
    cmp ecx,8
    jae .bhL11_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL11_clp
.bhL11_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL11_blp:
    cmp ecx,8
    jae .bhL11_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL11_blp
.bhL11_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 11 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl12_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl12_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL12:
    cmp ecx,8
    jae .vis_ldoneL12
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL12
.vis_ldoneL12:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL12:
    cmp ecx,8
    jae .vis_l2doneL12
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL12
.vis_l2doneL12:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL12:
    cmp ecx,8
    jae .vis_l3doneL12
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL12
.vis_l3doneL12:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl12_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl12_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl12_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl12_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK13_lp:
    cmp ecx,8
    jae .dbgK13_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK13_lp
.dbgK13_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl12_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl12_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV13_lp:
    cmp ecx,8
    jae .dbgV13_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV13_lp
.dbgV13_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL12:
    cmp ecx,8
    jae .vis_qddoneL12
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL12
.vis_qddoneL12:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL12_q_h:
    xor r9d,r9d
.attL12_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL12_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL12_q_d
    inc r9d
    cmp r9d,1024
    jb .attL12_q_t
    inc r8d
    cmp r8d,16
    jb .attL12_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq13_lp:
    cmp ecx,8
    jae .dbgq13_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq13_lp
.dbgq13_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL12_k_h:
    xor r9d,r9d
.attL12_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL12_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL12_k_d
    inc r9d
    cmp r9d,1024
    jb .attL12_k_t
    inc r8d
    cmp r8d,16
    jb .attL12_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk13_lp:
    cmp ecx,8
    jae .dbgk13_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk13_lp
.dbgk13_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL12_v_h:
    xor r9d,r9d
.attL12_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL12_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL12_v_d
    inc r9d
    cmp r9d,1024
    jb .attL12_v_t
    inc r8d
    cmp r8d,16
    jb .attL12_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu13_lp:
    cmp ecx,8
    jae .dbgu13_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu13_lp
.dbgu13_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL12_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi13_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi13_lp:
    cmp ecx,8
    jae .dbgi13_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi13_lp
.dbgi13_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj13_lp:
    cmp ecx,8
    jae .dbgj13_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj13_lp
.dbgj13_dn:
    mov al,10
    call bm_emit_ser
.dbgi13_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip13
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip13:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL12_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL12_slp:
    cmp ecx,8
    jae .attL12_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL12_slp
.attL12_sdone:
    mov al,10
    call bm_emit_ser
.attL12_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs13_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs13_lp:
    cmp ecx,8
    jae .dbgs13_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs13_lp
.dbgs13_dn:
    mov al,10
    call bm_emit_ser
.dbgs13_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL12_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL12_alp:
    cmp ecx,8
    jae .attL12_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL12_alp
.attL12_adone:
    mov al,10
    call bm_emit_ser
.attL12_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL12_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL12_c_h:
    xor r9d,r9d
.attL12_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL12_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL12_c_d
    inc r9d
    cmp r9d,1024
    jb .attL12_c_t
    inc r8d
    cmp r8d,16
    jb .attL12_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL12_tlp:
    cmp ecx,8
    jae .attL12_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL12_tlp
.attL12_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl12_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl12_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL12_rlp:
    cmp ecx,8
    jae .attL12_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL12_rlp
.attL12_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl12_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl12_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL12_nlp:
    cmp ecx,8
    jae .bhL12_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL12_nlp
.bhL12_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl12_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL12_flp:
    cmp ecx,8
    jae .bhL12_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL12_flp
.bhL12_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL12_zlp:
    cmp ecx,8
    jae .bhL12_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL12_zlp
.bhL12_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl12_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL12_dlp:
    cmp ecx,8
    jae .bhL12_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL12_dlp
.bhL12_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL12_glp:
    cmp ecx,8
    jae .bhL12_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL12_glp
.bhL12_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL12_plp:
    cmp ecx,8
    jae .bhL12_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL12_plp
.bhL12_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl12_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL12_elp:
    cmp ecx,8
    jae .bhL12_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL12_elp
.bhL12_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL12_wlp:
    cmp ecx,8
    jae .bhL12_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL12_wlp
.bhL12_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl12_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL12_clp:
    cmp ecx,8
    jae .bhL12_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL12_clp
.bhL12_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL12_blp:
    cmp ecx,8
    jae .bhL12_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL12_blp
.bhL12_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 12 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl13_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl13_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL13:
    cmp ecx,8
    jae .vis_ldoneL13
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL13
.vis_ldoneL13:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL13:
    cmp ecx,8
    jae .vis_l2doneL13
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL13
.vis_l2doneL13:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL13:
    cmp ecx,8
    jae .vis_l3doneL13
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL13
.vis_l3doneL13:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl13_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl13_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl13_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl13_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK14_lp:
    cmp ecx,8
    jae .dbgK14_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK14_lp
.dbgK14_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl13_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl13_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV14_lp:
    cmp ecx,8
    jae .dbgV14_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV14_lp
.dbgV14_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL13:
    cmp ecx,8
    jae .vis_qddoneL13
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL13
.vis_qddoneL13:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL13_q_h:
    xor r9d,r9d
.attL13_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL13_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL13_q_d
    inc r9d
    cmp r9d,1024
    jb .attL13_q_t
    inc r8d
    cmp r8d,16
    jb .attL13_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq14_lp:
    cmp ecx,8
    jae .dbgq14_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq14_lp
.dbgq14_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL13_k_h:
    xor r9d,r9d
.attL13_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL13_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL13_k_d
    inc r9d
    cmp r9d,1024
    jb .attL13_k_t
    inc r8d
    cmp r8d,16
    jb .attL13_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk14_lp:
    cmp ecx,8
    jae .dbgk14_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk14_lp
.dbgk14_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL13_v_h:
    xor r9d,r9d
.attL13_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL13_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL13_v_d
    inc r9d
    cmp r9d,1024
    jb .attL13_v_t
    inc r8d
    cmp r8d,16
    jb .attL13_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu14_lp:
    cmp ecx,8
    jae .dbgu14_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu14_lp
.dbgu14_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL13_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi14_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi14_lp:
    cmp ecx,8
    jae .dbgi14_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi14_lp
.dbgi14_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj14_lp:
    cmp ecx,8
    jae .dbgj14_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj14_lp
.dbgj14_dn:
    mov al,10
    call bm_emit_ser
.dbgi14_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip14
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip14:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL13_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL13_slp:
    cmp ecx,8
    jae .attL13_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL13_slp
.attL13_sdone:
    mov al,10
    call bm_emit_ser
.attL13_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs14_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs14_lp:
    cmp ecx,8
    jae .dbgs14_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs14_lp
.dbgs14_dn:
    mov al,10
    call bm_emit_ser
.dbgs14_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL13_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL13_alp:
    cmp ecx,8
    jae .attL13_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL13_alp
.attL13_adone:
    mov al,10
    call bm_emit_ser
.attL13_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL13_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL13_c_h:
    xor r9d,r9d
.attL13_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL13_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL13_c_d
    inc r9d
    cmp r9d,1024
    jb .attL13_c_t
    inc r8d
    cmp r8d,16
    jb .attL13_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL13_tlp:
    cmp ecx,8
    jae .attL13_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL13_tlp
.attL13_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl13_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl13_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL13_rlp:
    cmp ecx,8
    jae .attL13_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL13_rlp
.attL13_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl13_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl13_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL13_nlp:
    cmp ecx,8
    jae .bhL13_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL13_nlp
.bhL13_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl13_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL13_flp:
    cmp ecx,8
    jae .bhL13_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL13_flp
.bhL13_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL13_zlp:
    cmp ecx,8
    jae .bhL13_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL13_zlp
.bhL13_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl13_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL13_dlp:
    cmp ecx,8
    jae .bhL13_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL13_dlp
.bhL13_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL13_glp:
    cmp ecx,8
    jae .bhL13_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL13_glp
.bhL13_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL13_plp:
    cmp ecx,8
    jae .bhL13_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL13_plp
.bhL13_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl13_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL13_elp:
    cmp ecx,8
    jae .bhL13_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL13_elp
.bhL13_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL13_wlp:
    cmp ecx,8
    jae .bhL13_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL13_wlp
.bhL13_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl13_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL13_clp:
    cmp ecx,8
    jae .bhL13_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL13_clp
.bhL13_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL13_blp:
    cmp ecx,8
    jae .bhL13_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL13_blp
.bhL13_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 13 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl14_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl14_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL14:
    cmp ecx,8
    jae .vis_ldoneL14
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL14
.vis_ldoneL14:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL14:
    cmp ecx,8
    jae .vis_l2doneL14
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL14
.vis_l2doneL14:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL14:
    cmp ecx,8
    jae .vis_l3doneL14
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL14
.vis_l3doneL14:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl14_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl14_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl14_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl14_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK15_lp:
    cmp ecx,8
    jae .dbgK15_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK15_lp
.dbgK15_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl14_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl14_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV15_lp:
    cmp ecx,8
    jae .dbgV15_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV15_lp
.dbgV15_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL14:
    cmp ecx,8
    jae .vis_qddoneL14
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL14
.vis_qddoneL14:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL14_q_h:
    xor r9d,r9d
.attL14_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL14_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL14_q_d
    inc r9d
    cmp r9d,1024
    jb .attL14_q_t
    inc r8d
    cmp r8d,16
    jb .attL14_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq15_lp:
    cmp ecx,8
    jae .dbgq15_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq15_lp
.dbgq15_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL14_k_h:
    xor r9d,r9d
.attL14_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL14_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL14_k_d
    inc r9d
    cmp r9d,1024
    jb .attL14_k_t
    inc r8d
    cmp r8d,16
    jb .attL14_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk15_lp:
    cmp ecx,8
    jae .dbgk15_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk15_lp
.dbgk15_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL14_v_h:
    xor r9d,r9d
.attL14_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL14_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL14_v_d
    inc r9d
    cmp r9d,1024
    jb .attL14_v_t
    inc r8d
    cmp r8d,16
    jb .attL14_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu15_lp:
    cmp ecx,8
    jae .dbgu15_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu15_lp
.dbgu15_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL14_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi15_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi15_lp:
    cmp ecx,8
    jae .dbgi15_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi15_lp
.dbgi15_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj15_lp:
    cmp ecx,8
    jae .dbgj15_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj15_lp
.dbgj15_dn:
    mov al,10
    call bm_emit_ser
.dbgi15_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip15
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip15:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL14_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL14_slp:
    cmp ecx,8
    jae .attL14_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL14_slp
.attL14_sdone:
    mov al,10
    call bm_emit_ser
.attL14_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs15_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs15_lp:
    cmp ecx,8
    jae .dbgs15_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs15_lp
.dbgs15_dn:
    mov al,10
    call bm_emit_ser
.dbgs15_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL14_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL14_alp:
    cmp ecx,8
    jae .attL14_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL14_alp
.attL14_adone:
    mov al,10
    call bm_emit_ser
.attL14_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL14_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL14_c_h:
    xor r9d,r9d
.attL14_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL14_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL14_c_d
    inc r9d
    cmp r9d,1024
    jb .attL14_c_t
    inc r8d
    cmp r8d,16
    jb .attL14_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL14_tlp:
    cmp ecx,8
    jae .attL14_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL14_tlp
.attL14_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl14_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl14_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL14_rlp:
    cmp ecx,8
    jae .attL14_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL14_rlp
.attL14_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl14_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl14_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL14_nlp:
    cmp ecx,8
    jae .bhL14_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL14_nlp
.bhL14_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl14_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL14_flp:
    cmp ecx,8
    jae .bhL14_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL14_flp
.bhL14_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL14_zlp:
    cmp ecx,8
    jae .bhL14_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL14_zlp
.bhL14_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl14_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL14_dlp:
    cmp ecx,8
    jae .bhL14_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL14_dlp
.bhL14_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL14_glp:
    cmp ecx,8
    jae .bhL14_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL14_glp
.bhL14_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL14_plp:
    cmp ecx,8
    jae .bhL14_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL14_plp
.bhL14_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl14_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL14_elp:
    cmp ecx,8
    jae .bhL14_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL14_elp
.bhL14_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL14_wlp:
    cmp ecx,8
    jae .bhL14_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL14_wlp
.bhL14_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl14_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL14_clp:
    cmp ecx,8
    jae .bhL14_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL14_clp
.bhL14_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL14_blp:
    cmp ecx,8
    jae .bhL14_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL14_blp
.bhL14_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 14 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl15_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl15_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL15:
    cmp ecx,8
    jae .vis_ldoneL15
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL15
.vis_ldoneL15:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL15:
    cmp ecx,8
    jae .vis_l2doneL15
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL15
.vis_l2doneL15:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL15:
    cmp ecx,8
    jae .vis_l3doneL15
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL15
.vis_l3doneL15:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl15_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl15_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl15_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl15_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK16_lp:
    cmp ecx,8
    jae .dbgK16_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK16_lp
.dbgK16_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl15_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl15_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV16_lp:
    cmp ecx,8
    jae .dbgV16_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV16_lp
.dbgV16_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL15:
    cmp ecx,8
    jae .vis_qddoneL15
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL15
.vis_qddoneL15:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL15_q_h:
    xor r9d,r9d
.attL15_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL15_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL15_q_d
    inc r9d
    cmp r9d,1024
    jb .attL15_q_t
    inc r8d
    cmp r8d,16
    jb .attL15_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq16_lp:
    cmp ecx,8
    jae .dbgq16_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq16_lp
.dbgq16_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL15_k_h:
    xor r9d,r9d
.attL15_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL15_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL15_k_d
    inc r9d
    cmp r9d,1024
    jb .attL15_k_t
    inc r8d
    cmp r8d,16
    jb .attL15_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk16_lp:
    cmp ecx,8
    jae .dbgk16_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk16_lp
.dbgk16_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL15_v_h:
    xor r9d,r9d
.attL15_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL15_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL15_v_d
    inc r9d
    cmp r9d,1024
    jb .attL15_v_t
    inc r8d
    cmp r8d,16
    jb .attL15_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu16_lp:
    cmp ecx,8
    jae .dbgu16_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu16_lp
.dbgu16_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL15_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi16_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi16_lp:
    cmp ecx,8
    jae .dbgi16_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi16_lp
.dbgi16_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj16_lp:
    cmp ecx,8
    jae .dbgj16_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj16_lp
.dbgj16_dn:
    mov al,10
    call bm_emit_ser
.dbgi16_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip16
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip16:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL15_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL15_slp:
    cmp ecx,8
    jae .attL15_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL15_slp
.attL15_sdone:
    mov al,10
    call bm_emit_ser
.attL15_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs16_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs16_lp:
    cmp ecx,8
    jae .dbgs16_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs16_lp
.dbgs16_dn:
    mov al,10
    call bm_emit_ser
.dbgs16_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL15_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL15_alp:
    cmp ecx,8
    jae .attL15_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL15_alp
.attL15_adone:
    mov al,10
    call bm_emit_ser
.attL15_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL15_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL15_c_h:
    xor r9d,r9d
.attL15_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL15_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL15_c_d
    inc r9d
    cmp r9d,1024
    jb .attL15_c_t
    inc r8d
    cmp r8d,16
    jb .attL15_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL15_tlp:
    cmp ecx,8
    jae .attL15_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL15_tlp
.attL15_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl15_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl15_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL15_rlp:
    cmp ecx,8
    jae .attL15_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL15_rlp
.attL15_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl15_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl15_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL15_nlp:
    cmp ecx,8
    jae .bhL15_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL15_nlp
.bhL15_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl15_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL15_flp:
    cmp ecx,8
    jae .bhL15_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL15_flp
.bhL15_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL15_zlp:
    cmp ecx,8
    jae .bhL15_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL15_zlp
.bhL15_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl15_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL15_dlp:
    cmp ecx,8
    jae .bhL15_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL15_dlp
.bhL15_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL15_glp:
    cmp ecx,8
    jae .bhL15_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL15_glp
.bhL15_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL15_plp:
    cmp ecx,8
    jae .bhL15_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL15_plp
.bhL15_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl15_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL15_elp:
    cmp ecx,8
    jae .bhL15_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL15_elp
.bhL15_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL15_wlp:
    cmp ecx,8
    jae .bhL15_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL15_wlp
.bhL15_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl15_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL15_clp:
    cmp ecx,8
    jae .bhL15_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL15_clp
.bhL15_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL15_blp:
    cmp ecx,8
    jae .bhL15_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL15_blp
.bhL15_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 15 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl16_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl16_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL16:
    cmp ecx,8
    jae .vis_ldoneL16
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL16
.vis_ldoneL16:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL16:
    cmp ecx,8
    jae .vis_l2doneL16
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL16
.vis_l2doneL16:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL16:
    cmp ecx,8
    jae .vis_l3doneL16
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL16
.vis_l3doneL16:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl16_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl16_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl16_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl16_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK17_lp:
    cmp ecx,8
    jae .dbgK17_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK17_lp
.dbgK17_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl16_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl16_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV17_lp:
    cmp ecx,8
    jae .dbgV17_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV17_lp
.dbgV17_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL16:
    cmp ecx,8
    jae .vis_qddoneL16
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL16
.vis_qddoneL16:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL16_q_h:
    xor r9d,r9d
.attL16_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL16_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL16_q_d
    inc r9d
    cmp r9d,1024
    jb .attL16_q_t
    inc r8d
    cmp r8d,16
    jb .attL16_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq17_lp:
    cmp ecx,8
    jae .dbgq17_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq17_lp
.dbgq17_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL16_k_h:
    xor r9d,r9d
.attL16_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL16_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL16_k_d
    inc r9d
    cmp r9d,1024
    jb .attL16_k_t
    inc r8d
    cmp r8d,16
    jb .attL16_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk17_lp:
    cmp ecx,8
    jae .dbgk17_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk17_lp
.dbgk17_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL16_v_h:
    xor r9d,r9d
.attL16_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL16_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL16_v_d
    inc r9d
    cmp r9d,1024
    jb .attL16_v_t
    inc r8d
    cmp r8d,16
    jb .attL16_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu17_lp:
    cmp ecx,8
    jae .dbgu17_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu17_lp
.dbgu17_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL16_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi17_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi17_lp:
    cmp ecx,8
    jae .dbgi17_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi17_lp
.dbgi17_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj17_lp:
    cmp ecx,8
    jae .dbgj17_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj17_lp
.dbgj17_dn:
    mov al,10
    call bm_emit_ser
.dbgi17_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip17
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip17:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL16_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL16_slp:
    cmp ecx,8
    jae .attL16_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL16_slp
.attL16_sdone:
    mov al,10
    call bm_emit_ser
.attL16_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs17_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs17_lp:
    cmp ecx,8
    jae .dbgs17_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs17_lp
.dbgs17_dn:
    mov al,10
    call bm_emit_ser
.dbgs17_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL16_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL16_alp:
    cmp ecx,8
    jae .attL16_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL16_alp
.attL16_adone:
    mov al,10
    call bm_emit_ser
.attL16_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL16_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL16_c_h:
    xor r9d,r9d
.attL16_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL16_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL16_c_d
    inc r9d
    cmp r9d,1024
    jb .attL16_c_t
    inc r8d
    cmp r8d,16
    jb .attL16_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL16_tlp:
    cmp ecx,8
    jae .attL16_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL16_tlp
.attL16_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl16_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl16_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL16_rlp:
    cmp ecx,8
    jae .attL16_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL16_rlp
.attL16_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl16_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl16_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL16_nlp:
    cmp ecx,8
    jae .bhL16_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL16_nlp
.bhL16_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl16_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL16_flp:
    cmp ecx,8
    jae .bhL16_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL16_flp
.bhL16_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL16_zlp:
    cmp ecx,8
    jae .bhL16_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL16_zlp
.bhL16_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl16_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL16_dlp:
    cmp ecx,8
    jae .bhL16_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL16_dlp
.bhL16_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL16_glp:
    cmp ecx,8
    jae .bhL16_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL16_glp
.bhL16_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL16_plp:
    cmp ecx,8
    jae .bhL16_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL16_plp
.bhL16_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl16_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL16_elp:
    cmp ecx,8
    jae .bhL16_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL16_elp
.bhL16_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL16_wlp:
    cmp ecx,8
    jae .bhL16_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL16_wlp
.bhL16_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl16_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL16_clp:
    cmp ecx,8
    jae .bhL16_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL16_clp
.bhL16_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL16_blp:
    cmp ecx,8
    jae .bhL16_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL16_blp
.bhL16_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 16 done ----
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'b'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.tap16_lp:
    cmp ecx,8
    jae .tap16_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .tap16_lp
.tap16_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[vis_tap1]
    mov rsi,[vis_xb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl17_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl17_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL17:
    cmp ecx,8
    jae .vis_ldoneL17
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL17
.vis_ldoneL17:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL17:
    cmp ecx,8
    jae .vis_l2doneL17
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL17
.vis_l2doneL17:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL17:
    cmp ecx,8
    jae .vis_l3doneL17
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL17
.vis_l3doneL17:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl17_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl17_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl17_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl17_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK18_lp:
    cmp ecx,8
    jae .dbgK18_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK18_lp
.dbgK18_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl17_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl17_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV18_lp:
    cmp ecx,8
    jae .dbgV18_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV18_lp
.dbgV18_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL17:
    cmp ecx,8
    jae .vis_qddoneL17
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL17
.vis_qddoneL17:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL17_q_h:
    xor r9d,r9d
.attL17_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL17_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL17_q_d
    inc r9d
    cmp r9d,1024
    jb .attL17_q_t
    inc r8d
    cmp r8d,16
    jb .attL17_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq18_lp:
    cmp ecx,8
    jae .dbgq18_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq18_lp
.dbgq18_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL17_k_h:
    xor r9d,r9d
.attL17_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL17_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL17_k_d
    inc r9d
    cmp r9d,1024
    jb .attL17_k_t
    inc r8d
    cmp r8d,16
    jb .attL17_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk18_lp:
    cmp ecx,8
    jae .dbgk18_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk18_lp
.dbgk18_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL17_v_h:
    xor r9d,r9d
.attL17_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL17_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL17_v_d
    inc r9d
    cmp r9d,1024
    jb .attL17_v_t
    inc r8d
    cmp r8d,16
    jb .attL17_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu18_lp:
    cmp ecx,8
    jae .dbgu18_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu18_lp
.dbgu18_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL17_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi18_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi18_lp:
    cmp ecx,8
    jae .dbgi18_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi18_lp
.dbgi18_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj18_lp:
    cmp ecx,8
    jae .dbgj18_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj18_lp
.dbgj18_dn:
    mov al,10
    call bm_emit_ser
.dbgi18_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip18
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip18:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL17_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL17_slp:
    cmp ecx,8
    jae .attL17_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL17_slp
.attL17_sdone:
    mov al,10
    call bm_emit_ser
.attL17_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs18_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs18_lp:
    cmp ecx,8
    jae .dbgs18_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs18_lp
.dbgs18_dn:
    mov al,10
    call bm_emit_ser
.dbgs18_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL17_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL17_alp:
    cmp ecx,8
    jae .attL17_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL17_alp
.attL17_adone:
    mov al,10
    call bm_emit_ser
.attL17_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL17_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL17_c_h:
    xor r9d,r9d
.attL17_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL17_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL17_c_d
    inc r9d
    cmp r9d,1024
    jb .attL17_c_t
    inc r8d
    cmp r8d,16
    jb .attL17_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL17_tlp:
    cmp ecx,8
    jae .attL17_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL17_tlp
.attL17_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl17_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl17_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL17_rlp:
    cmp ecx,8
    jae .attL17_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL17_rlp
.attL17_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl17_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl17_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL17_nlp:
    cmp ecx,8
    jae .bhL17_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL17_nlp
.bhL17_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl17_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL17_flp:
    cmp ecx,8
    jae .bhL17_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL17_flp
.bhL17_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL17_zlp:
    cmp ecx,8
    jae .bhL17_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL17_zlp
.bhL17_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl17_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL17_dlp:
    cmp ecx,8
    jae .bhL17_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL17_dlp
.bhL17_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL17_glp:
    cmp ecx,8
    jae .bhL17_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL17_glp
.bhL17_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL17_plp:
    cmp ecx,8
    jae .bhL17_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL17_plp
.bhL17_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl17_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL17_elp:
    cmp ecx,8
    jae .bhL17_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL17_elp
.bhL17_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL17_wlp:
    cmp ecx,8
    jae .bhL17_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL17_wlp
.bhL17_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl17_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL17_clp:
    cmp ecx,8
    jae .bhL17_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL17_clp
.bhL17_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL17_blp:
    cmp ecx,8
    jae .bhL17_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL17_blp
.bhL17_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 17 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl18_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl18_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL18:
    cmp ecx,8
    jae .vis_ldoneL18
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL18
.vis_ldoneL18:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL18:
    cmp ecx,8
    jae .vis_l2doneL18
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL18
.vis_l2doneL18:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL18:
    cmp ecx,8
    jae .vis_l3doneL18
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL18
.vis_l3doneL18:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl18_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl18_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl18_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl18_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK19_lp:
    cmp ecx,8
    jae .dbgK19_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK19_lp
.dbgK19_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl18_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl18_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV19_lp:
    cmp ecx,8
    jae .dbgV19_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV19_lp
.dbgV19_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL18:
    cmp ecx,8
    jae .vis_qddoneL18
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL18
.vis_qddoneL18:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL18_q_h:
    xor r9d,r9d
.attL18_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL18_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL18_q_d
    inc r9d
    cmp r9d,1024
    jb .attL18_q_t
    inc r8d
    cmp r8d,16
    jb .attL18_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq19_lp:
    cmp ecx,8
    jae .dbgq19_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq19_lp
.dbgq19_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL18_k_h:
    xor r9d,r9d
.attL18_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL18_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL18_k_d
    inc r9d
    cmp r9d,1024
    jb .attL18_k_t
    inc r8d
    cmp r8d,16
    jb .attL18_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk19_lp:
    cmp ecx,8
    jae .dbgk19_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk19_lp
.dbgk19_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL18_v_h:
    xor r9d,r9d
.attL18_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL18_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL18_v_d
    inc r9d
    cmp r9d,1024
    jb .attL18_v_t
    inc r8d
    cmp r8d,16
    jb .attL18_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu19_lp:
    cmp ecx,8
    jae .dbgu19_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu19_lp
.dbgu19_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL18_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi19_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi19_lp:
    cmp ecx,8
    jae .dbgi19_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi19_lp
.dbgi19_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj19_lp:
    cmp ecx,8
    jae .dbgj19_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj19_lp
.dbgj19_dn:
    mov al,10
    call bm_emit_ser
.dbgi19_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip19
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip19:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL18_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL18_slp:
    cmp ecx,8
    jae .attL18_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL18_slp
.attL18_sdone:
    mov al,10
    call bm_emit_ser
.attL18_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs19_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs19_lp:
    cmp ecx,8
    jae .dbgs19_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs19_lp
.dbgs19_dn:
    mov al,10
    call bm_emit_ser
.dbgs19_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL18_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL18_alp:
    cmp ecx,8
    jae .attL18_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL18_alp
.attL18_adone:
    mov al,10
    call bm_emit_ser
.attL18_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL18_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL18_c_h:
    xor r9d,r9d
.attL18_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL18_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL18_c_d
    inc r9d
    cmp r9d,1024
    jb .attL18_c_t
    inc r8d
    cmp r8d,16
    jb .attL18_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL18_tlp:
    cmp ecx,8
    jae .attL18_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL18_tlp
.attL18_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl18_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl18_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL18_rlp:
    cmp ecx,8
    jae .attL18_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL18_rlp
.attL18_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl18_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl18_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL18_nlp:
    cmp ecx,8
    jae .bhL18_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL18_nlp
.bhL18_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl18_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL18_flp:
    cmp ecx,8
    jae .bhL18_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL18_flp
.bhL18_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL18_zlp:
    cmp ecx,8
    jae .bhL18_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL18_zlp
.bhL18_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl18_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL18_dlp:
    cmp ecx,8
    jae .bhL18_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL18_dlp
.bhL18_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL18_glp:
    cmp ecx,8
    jae .bhL18_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL18_glp
.bhL18_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL18_plp:
    cmp ecx,8
    jae .bhL18_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL18_plp
.bhL18_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl18_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL18_elp:
    cmp ecx,8
    jae .bhL18_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL18_elp
.bhL18_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL18_wlp:
    cmp ecx,8
    jae .bhL18_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL18_wlp
.bhL18_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl18_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL18_clp:
    cmp ecx,8
    jae .bhL18_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL18_clp
.bhL18_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL18_blp:
    cmp ecx,8
    jae .bhL18_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL18_blp
.bhL18_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 18 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl19_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl19_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL19:
    cmp ecx,8
    jae .vis_ldoneL19
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL19
.vis_ldoneL19:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL19:
    cmp ecx,8
    jae .vis_l2doneL19
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL19
.vis_l2doneL19:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL19:
    cmp ecx,8
    jae .vis_l3doneL19
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL19
.vis_l3doneL19:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl19_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl19_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl19_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl19_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK20_lp:
    cmp ecx,8
    jae .dbgK20_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK20_lp
.dbgK20_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl19_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl19_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV20_lp:
    cmp ecx,8
    jae .dbgV20_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV20_lp
.dbgV20_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL19:
    cmp ecx,8
    jae .vis_qddoneL19
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL19
.vis_qddoneL19:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL19_q_h:
    xor r9d,r9d
.attL19_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL19_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL19_q_d
    inc r9d
    cmp r9d,1024
    jb .attL19_q_t
    inc r8d
    cmp r8d,16
    jb .attL19_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq20_lp:
    cmp ecx,8
    jae .dbgq20_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq20_lp
.dbgq20_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL19_k_h:
    xor r9d,r9d
.attL19_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL19_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL19_k_d
    inc r9d
    cmp r9d,1024
    jb .attL19_k_t
    inc r8d
    cmp r8d,16
    jb .attL19_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk20_lp:
    cmp ecx,8
    jae .dbgk20_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk20_lp
.dbgk20_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL19_v_h:
    xor r9d,r9d
.attL19_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL19_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL19_v_d
    inc r9d
    cmp r9d,1024
    jb .attL19_v_t
    inc r8d
    cmp r8d,16
    jb .attL19_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu20_lp:
    cmp ecx,8
    jae .dbgu20_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu20_lp
.dbgu20_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL19_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi20_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi20_lp:
    cmp ecx,8
    jae .dbgi20_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi20_lp
.dbgi20_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj20_lp:
    cmp ecx,8
    jae .dbgj20_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj20_lp
.dbgj20_dn:
    mov al,10
    call bm_emit_ser
.dbgi20_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip20
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip20:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL19_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL19_slp:
    cmp ecx,8
    jae .attL19_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL19_slp
.attL19_sdone:
    mov al,10
    call bm_emit_ser
.attL19_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs20_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs20_lp:
    cmp ecx,8
    jae .dbgs20_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs20_lp
.dbgs20_dn:
    mov al,10
    call bm_emit_ser
.dbgs20_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL19_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL19_alp:
    cmp ecx,8
    jae .attL19_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL19_alp
.attL19_adone:
    mov al,10
    call bm_emit_ser
.attL19_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL19_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL19_c_h:
    xor r9d,r9d
.attL19_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL19_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL19_c_d
    inc r9d
    cmp r9d,1024
    jb .attL19_c_t
    inc r8d
    cmp r8d,16
    jb .attL19_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL19_tlp:
    cmp ecx,8
    jae .attL19_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL19_tlp
.attL19_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl19_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl19_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL19_rlp:
    cmp ecx,8
    jae .attL19_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL19_rlp
.attL19_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl19_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl19_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL19_nlp:
    cmp ecx,8
    jae .bhL19_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL19_nlp
.bhL19_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl19_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL19_flp:
    cmp ecx,8
    jae .bhL19_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL19_flp
.bhL19_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL19_zlp:
    cmp ecx,8
    jae .bhL19_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL19_zlp
.bhL19_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl19_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL19_dlp:
    cmp ecx,8
    jae .bhL19_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL19_dlp
.bhL19_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL19_glp:
    cmp ecx,8
    jae .bhL19_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL19_glp
.bhL19_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL19_plp:
    cmp ecx,8
    jae .bhL19_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL19_plp
.bhL19_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl19_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL19_elp:
    cmp ecx,8
    jae .bhL19_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL19_elp
.bhL19_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL19_wlp:
    cmp ecx,8
    jae .bhL19_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL19_wlp
.bhL19_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl19_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL19_clp:
    cmp ecx,8
    jae .bhL19_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL19_clp
.bhL19_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL19_blp:
    cmp ecx,8
    jae .bhL19_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL19_blp
.bhL19_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 19 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl20_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl20_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL20:
    cmp ecx,8
    jae .vis_ldoneL20
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL20
.vis_ldoneL20:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL20:
    cmp ecx,8
    jae .vis_l2doneL20
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL20
.vis_l2doneL20:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL20:
    cmp ecx,8
    jae .vis_l3doneL20
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL20
.vis_l3doneL20:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl20_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl20_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl20_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl20_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK21_lp:
    cmp ecx,8
    jae .dbgK21_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK21_lp
.dbgK21_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl20_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl20_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV21_lp:
    cmp ecx,8
    jae .dbgV21_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV21_lp
.dbgV21_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL20:
    cmp ecx,8
    jae .vis_qddoneL20
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL20
.vis_qddoneL20:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL20_q_h:
    xor r9d,r9d
.attL20_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL20_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL20_q_d
    inc r9d
    cmp r9d,1024
    jb .attL20_q_t
    inc r8d
    cmp r8d,16
    jb .attL20_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq21_lp:
    cmp ecx,8
    jae .dbgq21_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq21_lp
.dbgq21_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL20_k_h:
    xor r9d,r9d
.attL20_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL20_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL20_k_d
    inc r9d
    cmp r9d,1024
    jb .attL20_k_t
    inc r8d
    cmp r8d,16
    jb .attL20_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk21_lp:
    cmp ecx,8
    jae .dbgk21_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk21_lp
.dbgk21_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL20_v_h:
    xor r9d,r9d
.attL20_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL20_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL20_v_d
    inc r9d
    cmp r9d,1024
    jb .attL20_v_t
    inc r8d
    cmp r8d,16
    jb .attL20_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu21_lp:
    cmp ecx,8
    jae .dbgu21_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu21_lp
.dbgu21_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL20_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi21_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi21_lp:
    cmp ecx,8
    jae .dbgi21_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi21_lp
.dbgi21_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj21_lp:
    cmp ecx,8
    jae .dbgj21_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj21_lp
.dbgj21_dn:
    mov al,10
    call bm_emit_ser
.dbgi21_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip21
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip21:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL20_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL20_slp:
    cmp ecx,8
    jae .attL20_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL20_slp
.attL20_sdone:
    mov al,10
    call bm_emit_ser
.attL20_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs21_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs21_lp:
    cmp ecx,8
    jae .dbgs21_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs21_lp
.dbgs21_dn:
    mov al,10
    call bm_emit_ser
.dbgs21_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL20_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL20_alp:
    cmp ecx,8
    jae .attL20_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL20_alp
.attL20_adone:
    mov al,10
    call bm_emit_ser
.attL20_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL20_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL20_c_h:
    xor r9d,r9d
.attL20_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL20_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL20_c_d
    inc r9d
    cmp r9d,1024
    jb .attL20_c_t
    inc r8d
    cmp r8d,16
    jb .attL20_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL20_tlp:
    cmp ecx,8
    jae .attL20_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL20_tlp
.attL20_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl20_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl20_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL20_rlp:
    cmp ecx,8
    jae .attL20_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL20_rlp
.attL20_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl20_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl20_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL20_nlp:
    cmp ecx,8
    jae .bhL20_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL20_nlp
.bhL20_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl20_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL20_flp:
    cmp ecx,8
    jae .bhL20_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL20_flp
.bhL20_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL20_zlp:
    cmp ecx,8
    jae .bhL20_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL20_zlp
.bhL20_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl20_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL20_dlp:
    cmp ecx,8
    jae .bhL20_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL20_dlp
.bhL20_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL20_glp:
    cmp ecx,8
    jae .bhL20_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL20_glp
.bhL20_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL20_plp:
    cmp ecx,8
    jae .bhL20_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL20_plp
.bhL20_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl20_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL20_elp:
    cmp ecx,8
    jae .bhL20_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL20_elp
.bhL20_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL20_wlp:
    cmp ecx,8
    jae .bhL20_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL20_wlp
.bhL20_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl20_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL20_clp:
    cmp ecx,8
    jae .bhL20_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL20_clp
.bhL20_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL20_blp:
    cmp ecx,8
    jae .bhL20_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL20_blp
.bhL20_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 20 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl21_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl21_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL21:
    cmp ecx,8
    jae .vis_ldoneL21
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL21
.vis_ldoneL21:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL21:
    cmp ecx,8
    jae .vis_l2doneL21
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL21
.vis_l2doneL21:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL21:
    cmp ecx,8
    jae .vis_l3doneL21
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL21
.vis_l3doneL21:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl21_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl21_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl21_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl21_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK22_lp:
    cmp ecx,8
    jae .dbgK22_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK22_lp
.dbgK22_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl21_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl21_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV22_lp:
    cmp ecx,8
    jae .dbgV22_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV22_lp
.dbgV22_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL21:
    cmp ecx,8
    jae .vis_qddoneL21
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL21
.vis_qddoneL21:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL21_q_h:
    xor r9d,r9d
.attL21_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL21_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL21_q_d
    inc r9d
    cmp r9d,1024
    jb .attL21_q_t
    inc r8d
    cmp r8d,16
    jb .attL21_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq22_lp:
    cmp ecx,8
    jae .dbgq22_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq22_lp
.dbgq22_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL21_k_h:
    xor r9d,r9d
.attL21_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL21_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL21_k_d
    inc r9d
    cmp r9d,1024
    jb .attL21_k_t
    inc r8d
    cmp r8d,16
    jb .attL21_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk22_lp:
    cmp ecx,8
    jae .dbgk22_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk22_lp
.dbgk22_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL21_v_h:
    xor r9d,r9d
.attL21_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL21_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL21_v_d
    inc r9d
    cmp r9d,1024
    jb .attL21_v_t
    inc r8d
    cmp r8d,16
    jb .attL21_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu22_lp:
    cmp ecx,8
    jae .dbgu22_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu22_lp
.dbgu22_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL21_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi22_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi22_lp:
    cmp ecx,8
    jae .dbgi22_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi22_lp
.dbgi22_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj22_lp:
    cmp ecx,8
    jae .dbgj22_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj22_lp
.dbgj22_dn:
    mov al,10
    call bm_emit_ser
.dbgi22_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip22
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip22:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL21_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL21_slp:
    cmp ecx,8
    jae .attL21_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL21_slp
.attL21_sdone:
    mov al,10
    call bm_emit_ser
.attL21_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs22_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs22_lp:
    cmp ecx,8
    jae .dbgs22_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs22_lp
.dbgs22_dn:
    mov al,10
    call bm_emit_ser
.dbgs22_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL21_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL21_alp:
    cmp ecx,8
    jae .attL21_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL21_alp
.attL21_adone:
    mov al,10
    call bm_emit_ser
.attL21_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL21_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL21_c_h:
    xor r9d,r9d
.attL21_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL21_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL21_c_d
    inc r9d
    cmp r9d,1024
    jb .attL21_c_t
    inc r8d
    cmp r8d,16
    jb .attL21_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL21_tlp:
    cmp ecx,8
    jae .attL21_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL21_tlp
.attL21_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl21_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl21_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL21_rlp:
    cmp ecx,8
    jae .attL21_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL21_rlp
.attL21_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl21_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl21_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL21_nlp:
    cmp ecx,8
    jae .bhL21_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL21_nlp
.bhL21_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl21_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL21_flp:
    cmp ecx,8
    jae .bhL21_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL21_flp
.bhL21_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL21_zlp:
    cmp ecx,8
    jae .bhL21_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL21_zlp
.bhL21_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl21_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL21_dlp:
    cmp ecx,8
    jae .bhL21_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL21_dlp
.bhL21_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL21_glp:
    cmp ecx,8
    jae .bhL21_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL21_glp
.bhL21_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL21_plp:
    cmp ecx,8
    jae .bhL21_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL21_plp
.bhL21_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl21_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL21_elp:
    cmp ecx,8
    jae .bhL21_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL21_elp
.bhL21_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL21_wlp:
    cmp ecx,8
    jae .bhL21_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL21_wlp
.bhL21_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl21_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL21_clp:
    cmp ecx,8
    jae .bhL21_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL21_clp
.bhL21_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL21_blp:
    cmp ecx,8
    jae .bhL21_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL21_blp
.bhL21_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 21 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl22_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl22_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL22:
    cmp ecx,8
    jae .vis_ldoneL22
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL22
.vis_ldoneL22:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL22:
    cmp ecx,8
    jae .vis_l2doneL22
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL22
.vis_l2doneL22:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL22:
    cmp ecx,8
    jae .vis_l3doneL22
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL22
.vis_l3doneL22:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl22_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl22_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl22_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl22_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK23_lp:
    cmp ecx,8
    jae .dbgK23_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK23_lp
.dbgK23_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl22_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl22_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV23_lp:
    cmp ecx,8
    jae .dbgV23_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV23_lp
.dbgV23_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL22:
    cmp ecx,8
    jae .vis_qddoneL22
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL22
.vis_qddoneL22:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL22_q_h:
    xor r9d,r9d
.attL22_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL22_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL22_q_d
    inc r9d
    cmp r9d,1024
    jb .attL22_q_t
    inc r8d
    cmp r8d,16
    jb .attL22_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq23_lp:
    cmp ecx,8
    jae .dbgq23_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq23_lp
.dbgq23_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL22_k_h:
    xor r9d,r9d
.attL22_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL22_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL22_k_d
    inc r9d
    cmp r9d,1024
    jb .attL22_k_t
    inc r8d
    cmp r8d,16
    jb .attL22_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk23_lp:
    cmp ecx,8
    jae .dbgk23_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk23_lp
.dbgk23_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL22_v_h:
    xor r9d,r9d
.attL22_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL22_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL22_v_d
    inc r9d
    cmp r9d,1024
    jb .attL22_v_t
    inc r8d
    cmp r8d,16
    jb .attL22_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu23_lp:
    cmp ecx,8
    jae .dbgu23_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu23_lp
.dbgu23_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL22_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi23_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi23_lp:
    cmp ecx,8
    jae .dbgi23_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi23_lp
.dbgi23_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj23_lp:
    cmp ecx,8
    jae .dbgj23_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj23_lp
.dbgj23_dn:
    mov al,10
    call bm_emit_ser
.dbgi23_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip23
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip23:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL22_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL22_slp:
    cmp ecx,8
    jae .attL22_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL22_slp
.attL22_sdone:
    mov al,10
    call bm_emit_ser
.attL22_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs23_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs23_lp:
    cmp ecx,8
    jae .dbgs23_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs23_lp
.dbgs23_dn:
    mov al,10
    call bm_emit_ser
.dbgs23_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL22_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL22_alp:
    cmp ecx,8
    jae .attL22_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL22_alp
.attL22_adone:
    mov al,10
    call bm_emit_ser
.attL22_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL22_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL22_c_h:
    xor r9d,r9d
.attL22_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL22_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL22_c_d
    inc r9d
    cmp r9d,1024
    jb .attL22_c_t
    inc r8d
    cmp r8d,16
    jb .attL22_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL22_tlp:
    cmp ecx,8
    jae .attL22_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL22_tlp
.attL22_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl22_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl22_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL22_rlp:
    cmp ecx,8
    jae .attL22_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL22_rlp
.attL22_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl22_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl22_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL22_nlp:
    cmp ecx,8
    jae .bhL22_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL22_nlp
.bhL22_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl22_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL22_flp:
    cmp ecx,8
    jae .bhL22_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL22_flp
.bhL22_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL22_zlp:
    cmp ecx,8
    jae .bhL22_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL22_zlp
.bhL22_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl22_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL22_dlp:
    cmp ecx,8
    jae .bhL22_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL22_dlp
.bhL22_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL22_glp:
    cmp ecx,8
    jae .bhL22_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL22_glp
.bhL22_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL22_plp:
    cmp ecx,8
    jae .bhL22_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL22_plp
.bhL22_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl22_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL22_elp:
    cmp ecx,8
    jae .bhL22_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL22_elp
.bhL22_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL22_wlp:
    cmp ecx,8
    jae .bhL22_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL22_wlp
.bhL22_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl22_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL22_clp:
    cmp ecx,8
    jae .bhL22_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL22_clp
.bhL22_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL22_blp:
    cmp ecx,8
    jae .bhL22_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL22_blp
.bhL22_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 22 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl23_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl23_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL23:
    cmp ecx,8
    jae .vis_ldoneL23
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL23
.vis_ldoneL23:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL23:
    cmp ecx,8
    jae .vis_l2doneL23
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL23
.vis_l2doneL23:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL23:
    cmp ecx,8
    jae .vis_l3doneL23
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL23
.vis_l3doneL23:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl23_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl23_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl23_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl23_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK24_lp:
    cmp ecx,8
    jae .dbgK24_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK24_lp
.dbgK24_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl23_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl23_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV24_lp:
    cmp ecx,8
    jae .dbgV24_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV24_lp
.dbgV24_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL23:
    cmp ecx,8
    jae .vis_qddoneL23
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL23
.vis_qddoneL23:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL23_q_h:
    xor r9d,r9d
.attL23_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL23_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL23_q_d
    inc r9d
    cmp r9d,1024
    jb .attL23_q_t
    inc r8d
    cmp r8d,16
    jb .attL23_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq24_lp:
    cmp ecx,8
    jae .dbgq24_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq24_lp
.dbgq24_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL23_k_h:
    xor r9d,r9d
.attL23_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL23_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL23_k_d
    inc r9d
    cmp r9d,1024
    jb .attL23_k_t
    inc r8d
    cmp r8d,16
    jb .attL23_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk24_lp:
    cmp ecx,8
    jae .dbgk24_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk24_lp
.dbgk24_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL23_v_h:
    xor r9d,r9d
.attL23_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL23_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL23_v_d
    inc r9d
    cmp r9d,1024
    jb .attL23_v_t
    inc r8d
    cmp r8d,16
    jb .attL23_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu24_lp:
    cmp ecx,8
    jae .dbgu24_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu24_lp
.dbgu24_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL23_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi24_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi24_lp:
    cmp ecx,8
    jae .dbgi24_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi24_lp
.dbgi24_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj24_lp:
    cmp ecx,8
    jae .dbgj24_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj24_lp
.dbgj24_dn:
    mov al,10
    call bm_emit_ser
.dbgi24_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip24
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip24:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL23_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL23_slp:
    cmp ecx,8
    jae .attL23_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL23_slp
.attL23_sdone:
    mov al,10
    call bm_emit_ser
.attL23_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs24_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs24_lp:
    cmp ecx,8
    jae .dbgs24_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs24_lp
.dbgs24_dn:
    mov al,10
    call bm_emit_ser
.dbgs24_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL23_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL23_alp:
    cmp ecx,8
    jae .attL23_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL23_alp
.attL23_adone:
    mov al,10
    call bm_emit_ser
.attL23_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL23_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL23_c_h:
    xor r9d,r9d
.attL23_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL23_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL23_c_d
    inc r9d
    cmp r9d,1024
    jb .attL23_c_t
    inc r8d
    cmp r8d,16
    jb .attL23_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL23_tlp:
    cmp ecx,8
    jae .attL23_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL23_tlp
.attL23_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl23_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl23_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL23_rlp:
    cmp ecx,8
    jae .attL23_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL23_rlp
.attL23_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl23_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl23_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL23_nlp:
    cmp ecx,8
    jae .bhL23_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL23_nlp
.bhL23_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl23_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL23_flp:
    cmp ecx,8
    jae .bhL23_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL23_flp
.bhL23_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL23_zlp:
    cmp ecx,8
    jae .bhL23_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL23_zlp
.bhL23_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl23_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL23_dlp:
    cmp ecx,8
    jae .bhL23_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL23_dlp
.bhL23_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL23_glp:
    cmp ecx,8
    jae .bhL23_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL23_glp
.bhL23_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL23_plp:
    cmp ecx,8
    jae .bhL23_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL23_plp
.bhL23_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl23_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL23_elp:
    cmp ecx,8
    jae .bhL23_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL23_elp
.bhL23_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL23_wlp:
    cmp ecx,8
    jae .bhL23_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL23_wlp
.bhL23_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl23_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL23_clp:
    cmp ecx,8
    jae .bhL23_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL23_clp
.bhL23_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL23_blp:
    cmp ecx,8
    jae .bhL23_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL23_blp
.bhL23_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 23 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl24_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl24_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL24:
    cmp ecx,8
    jae .vis_ldoneL24
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL24
.vis_ldoneL24:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL24:
    cmp ecx,8
    jae .vis_l2doneL24
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL24
.vis_l2doneL24:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL24:
    cmp ecx,8
    jae .vis_l3doneL24
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL24
.vis_l3doneL24:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl24_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl24_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl24_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl24_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK25_lp:
    cmp ecx,8
    jae .dbgK25_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK25_lp
.dbgK25_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl24_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl24_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV25_lp:
    cmp ecx,8
    jae .dbgV25_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV25_lp
.dbgV25_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL24:
    cmp ecx,8
    jae .vis_qddoneL24
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL24
.vis_qddoneL24:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL24_q_h:
    xor r9d,r9d
.attL24_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL24_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL24_q_d
    inc r9d
    cmp r9d,1024
    jb .attL24_q_t
    inc r8d
    cmp r8d,16
    jb .attL24_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq25_lp:
    cmp ecx,8
    jae .dbgq25_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq25_lp
.dbgq25_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL24_k_h:
    xor r9d,r9d
.attL24_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL24_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL24_k_d
    inc r9d
    cmp r9d,1024
    jb .attL24_k_t
    inc r8d
    cmp r8d,16
    jb .attL24_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk25_lp:
    cmp ecx,8
    jae .dbgk25_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk25_lp
.dbgk25_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL24_v_h:
    xor r9d,r9d
.attL24_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL24_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL24_v_d
    inc r9d
    cmp r9d,1024
    jb .attL24_v_t
    inc r8d
    cmp r8d,16
    jb .attL24_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu25_lp:
    cmp ecx,8
    jae .dbgu25_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu25_lp
.dbgu25_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL24_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi25_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi25_lp:
    cmp ecx,8
    jae .dbgi25_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi25_lp
.dbgi25_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj25_lp:
    cmp ecx,8
    jae .dbgj25_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj25_lp
.dbgj25_dn:
    mov al,10
    call bm_emit_ser
.dbgi25_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip25
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip25:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL24_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL24_slp:
    cmp ecx,8
    jae .attL24_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL24_slp
.attL24_sdone:
    mov al,10
    call bm_emit_ser
.attL24_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs25_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs25_lp:
    cmp ecx,8
    jae .dbgs25_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs25_lp
.dbgs25_dn:
    mov al,10
    call bm_emit_ser
.dbgs25_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL24_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL24_alp:
    cmp ecx,8
    jae .attL24_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL24_alp
.attL24_adone:
    mov al,10
    call bm_emit_ser
.attL24_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL24_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL24_c_h:
    xor r9d,r9d
.attL24_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL24_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL24_c_d
    inc r9d
    cmp r9d,1024
    jb .attL24_c_t
    inc r8d
    cmp r8d,16
    jb .attL24_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL24_tlp:
    cmp ecx,8
    jae .attL24_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL24_tlp
.attL24_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl24_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl24_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL24_rlp:
    cmp ecx,8
    jae .attL24_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL24_rlp
.attL24_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl24_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl24_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL24_nlp:
    cmp ecx,8
    jae .bhL24_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL24_nlp
.bhL24_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl24_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL24_flp:
    cmp ecx,8
    jae .bhL24_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL24_flp
.bhL24_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL24_zlp:
    cmp ecx,8
    jae .bhL24_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL24_zlp
.bhL24_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl24_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL24_dlp:
    cmp ecx,8
    jae .bhL24_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL24_dlp
.bhL24_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL24_glp:
    cmp ecx,8
    jae .bhL24_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL24_glp
.bhL24_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL24_plp:
    cmp ecx,8
    jae .bhL24_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL24_plp
.bhL24_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl24_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL24_elp:
    cmp ecx,8
    jae .bhL24_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL24_elp
.bhL24_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL24_wlp:
    cmp ecx,8
    jae .bhL24_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL24_wlp
.bhL24_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl24_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL24_clp:
    cmp ecx,8
    jae .bhL24_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL24_clp
.bhL24_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL24_blp:
    cmp ecx,8
    jae .bhL24_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL24_blp
.bhL24_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 24 done ----
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'c'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.tap24_lp:
    cmp ecx,8
    jae .tap24_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .tap24_lp
.tap24_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[vis_tap2]
    mov rsi,[vis_xb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl25_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl25_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL25:
    cmp ecx,8
    jae .vis_ldoneL25
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL25
.vis_ldoneL25:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL25:
    cmp ecx,8
    jae .vis_l2doneL25
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL25
.vis_l2doneL25:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL25:
    cmp ecx,8
    jae .vis_l3doneL25
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL25
.vis_l3doneL25:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl25_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl25_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl25_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl25_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK26_lp:
    cmp ecx,8
    jae .dbgK26_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK26_lp
.dbgK26_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl25_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl25_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV26_lp:
    cmp ecx,8
    jae .dbgV26_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV26_lp
.dbgV26_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL25:
    cmp ecx,8
    jae .vis_qddoneL25
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL25
.vis_qddoneL25:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL25_q_h:
    xor r9d,r9d
.attL25_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL25_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL25_q_d
    inc r9d
    cmp r9d,1024
    jb .attL25_q_t
    inc r8d
    cmp r8d,16
    jb .attL25_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq26_lp:
    cmp ecx,8
    jae .dbgq26_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq26_lp
.dbgq26_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL25_k_h:
    xor r9d,r9d
.attL25_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL25_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL25_k_d
    inc r9d
    cmp r9d,1024
    jb .attL25_k_t
    inc r8d
    cmp r8d,16
    jb .attL25_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk26_lp:
    cmp ecx,8
    jae .dbgk26_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk26_lp
.dbgk26_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL25_v_h:
    xor r9d,r9d
.attL25_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL25_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL25_v_d
    inc r9d
    cmp r9d,1024
    jb .attL25_v_t
    inc r8d
    cmp r8d,16
    jb .attL25_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu26_lp:
    cmp ecx,8
    jae .dbgu26_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu26_lp
.dbgu26_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL25_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi26_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi26_lp:
    cmp ecx,8
    jae .dbgi26_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi26_lp
.dbgi26_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj26_lp:
    cmp ecx,8
    jae .dbgj26_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj26_lp
.dbgj26_dn:
    mov al,10
    call bm_emit_ser
.dbgi26_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip26
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip26:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL25_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL25_slp:
    cmp ecx,8
    jae .attL25_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL25_slp
.attL25_sdone:
    mov al,10
    call bm_emit_ser
.attL25_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs26_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs26_lp:
    cmp ecx,8
    jae .dbgs26_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs26_lp
.dbgs26_dn:
    mov al,10
    call bm_emit_ser
.dbgs26_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL25_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL25_alp:
    cmp ecx,8
    jae .attL25_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL25_alp
.attL25_adone:
    mov al,10
    call bm_emit_ser
.attL25_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL25_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL25_c_h:
    xor r9d,r9d
.attL25_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL25_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL25_c_d
    inc r9d
    cmp r9d,1024
    jb .attL25_c_t
    inc r8d
    cmp r8d,16
    jb .attL25_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL25_tlp:
    cmp ecx,8
    jae .attL25_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL25_tlp
.attL25_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl25_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl25_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL25_rlp:
    cmp ecx,8
    jae .attL25_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL25_rlp
.attL25_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl25_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl25_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL25_nlp:
    cmp ecx,8
    jae .bhL25_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL25_nlp
.bhL25_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl25_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL25_flp:
    cmp ecx,8
    jae .bhL25_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL25_flp
.bhL25_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL25_zlp:
    cmp ecx,8
    jae .bhL25_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL25_zlp
.bhL25_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl25_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL25_dlp:
    cmp ecx,8
    jae .bhL25_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL25_dlp
.bhL25_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL25_glp:
    cmp ecx,8
    jae .bhL25_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL25_glp
.bhL25_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL25_plp:
    cmp ecx,8
    jae .bhL25_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL25_plp
.bhL25_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl25_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL25_elp:
    cmp ecx,8
    jae .bhL25_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL25_elp
.bhL25_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL25_wlp:
    cmp ecx,8
    jae .bhL25_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL25_wlp
.bhL25_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl25_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL25_clp:
    cmp ecx,8
    jae .bhL25_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL25_clp
.bhL25_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL25_blp:
    cmp ecx,8
    jae .bhL25_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL25_blp
.bhL25_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 25 done ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl26_ln1w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl26_ln1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_ldlpL26:
    cmp ecx,8
    jae .vis_ldoneL26
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlpL26
.vis_ldoneL26:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4096
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l2lpL26:
    cmp ecx,8
    jae .vis_l2doneL26
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lpL26
.vis_l2doneL26:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    add rsi,4576
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x4C
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_l3lpL26:
    cmp ecx,8
    jae .vis_l3doneL26
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lpL26
.vis_l3doneL26:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl26_qw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl26_qb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl26_kw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_kb]
    mov [args+0x00],rax
    lea rsi,[k_vl26_kb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_kb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'K'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgK27_lp:
    cmp ecx,8
    jae .dbgK27_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgK27_lp
.dbgK27_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl26_vw]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_vb]
    mov [args+0x00],rax
    lea rsi,[k_vl26_vb]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_vb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'V'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgV27_lp:
    cmp ecx,8
    jae .dbgV27_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgV27_lp
.dbgV27_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlpL26:
    cmp ecx,8
    jae .vis_qddoneL26
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlpL26
.vis_qddoneL26:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL26_q_h:
    xor r9d,r9d
.attL26_q_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL26_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL26_q_d
    inc r9d
    cmp r9d,1024
    jb .attL26_q_t
    inc r8d
    cmp r8d,16
    jb .attL26_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgq27_lp:
    cmp ecx,8
    jae .dbgq27_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgq27_lp
.dbgq27_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,786432
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL26_k_h:
    xor r9d,r9d
.attL26_k_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL26_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL26_k_d
    inc r9d
    cmp r9d,1024
    jb .attL26_k_t
    inc r8d
    cmp r8d,16
    jb .attL26_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kh]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'k'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgk27_lp:
    cmp ecx,8
    jae .dbgk27_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgk27_lp
.dbgk27_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL26_v_h:
    xor r9d,r9d
.attL26_v_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,1152
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    add r12d,eax
    xor r10d,r10d
.attL26_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL26_v_d
    inc r9d
    cmp r9d,1024
    jb .attL26_v_t
    inc r8d
    cmp r8d,16
    jb .attL26_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vt]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'u'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgu27_lp:
    cmp ecx,8
    jae .dbgu27_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgu27_lp
.dbgu27_dn:
    mov al,10
    call bm_emit_ser
    mov qword [vis_hcnt],0
.attL26_hlp:
    mov al,'H'
    call bm_emit_ser
    mov eax,[vis_hcnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_kh]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_qh]
    add rdx,rax
    mov [vis_p2],rdx
    cmp qword [vis_hcnt],0
    jne .dbgi27_skip
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'i'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgi27_lp:
    cmp ecx,8
    jae .dbgi27_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgi27_lp
.dbgi27_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'j'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgj27_lp:
    cmp ecx,8
    jae .dbgj27_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgj27_lp
.dbgj27_dn:
    mov al,10
    call bm_emit_ser
.dbgi27_skip:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_p2]
    mov [args+0x08],rax
    mov rax,[vis_scores]
    mov [args+0x10],rax
    mov dword [args+0x18],1024
    mov dword [args+0x1c],96
    mov dword [args+0x20],384
    mov dword [args+0x24],0
    cmp qword [vis_hcnt],0
    jne .argskip27
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.argskip27:
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,1024
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL26_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL26_slp:
    cmp ecx,8
    jae .attL26_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL26_slp
.attL26_sdone:
    mov al,10
    call bm_emit_ser
.attL26_nos:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_scores]
    mov [args+0x00],rax
    mov dword [args+0x08],1024
    mov dword [args+0x10],1024
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_softmax
    mov esi,1
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .dbgs27_skip
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'s'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgs27_lp:
    cmp ecx,8
    jae .dbgs27_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgs27_lp
.dbgs27_dn:
    mov al,10
    call bm_emit_ser
.dbgs27_skip:
    mov rax,[vis_hcnt]
    mov rdx,rax
    shl rdx,17
    shl rax,18
    add rax,rdx
    mov rdx,[vis_vt]
    add rdx,rax
    mov [vis_p1],rdx
    mov rdx,[vis_attnp]
    add rdx,rax
    mov [vis_p2],rdx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_p1]
    mov [args+0x00],rax
    mov rax,[vis_scores]
    mov [args+0x08],rax
    mov rax,[vis_p2]
    mov [args+0x10],rax
    mov dword [args+0x18],96
    mov dword [args+0x1c],1024
    mov dword [args+0x20],4096
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_f32_4w
    mov esi,96
    call launch_ex
    call flush_graph
    cmp qword [vis_hcnt],0
    jne .attL26_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL26_alp:
    cmp ecx,8
    jae .attL26_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL26_alp
.attL26_adone:
    mov al,10
    call bm_emit_ser
.attL26_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .attL26_hlp
    mov rdi,[stage]
    mov rsi,[vis_attnp]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,1024*1024
    rep stosq
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.attL26_c_h:
    xor r9d,r9d
.attL26_c_t:
    mov eax,r8d
    imul eax,eax,72
    mov r11d,r9d
    imul r11d,r11d,2048
    add r11d,eax
    mov eax,r8d
    imul eax,eax,98304
    mov r12d,r9d
    imul r12d,r12d,96
    add r12d,eax
    xor r10d,r10d
.attL26_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .attL26_c_d
    inc r9d
    cmp r9d,1024
    jb .attL26_c_t
    inc r8d
    cmp r8d,16
    jb .attL26_c_h
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,72*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'T'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL26_tlp:
    cmp ecx,8
    jae .attL26_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL26_tlp
.attL26_tdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vl26_outw]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl26_outb]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'R'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.attL26_rlp:
    cmp ecx,8
    jae .attL26_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .attL26_rlp
.attL26_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_lnb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vl26_ln2w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vl26_ln2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'N'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL26_nlp:
    cmp ecx,8
    jae .bhL26_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL26_nlp
.bhL26_ndone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vl26_fc1w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],4304
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,4304
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'F'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL26_flp:
    cmp ecx,8
    jae .bhL26_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL26_flp
.bhL26_fdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [args+0x28],5120
    mov dword [args+0x30],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Z'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL26_zlp:
    cmp ecx,8
    jae .bhL26_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL26_zlp
.bhL26_zdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vl26_fc1b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov [vis_p1],rax
    mov rdi,[stage]
    mov rsi,[vis_p1]
    mov rdx,4304*4
    call gpu_dma_copy
    sfence
    cld
    mov rsi,[stage]
    mov rdi,[vis_sys]
    mov ecx,2152
    rep movsq
    mov rax,[vis_sys]
    add rax,4304*4
    mov qword [rax],0
    mov qword [rax+8],0
    mov qword [rax+16],0
    mov rax,[vis_sys]
    mov [args+0x08],rax
    mov rax,[vis_fc1b]
    mov [args+0x10],rax
    mov dword [args+0x18],4352
    mov dword [args+0x20],4304
    mov dword [args+0x28],5120
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x00],rax
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'D'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL26_dlp:
    cmp ecx,8
    jae .bhL26_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL26_dlp
.bhL26_ddone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    mov dword [args+0x10],4352
    mov dword [args+0x18],5120
    mov dword [args+0x20],5120
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'G'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL26_glp:
    cmp ecx,8
    jae .bhL26_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL26_glp
.bhL26_gdone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1b]
    add rsi,4304*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'P'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL26_plp:
    cmp ecx,8
    jae .bhL26_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL26_plp
.bhL26_pdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1b]
    mov [args+0x08],rax
    lea rsi,[k_vl26_fc2w]
    mov ecx,17
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,1152
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'E'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL26_elp:
    cmp ecx,8
    jae .bhL26_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL26_elp
.bhL26_edone:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'W'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL26_wlp:
    cmp ecx,8
    jae .bhL26_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL26_wlp
.bhL26_wdone:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vl26_fc2b]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'C'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL26_clp:
    cmp ecx,8
    jae .bhL26_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL26_clp
.bhL26_cdone:
    mov al,10
    call bm_emit_ser
    mov rax,[vis_xb]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x08],rax
    mov rax,[vis_xb]
    mov [args+0x10],rax
    mov dword [args+0x18],1152
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],1152
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'B'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.bhL26_blp:
    cmp ecx,8
    jae .bhL26_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bhL26_blp
.bhL26_bdone:
    mov al,10
    call bm_emit_ser
    ; ---- encoder layer 26 done ----
    mov rdi,[stage]
    mov rsi,[vis_xb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'Y'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.tap26_lp:
    cmp ecx,8
    jae .tap26_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .tap26_lp
.tap26_dn:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b connector: post_ln -> ln_in -> shuffle -> proj -> +pos2d -> gelu(ln_mid) -> fc2 -> ln_out ----
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vis_postln_w]
    mov ecx,9
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vis_postln_b]
    mov ecx,9
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],1152
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'0'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.conn_d0lp:
    cmp ecx,8
    jae .conn_d0dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .conn_d0lp
.conn_d0dn:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x00],rax
    lea rsi,[k_vis_lnin_w]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vis_lnin_b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_lnb]
    mov [args+0x18],rax
    mov dword [args+0x20],1152
    mov dword [args+0x28],2048
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a638e39
    mov dword [grid_y],1024
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_lnb]
    mov rdx,1024*2048*4
    call gpu_dma_copy
    sfence
    mov al,'5'
    call bm_emit_ser
    mov rax,[stage]
    mov eax,[rax+512*8192]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'6'
    call bm_emit_ser
    mov rax,[stage]
    mov eax,[rax+288*8192]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'4'
    call bm_emit_ser
    mov rax,[stage]
    mov eax,[rax+256*8192]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,655360
    rep stosq
    mov rbx,[stage]
    mov r12,[vis_sys]
    xor r13d,r13d
.cshi:
    xor r14d,r14d
.cshj:
    mov rax,r13
    shl rax,4
    add rax,r14
    imul rax,rax,20480
    lea r15,[r12+rax]
    cmp r14d,0
    jne .cshdbg_no
    mov al,'n'
    call bm_emit_ser
    mov eax,r13d
    call eng_hex32
    mov al,'R'
    call bm_emit_ser
    mov eax,r15d
    call eng_hex32
    mov al,'p'
    call bm_emit_ser
    mov eax,[vis_sys]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.cshdbg_no:
    mov rax,r13
    shl rax,6
    lea rcx,[r14+r14]
    add rax,rcx
    mov [vis_p1],rax
    xor r10d,r10d
.cshk:
    mov ecx,r10d
    and ecx,1
    mov edx,r10d
    shr edx,1
    shl edx,5
    add ecx,edx
    mov rax,[vis_p1]
    add rax,rcx
    shl rax,13
    lea rsi,[rbx+rax]
    mov eax,r10d
    imul eax,eax,4608
    lea rdi,[r15+rax]
    xor edx,edx
.cshcp:
    mov rax,[rsi+rdx]
    mov [rdi+rdx],rax
    add rdx,8
    cmp rdx,4608
    jb .cshcp
    inc r10d
    cmp r10d,4
    jb .cshk
    inc r14d
    cmp r14d,16
    jb .cshj
    inc r13d
    cmp r13d,16
    jb .cshi
    mov al,'d'
    call bm_emit_ser
    mov rax,[vis_sys]
    mov eax,[rax+64*5120*4]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'e'
    call bm_emit_ser
    mov rax,[vis_sys]
    mov eax,[rax+64*5120+2304*4]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'g'
    call bm_emit_ser
    mov rax,[vis_sys]
    mov eax,[rax+128*5120*4]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'h'
    call bm_emit_ser
    mov rax,[vis_sys]
    mov eax,[rax+2048*4]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'l'
    call bm_emit_ser
    mov rax,[vis_sys]
    mov eax,[rax+5120*4]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'M'
    call bm_emit_ser
    mov rax,[vis_sys]
    mov eax,[rax+128*5120+1152*4]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,256*5120*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'1'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.conn_d1lp:
    cmp ecx,8
    jae .conn_d1dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .conn_d1lp
.conn_d1dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,5120*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'8'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgc8_lp:
    cmp ecx,8
    jae .dbgc8_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgc8_lp
.dbgc8_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,2048*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'M'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgcM_lp:
    cmp ecx,8
    jae .dbgcM_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgcM_lp
.dbgcM_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_attnpad]
    add rsi,128*5120*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'O'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgcO_lp:
    cmp ecx,8
    jae .dbgcO_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgcO_lp
.dbgcO_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'f'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgcf_lp:
    cmp ecx,8
    jae .dbgcf_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgcf_lp
.dbgcf_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_vis_cproj_w]
    mov ecx,16
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov al,'x'
    call bm_emit_ser
    mov eax,[args+0]
    call eng_hex32
    mov eax,[args+0]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'y'
    call bm_emit_ser
    mov eax,[args+8]
    call eng_hex32
    mov eax,[args+8]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'z'
    call bm_emit_ser
    mov eax,[args+16]
    call eng_hex32
    mov eax,[args+16]
    shr rax,32
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov al,'w'
    call bm_emit_ser
    mov eax,[args+0x18]
    call eng_hex32
    mov eax,[args+0x20]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,2048
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_tva]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'9'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgc9_lp:
    cmp ecx,8
    jae .dbgc9_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgc9_lp
.dbgc9_dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'2'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.conn_d2lp:
    cmp ecx,8
    jae .conn_d2dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .conn_d2lp
.conn_d2dn:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vis_pos2d]
    mov ecx,10
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],2048
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_add
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'3'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.conn_d3lp:
    cmp ecx,8
    jae .conn_d3dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .conn_d3lp
.conn_d3dn:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_vis_lnmid_w]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vis_lnmid_b]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_fc1t]
    mov [args+0x18],rax
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a000000
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'g'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.dbgcg_lp:
    cmp ecx,8
    jae .dbgcg_dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .dbgcg_lp
.dbgcg_dn:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x08],rax
    mov dword [args+0x10],2048
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu_erf
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_fc1t]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'4'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.conn_d4lp:
    cmp ecx,8
    jae .conn_d4dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .conn_d4lp
.conn_d4dn:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x08],rax
    lea rsi,[k_vis_cfc2_w]
    mov ecx,15
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,2048
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'5'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.conn_d5lp:
    cmp ecx,8
    jae .conn_d5dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .conn_d5lp
.conn_d5dn:
    mov al,10
    call bm_emit_ser
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_vis_lnout_w]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vis_lnout_b]
    mov ecx,13
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_qb]
    mov [args+0x18],rax
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],2048
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x3a000000
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'6'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.conn_d6lp:
    cmp ecx,8
    jae .conn_d6dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .conn_d6lp
.conn_d6dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[stage]
    mov rsi,[vis_qb]
    add rsi,255*2048*4
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'7'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.conn_d7lp:
    cmp ecx,8
    jae .conn_d7dn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .conn_d7lp
.conn_d7dn:
    mov al,10
    call bm_emit_ser
    mov rdi,[vis_imgfeat]
    mov rsi,[vis_qb]
    mov rdx,256*2048*4
    call gpu_dma_copy
    sfence
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_imgfeat]
    mov [args+0x00],rax
    mov rax,[vis_zero]
    mov [args+0x08],rax
    mov rax,[vis_imgfeat]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0x41400000
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov byte [g_img_inject],1
    ; ---- DeepStack merger 0 (tap layer 8) ----
    mov rdi,[stage]
    mov rsi,[vis_tap0]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,655360
    rep stosq
    mov rbx,[stage]
    mov r12,[vis_sys]
    xor r13d,r13d
.dsm0shi:
    xor r14d,r14d
.dsm0shj:
    mov rax,r13
    shl rax,4
    add rax,r14
    imul rax,rax,20480
    lea r15,[r12+rax]
    mov rax,r13
    shl rax,6
    lea rcx,[r14+r14]
    add rax,rcx
    mov [vis_p1],rax
    xor r10d,r10d
.dsm0shk:
    mov ecx,r10d
    and ecx,1
    mov edx,r10d
    shr edx,1
    shl edx,5
    add ecx,edx
    mov rax,[vis_p1]
    add rax,rcx
    imul rax,rax,4608
    lea rsi,[rbx+rax]
    mov eax,r10d
    imul eax,eax,4608
    lea rdi,[r15+rax]
    xor edx,edx
.dsm0scp:
    mov rax,[rsi+rdx]
    mov [rdi+rdx],rax
    add rdx,8
    cmp rdx,4608
    jb .dsm0scp
    inc r10d
    cmp r10d,4
    jb .dsm0shk
    inc r14d
    cmp r14d,16
    jb .dsm0shj
    inc r13d
    cmp r13d,16
    jb .dsm0shi
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,256*5120*4
    call gpu_dma_copy
    sfence
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x00],rax
    lea rsi,[k_ds0_lnw]
    mov ecx,9
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_ds0_lnb]
    mov ecx,9
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_attnpad]
    mov [args+0x18],rax
    mov dword [args+0x20],4608
    mov dword [args+0x28],5120
    mov dword [args+0x30],5120
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x39638e39
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_ds0_l1w]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,2048
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_ds0_l1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x08],rax
    mov dword [args+0x10],2048
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu_erf
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x08],rax
    lea rsi,[k_ds0_l2w]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,2048
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_ds0_l2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[vis_dsout0]
    mov rsi,[vis_qb]
    mov rdx,256*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'o'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.ds0dlp:
    cmp ecx,8
    jae .ds0ddn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ds0dlp
.ds0ddn:
    mov al,10
    call bm_emit_ser
    ; ---- DeepStack merger 1 (tap layer 16) ----
    mov rdi,[stage]
    mov rsi,[vis_tap1]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,655360
    rep stosq
    mov rbx,[stage]
    mov r12,[vis_sys]
    xor r13d,r13d
.dsm1shi:
    xor r14d,r14d
.dsm1shj:
    mov rax,r13
    shl rax,4
    add rax,r14
    imul rax,rax,20480
    lea r15,[r12+rax]
    mov rax,r13
    shl rax,6
    lea rcx,[r14+r14]
    add rax,rcx
    mov [vis_p1],rax
    xor r10d,r10d
.dsm1shk:
    mov ecx,r10d
    and ecx,1
    mov edx,r10d
    shr edx,1
    shl edx,5
    add ecx,edx
    mov rax,[vis_p1]
    add rax,rcx
    imul rax,rax,4608
    lea rsi,[rbx+rax]
    mov eax,r10d
    imul eax,eax,4608
    lea rdi,[r15+rax]
    xor edx,edx
.dsm1scp:
    mov rax,[rsi+rdx]
    mov [rdi+rdx],rax
    add rdx,8
    cmp rdx,4608
    jb .dsm1scp
    inc r10d
    cmp r10d,4
    jb .dsm1shk
    inc r14d
    cmp r14d,16
    jb .dsm1shj
    inc r13d
    cmp r13d,16
    jb .dsm1shi
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,256*5120*4
    call gpu_dma_copy
    sfence
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x00],rax
    lea rsi,[k_ds1_lnw]
    mov ecx,9
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_ds1_lnb]
    mov ecx,9
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_attnpad]
    mov [args+0x18],rax
    mov dword [args+0x20],4608
    mov dword [args+0x28],5120
    mov dword [args+0x30],5120
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x39638e39
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_ds1_l1w]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,2048
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_ds1_l1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x08],rax
    mov dword [args+0x10],2048
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu_erf
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x08],rax
    lea rsi,[k_ds1_l2w]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,2048
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_ds1_l2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[vis_dsout1]
    mov rsi,[vis_qb]
    mov rdx,256*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'p'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.ds1dlp:
    cmp ecx,8
    jae .ds1ddn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ds1dlp
.ds1ddn:
    mov al,10
    call bm_emit_ser
    ; ---- DeepStack merger 2 (tap layer 24) ----
    mov rdi,[stage]
    mov rsi,[vis_tap2]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    cld
    mov rdi,[vis_sys]
    xor eax,eax
    mov ecx,655360
    rep stosq
    mov rbx,[stage]
    mov r12,[vis_sys]
    xor r13d,r13d
.dsm2shi:
    xor r14d,r14d
.dsm2shj:
    mov rax,r13
    shl rax,4
    add rax,r14
    imul rax,rax,20480
    lea r15,[r12+rax]
    mov rax,r13
    shl rax,6
    lea rcx,[r14+r14]
    add rax,rcx
    mov [vis_p1],rax
    xor r10d,r10d
.dsm2shk:
    mov ecx,r10d
    and ecx,1
    mov edx,r10d
    shr edx,1
    shl edx,5
    add ecx,edx
    mov rax,[vis_p1]
    add rax,rcx
    imul rax,rax,4608
    lea rsi,[rbx+rax]
    mov eax,r10d
    imul eax,eax,4608
    lea rdi,[r15+rax]
    xor edx,edx
.dsm2scp:
    mov rax,[rsi+rdx]
    mov [rdi+rdx],rax
    add rdx,8
    cmp rdx,4608
    jb .dsm2scp
    inc r10d
    cmp r10d,4
    jb .dsm2shk
    inc r14d
    cmp r14d,16
    jb .dsm2shj
    inc r13d
    cmp r13d,16
    jb .dsm2shi
    mov rdi,[vis_attnpad]
    mov rsi,[vis_sys]
    mov rdx,256*5120*4
    call gpu_dma_copy
    sfence
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x00],rax
    lea rsi,[k_ds2_lnw]
    mov ecx,9
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_ds2_lnb]
    mov ecx,9
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x10],rax
    mov rax,[vis_attnpad]
    mov [args+0x18],rax
    mov dword [args+0x20],4608
    mov dword [args+0x28],5120
    mov dword [args+0x30],5120
    mov dword [args+0x38],0x358637bd
    mov dword [args+0x40],0x39638e39
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_ln
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_attnpad]
    mov [args+0x08],rax
    lea rsi,[k_ds2_l1w]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x1c],5120
    mov dword [args+0x20],5440
    mov dword [args+0x24],0
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,2048
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    lea rsi,[k_ds2_l1b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_fc1t]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x00],rax
    mov rax,[vis_fc1t]
    mov [args+0x08],rax
    mov dword [args+0x10],2048
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_gelu_erf
    mov esi,1
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_fc1t]
    mov [args+0x08],rax
    lea rsi,[k_ds2_l2w]
    mov ecx,14
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x00],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2176
    mov dword [args+0x24],0
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_4w
    mov esi,2048
    call launch_ex
    call flush_graph
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_qb]
    mov [args+0x00],rax
    lea rsi,[k_ds2_l2b]
    mov ecx,12
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    mov rax,[vis_qb]
    mov [args+0x10],rax
    mov dword [args+0x18],2048
    mov dword [args+0x20],2048
    mov dword [args+0x28],2048
    mov dword [args+0x30],0x3f800000
    mov dword [grid_y],256
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_vit_bias
    mov esi,1
    call launch_ex
    call flush_graph
    mov rdi,[vis_dsout2]
    mov rsi,[vis_qb]
    mov rdx,256*2048*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'q'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.ds2dlp:
    cmp ecx,8
    jae .ds2ddn
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ds2dlp
.ds2ddn:
    mov al,10
    call bm_emit_ser
    jmp .vis_restore
.vis_notfound:
    mov al,'!'
    call bm_emit_ser
    mov al,10
    call bm_emit_ser
.vis_restore:
    mov rax,[bm_env_ptr]
    cmp qword [rax+ENV_BLOB_READ],0
    jne .vis_restore_blob
    mov rax,[prim_file_base]
    mov [file_base],rax
    mov rax,[prim_file_end]
    mov [file_end],rax
    jmp .vis_restore_parse
.vis_restore_blob:
    xor edi,edi
    xor esi,esi
    mov rdx,[blob_win]
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_GGUF_SIZE]
    cmp rcx,BLOB_WINDOW_BYTES
    jbe .vrsz
    mov ecx,BLOB_WINDOW_BYTES
.vrsz:
    call bm_blob_read
    mov rax,[blob_win]
    mov [file_base],rax
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_GGUF_SIZE]
    add rax,[blob_win]
    mov [file_end],rax
.vis_restore_parse:
    call gg_parse_at
    call graph_init
    call tokenizer_init
    call tok_tr_refresh
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Cohere Transcribe 2.0 frontend test (P4 slice 2): synthetic signal ->
; preemphasis -> STFT(512,hann400 centered, hop160) -> power -> mel fb ->
; log -> per-bin normalize. Dumps mel rows 0/50 (M0/M50 + 8x hex32) then halts.
; Reference: tests/ref_cohere_hw.py (identical signal + math).
; ============================================================================
section .rodata
align 4
k_coh_2cos: dd 0x3ffc3020
k_coh_sin1: dd 0x3e300e2f
k_coh_s03: dd 0x3e99999a
k_coh_s02: dd 0x3e4ccccd
k_coh_preemph: dd 0x3f7851ec
k_coh_eps: dd 0x3727c5ac
k_coh_rmseps: dd 0x2f8637bd
k_coh_guard: dd 0x33800000
k_coh_inv100: dd 0x3c23d70a
k_coh_inv99: dd 0x3c257eb5
k_coh_inv16384: dd 0x38800000
k_coh_one: dd 0x3f800000
k_coh_half: dd 0x3f000000
k_coh_negone: dd 0xbf800000
k_coh_128f: dd 0x43000000
k_coh_ln2f: dd 0x3f317218
k_coh_log2e: dd 0x3fb8aa3b
k_coh_inv80: dd 0x3c4ccccd
k_coh_negln10000: dd 0xc1135d8e
k_coh_scale160: dd 0x3da1e89b
k_coh_160f: dd 0x43200000
k_coh_neginf: dd 0xff800000
k_ce7: dd 0x39500d01
k_ce6: dd 0x3ab60b61
k_ce5: dd 0x3c088889
k_ce4: dd 0x3d2aaaab
k_ce3: dd 0x3e2aaaab
k_ce2: dd 0x3f000000
k_coh_fb_name: db 'mel_fb',0
k_coh_win_name: db 'mel_window',0
k_coh_tw_name: db 'fft_tw',0
k_coh_conv0w: db 'subsample.conv0.weight',0
k_coh_conv0b: db 'subsample.conv0.bias',0
k_coh_dw1w: db 'subsample.dw1.weight',0
k_coh_dw1b: db 'subsample.dw1.bias',0
k_coh_dw2w: db 'subsample.dw2.weight',0
k_coh_dw2b: db 'subsample.dw2.bias',0
k_coh_pw1w: db 'subsample.pw1.weight',0
k_coh_pw1b: db 'subsample.pw1.bias',0
k_coh_pw2w: db 'subsample.pw2.weight',0
k_coh_pw2b: db 'subsample.pw2.bias',0
k_coh_outw: db 'subsample.out.weight',0
k_coh_outb: db 'subsample.out.bias',0
k_coh_ff1gw: db 'enc.0.ff1.gate.weight',0
k_coh_ff1uw: db 'enc.0.ff1.up.weight',0
k_coh_ff1dw: db 'enc.0.ff1.down.weight',0
k_coh_ff1gb: db 'enc.0.ff1.gate.bias',0
k_coh_ff1ub: db 'enc.0.ff1.up.bias',0
k_coh_ff1db: db 'enc.0.ff1.down.bias',0
k_coh_nff1w: db 'enc.0.norm_ff1.weight',0
k_coh_nattw: db 'enc.0.norm_attn.weight',0
k_coh_attqw: db 'enc.0.attn.q.weight',0
k_coh_attkw: db 'enc.0.attn.k.weight',0
k_coh_attvw: db 'enc.0.attn.v.weight',0
k_coh_attow: db 'enc.0.attn.o.weight',0
k_coh_attob: db 'enc.0.attn.o.bias',0
k_coh_qnormw: db 'enc.0.attn.q_norm.weight',0
k_coh_knormw: db 'enc.0.attn.k_norm.weight',0
k_coh_nconvw: db 'enc.0.norm_conv.weight',0
k_coh_epw1w: db 'enc.0.conv.pw1.weight',0
k_coh_epw1b: db 'enc.0.conv.pw1.bias',0
k_coh_epw2w: db 'enc.0.conv.pw2.weight',0
k_coh_epw2b: db 'enc.0.conv.pw2.bias',0
k_coh_dww: db 'enc.0.conv.dw.weight',0
k_coh_dwb: db 'enc.0.conv.dw.bias',0
k_coh_nff2w: db 'enc.0.norm_ff2.weight',0
k_coh_ff2gw: db 'enc.0.ff2.gate.weight',0
k_coh_ff2gb: db 'enc.0.ff2.gate.bias',0
k_coh_ff2uw: db 'enc.0.ff2.up.weight',0
k_coh_ff2ub: db 'enc.0.ff2.up.bias',0
k_coh_ff2dw: db 'enc.0.ff2.down.weight',0
k_coh_ff2db: db 'enc.0.ff2.down.bias',0
k_suf_ff1gw: db '.ff1.gate.weight',0
k_suf_ff1uw: db '.ff1.up.weight',0
k_suf_ff1dw: db '.ff1.down.weight',0
k_suf_ff1gb: db '.ff1.gate.bias',0
k_suf_ff1ub: db '.ff1.up.bias',0
k_suf_ff1db: db '.ff1.down.bias',0
k_suf_nff1w: db '.norm_ff1.weight',0
k_suf_nattw: db '.norm_attn.weight',0
k_suf_attqw: db '.attn.q.weight',0
k_suf_attkw: db '.attn.k.weight',0
k_suf_attvw: db '.attn.v.weight',0
k_suf_attow: db '.attn.o.weight',0
k_suf_attob: db '.attn.o.bias',0
k_suf_qnormw: db '.attn.q_norm.weight',0
k_suf_knormw: db '.attn.k_norm.weight',0
k_suf_nconvw: db '.norm_conv.weight',0
k_suf_epw1w: db '.conv.pw1.weight',0
k_suf_epw1b: db '.conv.pw1.bias',0
k_suf_epw2w: db '.conv.pw2.weight',0
k_suf_epw2b: db '.conv.pw2.bias',0
k_suf_dww: db '.conv.dw.weight',0
k_suf_dwb: db '.conv.dw.bias',0
k_suf_nff2w: db '.norm_ff2.weight',0
k_suf_ff2gw: db '.ff2.gate.weight',0
k_suf_ff2gb: db '.ff2.gate.bias',0
k_suf_ff2uw: db '.ff2.up.weight',0
k_suf_ff2ub: db '.ff2.up.bias',0
k_suf_ff2dw: db '.ff2.down.weight',0
k_suf_ff2db: db '.ff2.down.bias',0
k_coh_encfnw: db 'enc.final_norm.weight',0
k_coh_bridgew: db 'dec.bridge.weight',0
k_coh_ckw0: db 'dec.0.cross_attn.k.weight',0
k_coh_cknw0: db 'dec.0.cross_attn.k_norm.weight',0
section .text
cohere_entry:
    cld
    push rbx
    push r12
    push r13
    push r14
    push r15
    ; resolve tensor data pointers (RAM-mode file_base)
    lea rdi,[k_coh_fb_name]
    call gg_tensor
    mov rax,[rax+tensor.offset]
    add rax,[data_base]
    mov [coh_fb_ptr],rax
    lea rdi,[k_coh_win_name]
    call gg_tensor
    mov rax,[rax+tensor.offset]
    add rax,[data_base]
    mov [coh_win_ptr],rax
    lea rdi,[k_coh_tw_name]
    call gg_tensor
    mov rax,[rax+tensor.offset]
    add rax,[data_base]
    mov [coh_tw_ptr],rax
    mov al,'F'
    call bm_emit_ser
    mov rax,[coh_fb_ptr]
    mov eax,[rax]
    call eng_hex32
    mov rax,[coh_fb_ptr]
    mov eax,[rax+4]
    call eng_hex32
    mov al,'V'
    call bm_emit_ser
    mov rax,[coh_win_ptr]
    mov eax,[rax]
    call eng_hex32
    mov rax,[coh_win_ptr]
    mov eax,[rax+4]
    call eng_hex32
    mov al,'T'
    call bm_emit_ser
    mov rax,[coh_tw_ptr]
    mov eax,[rax]
    call eng_hex32
    mov rax,[coh_tw_ptr]
    mov eax,[rax+4]
    call eng_hex32
    mov rax,[coh_tw_ptr]
    mov eax,[rax+8]
    call eng_hex32
    ; ---- signal gen: LCG + sine recurrence (f32, matches ref exactly) ----
    lea r15,[coh_sig]
    mov eax,0x12345678
    xorps xmm1,xmm1
    xorps xmm2,xmm2
    xorps xmm3,xmm3
    movss xmm3,[k_coh_sin1]
    movss xmm4,[k_coh_s03]
    movss xmm5,[k_coh_s02]
    movss xmm6,[k_coh_inv16384]
    movss xmm7,[k_coh_one]
    movss xmm0,[k_coh_2cos]
    xor r13d,r13d
.coh_gen_lp:
    cmp r13d,0
    je .coh_gen_mix
    cmp r13d,1
    je .coh_gen_s1
    movaps xmm14,xmm2
    mulss xmm14,xmm0
    subss xmm14,xmm1
    movaps xmm1,xmm2
    movaps xmm2,xmm14
    jmp .coh_gen_mix
.coh_gen_s1:
    movaps xmm1,xmm2
    movaps xmm2,xmm3
.coh_gen_mix:
    imul eax,1664525
    add eax,1013904223
    mov edx,eax
    shr edx,16
    and edx,0x7fff
    cvtsi2ss xmm8,edx
    mulss xmm8,xmm6
    subss xmm8,xmm7
    movaps xmm9,xmm2
    mulss xmm9,xmm4
    mulss xmm8,xmm5
    addss xmm9,xmm8
    movss [r15+r13*4],xmm9
    inc r13d
    cmp r13d,16000
    jb .coh_gen_lp
    ; ---- preemphasis backward: sig[n] -= 0.97*sig[n-1] ----
    mov ecx,15999
.coh_pe_lp:
    movss xmm0,[r15+rcx*4]
    movss xmm1,[r15+rcx*4-4]
    mulss xmm1,[k_coh_preemph]
    subss xmm0,xmm1
    movss [r15+rcx*4],xmm0
    dec ecx
    jnz .coh_pe_lp
    ; ---- frames: FFT + power + mel ----
    mov dword [coh_frm],0
.coh_frame_lp:
    cld
    lea rdi,[coh_re]
    xor eax,eax
    mov ecx,1024
    rep stosd
    mov eax,[coh_frm]
    imul eax,160
    mov r12d,eax            ; frame start (padded coords offset -256 applied per sample)
    xor ecx,ecx             ; i
.coh_ld_lp:
    cmp ecx,512
    jae .coh_fft
    mov eax,r12d
    add eax,ecx
    sub eax,256
    xorps xmm0,xmm0
    cmp eax,0
    jl .coh_ld_st
    cmp eax,16000
    jae .coh_ld_st
    movss xmm0,[r15+rax*4]
    cmp ecx,56
    jb .coh_ld_st
    cmp ecx,456
    jae .coh_ld_st
    mov edx,ecx
    sub edx,56
    mov rax,[coh_win_ptr]
    mulss xmm0,[rax+rdx*4]
.coh_ld_st:
    movss [coh_re+rcx*4],xmm0
    inc ecx
    jmp .coh_ld_lp
.coh_fft:
    ; bit-reversal permutation (9-bit)
    xor ebx,ebx
.coh_br_lp:
    mov r8d,ebx
    xor edx,edx
    mov r9d,9
.coh_br_bit:
    shl edx,1
    mov r10d,r8d
    and r10d,1
    add edx,r10d
    shr r8d,1
    dec r9d
    jnz .coh_br_bit
    cmp ebx,edx
    jae .coh_br_nx
    movss xmm0,[coh_re+rbx*4]
    movss xmm1,[coh_re+rdx*4]
    movss [coh_re+rbx*4],xmm1
    movss [coh_re+rdx*4],xmm0
    movss xmm0,[coh_im+rbx*4]
    movss xmm1,[coh_im+rdx*4]
    movss [coh_im+rbx*4],xmm1
    movss [coh_im+rdx*4],xmm0
.coh_br_nx:
    inc ebx
    cmp ebx,512
    jb .coh_br_lp
    ; stages len=2..512
    mov r13d,2
.coh_stg_lp:
    cmp r13d,512
    ja .coh_pow
    mov r9d,r13d
    shr r9d,1               ; half
    mov eax,512
    xor edx,edx
    div r13d                ; eax = step
    mov r10d,eax
    xor r14d,r14d           ; base
.coh_base_lp:
    xor r11d,r11d           ; k
.coh_k_lp:
    cmp r11d,r9d
    jae .coh_base_nx
    mov eax,r11d
    imul eax,r10d
    shl eax,3               ; tw index *8 bytes (interleaved cos,sin f32 pairs: k*step*2 floats *4)
    mov edx,eax
    mov rax,[coh_tw_ptr]
    movss xmm12,[rax+rdx]
    movss xmm13,[rax+rdx+4]
    mov eax,r14d
    add eax,r11d            ; a
    mov edx,eax
    add edx,r9d             ; b
    movss xmm3,[coh_re+rax*4]
    movss xmm4,[coh_im+rax*4]
    movss xmm5,[coh_re+rdx*4]
    movss xmm6,[coh_im+rdx*4]
    movaps xmm7,xmm5
    mulss xmm7,xmm12
    movaps xmm8,xmm6
    mulss xmm8,xmm13
    subss xmm7,xmm8         ; vr
    movaps xmm8,xmm5
    mulss xmm8,xmm13
    movaps xmm9,xmm6
    mulss xmm9,xmm12
    addss xmm8,xmm9         ; vi
    movss xmm10,xmm3
    addss xmm10,xmm7
    movss [coh_re+rax*4],xmm10
    movss xmm10,xmm4
    addss xmm10,xmm8
    movss [coh_im+rax*4],xmm10
    movss xmm10,xmm3
    subss xmm10,xmm7
    movss [coh_re+rdx*4],xmm10
    movss xmm10,xmm4
    subss xmm10,xmm8
    movss [coh_im+rdx*4],xmm10
    inc r11d
    jmp .coh_k_lp
.coh_base_nx:
    add r14d,r13d
    cmp r14d,512
    jb .coh_base_lp
    shl r13d,1
    jmp .coh_stg_lp
.coh_pow:
    xor ecx,ecx
.coh_pw_lp:
    cmp ecx,257
    jae .coh_mel
    movss xmm0,[coh_re+rcx*4]
    movss xmm1,[coh_im+rcx*4]
    mulss xmm0,xmm0
    mulss xmm1,xmm1
    addss xmm0,xmm1
    movss [coh_pow+rcx*4],xmm0
    inc ecx
    jmp .coh_pw_lp
.coh_mel:
    xor r13d,r13d
.coh_mel_lp:
    cmp r13d,128
    jae .coh_fr_nx
    xorps xmm0,xmm0
    mov edx,r13d
    imul edx,257*4
    mov r8,[coh_fb_ptr]
    add r8,rdx
    xor ecx,ecx
.coh_mel_k:
    cmp ecx,257
    jae .coh_mel_st
    movss xmm1,[r8+rcx*4]
    mulss xmm1,[coh_pow+rcx*4]
    addss xmm0,xmm1
    inc ecx
    jmp .coh_mel_k
.coh_mel_st:
    mov eax,[coh_frm]
    shl eax,7
    add rax,r13
    movss [coh_mel+rax*4],xmm0
    inc r13d
    jmp .coh_mel_lp
.coh_fr_nx:
    inc dword [coh_frm]
    cmp dword [coh_frm],101
    jb .coh_frame_lp
    ; ---- log(x + 2^-24) via x87 fyl2x ----
    lea r12,[coh_mel]
    mov ecx,101*128
.coh_lg_lp:
    movss xmm0,[r12]
    addss xmm0,[k_coh_guard]
    movss [coh_tmp],xmm0
    fldln2
    fld dword [coh_tmp]
    fyl2x
    fstp dword [r12]
    add r12,4
    dec ecx
    jnz .coh_lg_lp
    ; ---- per-bin mean/var over valid frames 0..99, store denom ----
    xor r13d,r13d
.coh_nm_lp:
    cmp r13d,128
    jae .coh_nm_done
    xorps xmm0,xmm0
    xor ecx,ecx
.coh_nm_sum:
    cmp ecx,100
    jae .coh_nm_mean
    mov eax,ecx
    shl eax,7
    add rax,r13
    addss xmm0,[coh_mel+rax*4]
    inc ecx
    jmp .coh_nm_sum
.coh_nm_mean:
    mulss xmm0,[k_coh_inv100]
    movss [coh_mean+r13*4],xmm0
    xorps xmm1,xmm1
    xor ecx,ecx
.coh_nm_var:
    cmp ecx,100
    jae .coh_nm_vfin
    mov eax,ecx
    shl eax,7
    add rax,r13
    movss xmm2,[coh_mel+rax*4]
    subss xmm2,xmm0
    mulss xmm2,xmm2
    addss xmm1,xmm2
    inc ecx
    jmp .coh_nm_var
.coh_nm_vfin:
    mulss xmm1,[k_coh_inv99]
    sqrtss xmm1,xmm1
    addss xmm1,[k_coh_eps]
    movss [coh_var+r13*4],xmm1
    inc r13d
    jmp .coh_nm_lp
.coh_nm_done:
    ; apply normalize to valid frames; zero frame 100
    xor r13d,r13d
.coh_ap_lp:
    cmp r13d,100
    jae .coh_ap_z
    xor ecx,ecx
.coh_ap_k:
    cmp ecx,128
    jae .coh_ap_nx
    mov eax,r13d
    shl eax,7
    add rax,rcx
    movss xmm0,[coh_mel+rax*4]
    subss xmm0,[coh_mean+rcx*4]
    divss xmm0,[coh_var+rcx*4]
    movss [coh_mel+rax*4],xmm0
    inc ecx
    jmp .coh_ap_k
.coh_ap_nx:
    inc r13d
    jmp .coh_ap_lp
.coh_ap_z:
    cld
    lea rdi,[coh_mel+100*128*4]
    xor eax,eax
    mov ecx,128
    rep stosd
    ; ---- dumps ----
    mov al,'M'
    call bm_emit_ser
    xor ecx,ecx
.coh_dp0:
    cmp ecx,8
    jae .coh_dp1
    mov eax,[coh_mel+rcx*4]
    call eng_hex32
    inc ecx
    jmp .coh_dp0
.coh_dp1:
    mov al,'M'
    call bm_emit_ser
    mov al,'5'
    call bm_emit_ser
    xor ecx,ecx
.coh_dp2:
    cmp ecx,8
    jae .ss_start
    mov eax,6400
    add rax,rcx
    mov eax,[coh_mel+rax*4]
    call eng_hex32
    inc ecx
    jmp .coh_dp2
.ss_start:
    ; ================= subsampler (P4 slice 2b) =================
    ; GPU-init subset (mirrors device_init; cohere path skips text init)
    call gpu_init
    test rax,rax
    js fail_gpu
    mov edi,1048576
    mov esi,1|2|8
    call alloc_checked
    mov [ctrl],rax
    mov edi,4<<20
    mov esi,2|8|16
    call alloc_checked
    mov [qmd_pool],rax
    mov edi,2<<20
    mov esi,2|8|16
    call alloc_checked
    mov [dec_pool],rax
    mov edi,sass_end
    sub edi,sass_begin
    add edi,4096
    mov esi,2|16
    call alloc_checked
    mov [program],rax
    mov rdi,rax
    mov esi,sass_begin
    mov ecx,sass_end
    sub ecx,esi
    rep movsb
    sfence
    mov edi,16<<20
    mov esi,2|16
    call alloc_checked
    mov [stage],rax
    ; buffers (sysmem coherent; alloc_checked zero-fills)
    mov rdi,256*51*64*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_bufA],rax
    mov rdi,832*1024*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_bufT],rax
    mov rdi,832*1024*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_bufP],rax
    mov rdi,13*1280*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_enc_ptr],rax
    ; resolve RAM tensor pointers
    lea rdi,[k_coh_conv0w]
    call coh_ram_ptr
    mov [coh_p_conv0w],rax
    lea rdi,[k_coh_conv0b]
    call coh_ram_ptr
    mov [coh_p_conv0b],rax
    lea rdi,[k_coh_dw1w]
    call coh_ram_ptr
    mov [coh_p_dw1w],rax
    lea rdi,[k_coh_dw1b]
    call coh_ram_ptr
    mov [coh_p_dw1b],rax
    lea rdi,[k_coh_dw2w]
    call coh_ram_ptr
    mov [coh_p_dw2w],rax
    lea rdi,[k_coh_dw2b]
    call coh_ram_ptr
    mov [coh_p_dw2b],rax
    lea rdi,[k_coh_pw1b]
    call coh_ram_ptr
    mov [coh_p_pw1b],rax
    lea rdi,[k_coh_pw2b]
    call coh_ram_ptr
    mov [coh_p_pw2b],rax
    lea rdi,[k_coh_outb]
    call coh_ram_ptr
    mov [coh_p_outb],rax
    ; stage pw/out Q8 weights RAM -> VRAM
    lea rdi,[k_coh_pw1w]
    call coh_stage_w
    mov [coh_w_pw1],rax
    mov rdi,[coh_bufT]
    mov rsi,[coh_w_pw1]
    mov edx,32
    call gpu_dma_copy
    mov al,'S'
    call bm_emit_ser
    mov r12,[coh_bufT]
    xor ecx,ecx
.ss_s1:
    cmp ecx,8
    jae .ss_s1_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_s1
.ss_s1_done:
    mov rax,[coh_w_pw1]
    add rax,272
    mov rdi,[coh_bufT]
    add rdi,128
    mov rsi,rax
    mov edx,32
    call gpu_dma_copy
    mov al,'S'
    call bm_emit_ser
    mov r12,[coh_bufT]
    add r12,128
    xor ecx,ecx
.ss_s2:
    cmp ecx,8
    jae .ss_s2_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_s2
.ss_s2_done:
    lea rdi,[k_coh_pw2w]
    call coh_stage_w
    mov [coh_w_pw2],rax
    lea rdi,[k_coh_outw]
    call coh_stage_w
    mov [coh_w_out],rax
    ; ---- conv0: [1,101,128] -> bufA [256,51,64], valid oh<50 ----
    mov dword [coh_c],0
.ss_c0_c:
    mov eax,[coh_c]
    cmp eax,256
    jae .ss_c0_done
    mov r12,[coh_bufA]
    mov eax,[coh_c]
    imul eax,51*64*4
    add r12,rax               ; out plane ptr
    mov r13,[coh_p_conv0w]
    mov eax,[coh_c]
    imul eax,36
    add r13,rax               ; w row (9 taps *4)
    mov r14,[coh_p_conv0b]
    mov eax,[coh_c]
    movss xmm15,[r14+rax*4]   ; bias
    mov dword [coh_oh],0
.ss_c0_oh:
    mov eax,[coh_oh]
    cmp eax,50
    jae .ss_c0_next_c
    mov dword [coh_ow],0
.ss_c0_ow:
    mov eax,[coh_ow]
    cmp eax,64
    jae .ss_c0_next_oh
    movaps xmm0,xmm15
    xor r8d,r8d               ; kh
.ss_c0_kh:
    cmp r8d,3
    jae .ss_c0_st
    mov eax,[coh_oh]
    imul eax,2
    add eax,r8d
    dec eax                   ; t = oh*2+kh-1
    jl .ss_c0_kh_nx
    cmp eax,101
    jae .ss_c0_kh_nx
    lea r9,[coh_mel]
    imul eax,128*4
    add r9,rax                ; mel row ptr (rows of 128)
    xor r10d,r10d             ; kw
.ss_c0_kw:
    cmp r10d,3
    jae .ss_c0_kh_nx
    mov eax,[coh_ow]
    imul eax,2
    add eax,r10d
    dec eax                   ; f = ow*2+kw-1
    jl .ss_c0_kw_nx
    cmp eax,128
    jae .ss_c0_kw_nx
    mov edx,r8d
    imul edx,3
    add edx,r10d
    movss xmm1,[r13+rdx*4]
    mulss xmm1,[r9+rax*4]
    addss xmm0,xmm1
.ss_c0_kw_nx:
    inc r10d
    jmp .ss_c0_kw
.ss_c0_kh_nx:
    inc r8d
    jmp .ss_c0_kh
.ss_c0_st:
    mov eax,[coh_oh]
    shl eax,6
    add eax,[coh_ow]
    movss [r12+rax*4],xmm0
    inc dword [coh_ow]
    jmp .ss_c0_ow
.ss_c0_next_oh:
    inc dword [coh_oh]
    jmp .ss_c0_oh
.ss_c0_next_c:
    inc dword [coh_c]
    jmp .ss_c0_c
.ss_c0_done:
    mov al,'2'
    call bm_emit_ser
    mov al,'B'
    call bm_emit_ser
    mov r12,[coh_bufA]
    xor ecx,ecx
.ss_db0:
    cmp ecx,8
    jae .ss_silu0
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_db0
.ss_silu0:
    mov al,'Y'
    call bm_emit_ser
    mov r12,[coh_bufA]
    add r12,32*51*64*4
    xor ecx,ecx
.ss_dy2:
    cmp ecx,8
    jae .ss_silu0b
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dy2
.ss_silu0b:
    ; silu bufA in-place: width64 stride64 rows256
    mov rdi,[coh_bufA]
    mov esi,3264
    mov edx,3264
    mov ecx,256
    call coh_silu_launch
    ; dump C0: plane0 row0
    mov al,'Y'
    call bm_emit_ser
    mov r12,[coh_bufA]
    add r12,32*51*64*4
    xor ecx,ecx
.ss_dy:
    cmp ecx,8
    jae .ss_dy_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dy
.ss_dy_done:
    mov al,'Y'
    call bm_emit_ser
    mov r12,[coh_bufA]
    add r12,(32*51*64+64)*4
    xor ecx,ecx
.ss_dy3:
    cmp ecx,8
    jae .ss_dy3_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dy3
.ss_dy3_done:
    mov al,'C'
    call bm_emit_ser
    mov r12,[coh_bufA]
    xor ecx,ecx
.ss_dc0:
    cmp ecx,8
    jae .ss_dw1_prep
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dc0
.ss_dw1_prep:
    ; dw1: Tin51 Fin64 Tout26 Fout32 valid25
    mov dword [coh_dw_Tin],51
    mov dword [coh_dw_Fin],64
    mov dword [coh_dw_Tout],26
    mov dword [coh_dw_Fout],32
    mov dword [coh_dw_valid],25
    mov rax,[coh_p_dw1w]
    mov [coh_dw_w],rax
    mov rax,[coh_p_dw1b]
    mov [coh_dw_b],rax
    mov al,'W'
    call bm_emit_ser
    mov r12,[coh_p_dw1w]
    add r12,32*36
    xor ecx,ecx
.ss_dw3:
    cmp ecx,8
    jae .ss_dw3_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dw3
.ss_dw3_done:
    mov al,'B'
    call bm_emit_ser
    mov rax,[coh_p_dw1b]
    mov eax,[rax+32*4]
    call eng_hex32
    call coh_dwconv
    mov al,'X'
    call bm_emit_ser
    mov r12,[coh_bufA]
    add r12,32*832*4
    xor ecx,ecx
.ss_dx:
    cmp ecx,8
    jae .ss_dx_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dx
.ss_dx_done:
    mov al,'D'
    call bm_emit_ser
    mov r12,[coh_bufA]
    xor ecx,ecx
.ss_dD1:
    cmp ecx,8
    jae .ss_dD1_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dD1
.ss_dD1_done:
    ; transpose bufA[256,26,32] -> bufT[832,256]
    mov rax,[coh_bufA]
    mov [coh_tr_src],rax
    mov rax,[coh_bufT]
    mov [coh_tr_dst],rax
    mov dword [coh_tr_C],256
    mov dword [coh_tr_T],26
    mov dword [coh_tr_F],32
    mov dword [coh_tr_dir],0
    mov dword [coh_tr_SS],256
    mov dword [coh_tr_DS],1024
    cld
    mov rdi,[coh_bufT]
    xor eax,eax
    mov ecx,832*1024
    rep stosd
    call coh_transpose
    mov al,'T'
    call bm_emit_ser
    mov r12,[coh_bufT]
    xor ecx,ecx
.ss_dT1:
    cmp ecx,256
    jae .ss_dT1_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dT1
.ss_dT1_done:
    mov al,'V'
    call bm_emit_ser
    mov r12,[coh_bufT]
    add r12,32*1024*4
    xor ecx,ecx
.ss_dv3:
    cmp ecx,8
    jae .ss_dv3_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dv3
.ss_dv3_done:
    ; pw1 GEMV batch832 M256 K256
    mov rax,[coh_w_pw1]
    mov [coh_gw],rax
    mov rax,[coh_bufT]
    mov [coh_gx],rax
    mov rax,[coh_bufP]
    mov [coh_gy],rax
    mov dword [coh_gm],256
    mov dword [coh_gk],1024
    mov dword [coh_gbatch],832
    call coh_gemv
    mov al,'G'
    call bm_emit_ser
    mov r12,[coh_bufP]
    xor ecx,ecx
.ss_g1:
    cmp ecx,8
    jae .ss_g1_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_g1
.ss_g1_done:
    ; bias + mask rows>=800
    mov rax,[coh_p_pw1b]
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],832
    mov dword [coh_bcols],256
    mov dword [coh_mask_from],800
    mov dword [coh_bstride],256
    call coh_bias_mask
    mov rdi,[coh_bufP]
    mov esi,256
    mov edx,256
    mov ecx,832
    call coh_silu_launch
    mov al,'P'
    call bm_emit_ser
    mov r12,[coh_bufP]
    xor ecx,ecx
.ss_dP1:
    cmp ecx,8
    jae .ss_dP1_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dP1
.ss_dP1_done:
    mov al,'U'
    call bm_emit_ser
    mov r12,[coh_bufP]
    add r12,32*1024*4
    xor ecx,ecx
.ss_du3:
    cmp ecx,8
    jae .ss_du3_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_du3
.ss_du3_done:
    ; transpose bufP[832,256] -> bufA[256,26,32] (inverse)
    mov rax,[coh_bufP]
    mov [coh_tr_src],rax
    mov rax,[coh_bufA]
    mov [coh_tr_dst],rax
    mov dword [coh_tr_C],256
    mov dword [coh_tr_T],26
    mov dword [coh_tr_F],32
    mov dword [coh_tr_dir],1
    mov dword [coh_tr_SS],256
    mov dword [coh_tr_DS],256
    call coh_transpose
    mov al,'T'
    call bm_emit_ser
    mov r12,[coh_bufA]
    xor ecx,ecx
.ss_dt2:
    cmp ecx,8
    jae .ss_dt2_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dt2
.ss_dt2_done:
    mov al,'T'
    call bm_emit_ser
    mov r12,[coh_bufA]
    add r12,32*4
    xor ecx,ecx
.ss_dt3:
    cmp ecx,8
    jae .ss_dt3_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dt3
.ss_dt3_done:
    ; dw2: Tin26 Fin32 Tout13 Fout16 valid13
    mov dword [coh_dw_Tin],26
    mov dword [coh_dw_Fin],32
    mov dword [coh_dw_Tout],13
    mov dword [coh_dw_Fout],16
    mov dword [coh_dw_valid],13
    mov rax,[coh_p_dw2w]
    mov [coh_dw_w],rax
    mov rax,[coh_p_dw2b]
    mov [coh_dw_b],rax
    mov al,'W'
    call bm_emit_ser
    mov r12,[coh_p_dw2w]
    xor ecx,ecx
.ss_dw2w:
    cmp ecx,8
    jae .ss_dw2w_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dw2w
.ss_dw2w_done:
    mov al,'B'
    call bm_emit_ser
    mov rax,[coh_p_dw2b]
    mov eax,[rax]
    call eng_hex32
    call coh_dwconv
    mov al,'D'
    call bm_emit_ser
    mov r12,[coh_bufA]
    xor ecx,ecx
.ss_dD2:
    cmp ecx,8
    jae .ss_dD2_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dD2
.ss_dD2_done:
    ; transpose bufA[256,13,16] -> bufT[208,256]
    mov rax,[coh_bufA]
    mov [coh_tr_src],rax
    mov rax,[coh_bufT]
    mov [coh_tr_dst],rax
    mov dword [coh_tr_C],256
    mov dword [coh_tr_T],13
    mov dword [coh_tr_F],16
    mov dword [coh_tr_dir],0
    mov dword [coh_tr_SS],256
    mov dword [coh_tr_DS],1024
    cld
    mov rdi,[coh_bufT]
    xor eax,eax
    mov ecx,832*1024
    rep stosd
    call coh_transpose
    ; pw2 GEMV batch208
    mov rax,[coh_w_pw2]
    mov [coh_gw],rax
    mov rax,[coh_bufT]
    mov [coh_gx],rax
    mov rax,[coh_bufP]
    mov [coh_gy],rax
    mov dword [coh_gm],256
    mov dword [coh_gk],1024
    mov dword [coh_gbatch],208
    call coh_gemv
    mov rax,[coh_p_pw2b]
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],208
    mov dword [coh_bcols],256
    mov dword [coh_mask_from],0xffffffff
    mov dword [coh_bstride],256
    call coh_bias_mask
    mov rdi,[coh_bufP]
    mov esi,256
    mov edx,256
    mov ecx,208
    call coh_silu_launch
    mov al,'P'
    call bm_emit_ser
    mov r12,[coh_bufP]
    xor ecx,ecx
.ss_dP2:
    cmp ecx,8
    jae .ss_dP2_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dP2
.ss_dP2_done:
    ; final transpose bufP[208,256] -> bufT[13,4096]
    mov rax,[coh_bufP]
    mov [coh_tr_src],rax
    mov rax,[coh_bufT]
    mov [coh_tr_dst],rax
    mov dword [coh_tr_C],256
    mov dword [coh_tr_T],13
    mov dword [coh_tr_F],16
    mov dword [coh_tr_SS],256
    call coh_transpose3
    ; out GEMV batch13 M1280 K4096 -> coh_enc
    mov rax,[coh_w_out]
    mov [coh_gw],rax
    mov rax,[coh_bufT]
    mov [coh_gx],rax
    mov rax,[coh_enc_ptr]
    mov [coh_gy],rax
    mov dword [coh_gm],1280
    mov dword [coh_gk],4096
    mov dword [coh_gbatch],13
    call coh_gemv
    ; out bias
    mov rax,[coh_enc_ptr]
    mov [coh_gy],rax
    mov rax,[coh_p_outb]
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],13
    mov dword [coh_bcols],1280
    mov dword [coh_mask_from],0xffffffff
    mov dword [coh_bstride],1280
    call coh_bias_mask
    ; dumps C9 row0, C8 row12
    mov al,'C'
    call bm_emit_ser
    xor ecx,ecx
.ss_dc9:
    cmp ecx,8
    jae .ss_dc8_prep
    mov r12,[coh_enc_ptr]
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dc9
.ss_dc8_prep:
    mov al,'C'
    call bm_emit_ser
    xor ecx,ecx
.ss_dc8:
    cmp ecx,8
    jae .ss_enc_start
    mov eax,12*1280
    add rax,rcx
    mov r12,[coh_enc_ptr]
    mov eax,[r12+rax*4]
    call eng_hex32
    inc ecx
    jmp .ss_dc8
.ss_enc_start:
    ; ---- encoder: hoisted buffer allocs + 48-layer loop ----
    mov rdi,438*1024*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_sx_ptr],rax
    mov rdi,13*3840*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_ff2_ptr],rax
    mov rdi,13*1280*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_q_ptr],rax
    mov rdi,13*1280*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_k_ptr],rax
    mov rdi,13*1280*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_v_ptr],rax
    mov rdi,13*1280*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_att_ptr],rax
    mov rdi,13*160*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_cos_ptr],rax
    mov rdi,13*160*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_sin_ptr],rax
    mov rdi,13*2560*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_pw_ptr],rax
    mov rdi,13*1280*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_glu_ptr],rax
    mov rdi,13*1280*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_conv_ptr],rax
    mov rdi,6*1024*1024
    xor esi,esi
    call alloc_checked
    mov [coh_wbig_ptr],rax
    mov dword [coh_enc_i],0
.ss_enc_lp:
    call coh_enc_block
    inc dword [coh_enc_i]
    cmp dword [coh_enc_i],48
    jb .ss_enc_lp
    ; final RMSNorm: enc -> bufT -> enc
    mov rax,[coh_enc_ptr]
    mov [coh_gx],rax
    mov rax,[coh_bufT]
    mov [coh_gy],rax
    lea rdi,[k_coh_encfnw]
    call coh_ram_ptr
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],13
    mov dword [coh_bcols],1280
    call coh_rmsnorm
    mov r12,[coh_bufT]
    mov r13,[coh_enc_ptr]
    mov ecx,13*1280
.ss_fn_cp:
    movss xmm0,[r12]
    movss [r13],xmm0
    add r12,4
    add r13,4
    dec ecx
    jnz .ss_fn_cp
    mov al,'F'
    call bm_emit_ser
    mov al,'0'
    call bm_emit_ser
    mov r12,[coh_enc_ptr]
    xor ecx,ecx
.ssx_dF0:
    cmp ecx,8
    jae .ssx_dF0_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ssx_dF0
.ssx_dF0_done:
    mov al,'F'
    call bm_emit_ser
    mov al,'1'
    call bm_emit_ser
    mov r12,[coh_enc_ptr]
    add r12,12*1280*4
    xor ecx,ecx
.ssx_dF1:
    cmp ecx,8
    jae .ssx_dF1_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ssx_dF1
.ssx_dF1_done:
    ; checksum FC: xor of all f32 bits in enc
    mov al,'F'
    call bm_emit_ser
    mov al,'C'
    call bm_emit_ser
    mov r12,[coh_enc_ptr]
    xor eax,eax
    mov ecx,13*1280
.ss_ck_lp:
    xor eax,[r12]
    add r12,4
    dec ecx
    jnz .ss_ck_lp
    call eng_hex32
    ; ================= decoder D1: bridge + cross K layer0 =================
    mov rdi,13*1024*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_encproj_ptr],rax
    mov rdi,13*1024*4
    mov esi,2|8|16
    call alloc_checked
    mov [coh_ck_ptr],rax
    ; bridge GEMV: enc[13][1280] -> encproj[13][1024]
    lea rdi,[k_coh_bridgew]
    call coh_stage_into
    mov [coh_gw],rax
    mov rax,[coh_enc_ptr]
    mov [coh_gx],rax
    mov rax,[coh_encproj_ptr]
    mov [coh_gy],rax
    mov dword [coh_gm],1024
    mov dword [coh_gkorig],1280
    mov dword [coh_gbatch],13
    call coh_gemv_splitk
    mov al,'P'
    call bm_emit_ser
    mov al,'B'
    call bm_emit_ser
    mov r12,[coh_encproj_ptr]
    xor ecx,ecx
.ss_dPB:
    cmp ecx,8
    jae .ss_dPB_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dPB
.ss_dPB_done:
    ; cross K layer0 raw: encproj -> ck
    lea rdi,[k_coh_ckw0]
    call coh_stage_into
    mov [coh_gw],rax
    mov rax,[coh_encproj_ptr]
    mov [coh_gx],rax
    mov rax,[coh_ck_ptr]
    mov [coh_gy],rax
    mov dword [coh_gm],1024
    mov dword [coh_gkorig],1024
    mov dword [coh_gbatch],13
    call coh_gemv_splitk
    mov al,'C'
    call bm_emit_ser
    mov al,'R'
    call bm_emit_ser
    mov r12,[coh_ck_ptr]
    xor ecx,ecx
.ss_dCR:
    cmp ecx,8
    jae .ss_dCR_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dCR
.ss_dCR_done:
    ; k_norm128 per frame/head in-place
    lea rdi,[k_coh_cknw0]
    call coh_ram_ptr
    mov rsi,rax
    mov rdi,[coh_ck_ptr]
    call coh_qknorm128
    mov al,'C'
    call bm_emit_ser
    mov al,'K'
    call bm_emit_ser
    mov r12,[coh_ck_ptr]
    xor ecx,ecx
.ss_dCK:
    cmp ecx,8
    jae .ss_dCK_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dCK
.ss_dCK_done:
.coh_halt:
    hlt
    jmp .coh_halt
coh_enc_block:
    ; ================= encoder block0 chunk1: FF1 =================
    mov al,'5'
    call bm_emit_ser
    mov al,'6'
    call bm_emit_ser
    ; rmsnorm_ff1: enc -> bufT
    mov rax,[coh_enc_ptr]
    mov [coh_gx],rax
    mov rax,[coh_bufT]
    mov [coh_gy],rax
    lea rsi,[k_suf_nff1w]
    call coh_ram_named
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],13
    mov dword [coh_bcols],1280
    call coh_rmsnorm
    mov al,'7'
    call bm_emit_ser
    mov al,'R'
    call bm_emit_ser
    mov al,'1'
    call bm_emit_ser
    mov r12,[coh_bufT]
    xor ecx,ecx
.ss_dR1:
    cmp ecx,8
    jae .ss_dR1_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dR1
.ss_dR1_done:
    ; gate GEMV splitk: bufT -> bufP [13][3840]
    lea rsi,[k_suf_ff1gw]
    call coh_stage_named_into
    mov [coh_gw],rax
    mov rax,[coh_bufT]
    mov [coh_gx],rax
    mov rax,[coh_bufP]
    mov [coh_gy],rax
    mov dword [coh_gm],3840
    mov dword [coh_gkorig],1280
    mov dword [coh_gbatch],13
    call coh_gemv_splitk
    mov al,'8'
    call bm_emit_ser
    ; up GEMV splitk: bufT -> coh_ff2
    lea rsi,[k_suf_ff1uw]
    call coh_stage_named_into
    mov [coh_gw],rax
    mov rax,[coh_bufT]
    mov [coh_gx],rax
    mov rax,[coh_ff2_ptr]
    mov [coh_gy],rax
    mov dword [coh_gm],3840
    mov dword [coh_gkorig],1280
    mov dword [coh_gbatch],13
    call coh_gemv_splitk
    mov al,'G'
    call bm_emit_ser
    mov al,'A'
    call bm_emit_ser
    mov r12,[coh_bufP]
    xor ecx,ecx
.ss_dGA:
    cmp ecx,8
    jae .ss_dGA_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dGA
.ss_dGA_done:
    mov al,'9'
    call bm_emit_ser
    ; bias gate
    mov rax,[coh_bufP]
    mov [coh_gy],rax
    lea rsi,[k_suf_ff1gb]
    call coh_ram_named
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],13
    mov dword [coh_bcols],3840
    mov dword [coh_bstride],3840
    mov dword [coh_mask_from],0xffffffff
    call coh_bias_mask
    mov al,'U'
    call bm_emit_ser
    mov al,'A'
    call bm_emit_ser
    mov r12,[coh_ff2_ptr]
    xor ecx,ecx
.ss_dUA:
    cmp ecx,8
    jae .ss_dUA_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dUA
.ss_dUA_done:
    ; bias up
    mov rax,[coh_ff2_ptr]
    mov [coh_gy],rax
    lea rsi,[k_suf_ff1ub]
    call coh_ram_named
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],13
    mov dword [coh_bcols],3840
    mov dword [coh_bstride],3840
    mov dword [coh_mask_from],0xffffffff
    call coh_bias_mask
    mov al,':'
    call bm_emit_ser
    ; silu gate (bufP) in-place
    mov rdi,[coh_bufP]
    mov esi,3840
    mov edx,3840
    mov ecx,13
    call coh_silu_launch
    mov al,';'
    call bm_emit_ser
    mov al,'G'
    call bm_emit_ser
    mov al,'9'
    call bm_emit_ser
    mov r12,[coh_bufP]
    xor ecx,ecx
.ss_dG9:
    cmp ecx,8
    jae .ss_dG9_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dG9
.ss_dG9_done:
    ; mul: bufP *= coh_ff2 (scalar CPU loop, no calls inside)
    mov r12,[coh_bufP]
    mov r13,[coh_ff2_ptr]
    mov ecx,13*3840
.ss_mul_lp:
    movss xmm0,[r12]
    mulss xmm0,[r13]
    movss [r12],xmm0
    add r12,4
    add r13,4
    dec ecx
    jnz .ss_mul_lp
    mov al,'<'
    call bm_emit_ser
    mov al,'M'
    call bm_emit_ser
    mov al,'9'
    call bm_emit_ser
    mov r12,[coh_bufP]
    xor ecx,ecx
.ss_dM9:
    cmp ecx,8
    jae .ss_dM9_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dM9
.ss_dM9_done:
    ; down GEMV splitk: bufP -> bufT [13][1280]
    lea rsi,[k_suf_ff1dw]
    call coh_stage_named_into
    mov [coh_gw],rax
    mov rax,[coh_bufP]
    mov [coh_gx],rax
    mov rax,[coh_bufT]
    mov [coh_gy],rax
    mov dword [coh_gm],1280
    mov dword [coh_gkorig],3840
    mov dword [coh_gbatch],13
    call coh_gemv_splitk
    mov al,'='
    call bm_emit_ser
    ; bias down
    mov rax,[coh_bufT]
    mov [coh_gy],rax
    lea rsi,[k_suf_ff1db]
    call coh_ram_named
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],13
    mov dword [coh_bcols],1280
    mov dword [coh_bstride],1280
    mov dword [coh_mask_from],0xffffffff
    call coh_bias_mask
    mov al,'>'
    call bm_emit_ser
    mov al,'D'
    call bm_emit_ser
    mov al,'9'
    call bm_emit_ser
    mov r12,[coh_bufT]
    xor ecx,ecx
.ss_dD9:
    cmp ecx,8
    jae .ss_dD9_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dD9
.ss_dD9_done:
    ; residual: coh_enc += 0.5 * bufT
    mov r12,[coh_enc_ptr]
    mov r13,[coh_bufT]
    mov ecx,13*1280
    movss xmm1,[k_coh_half]
.ss_res_lp:
    movss xmm0,[r13]
    mulss xmm0,xmm1
    addss xmm0,[r12]
    movss [r12],xmm0
    add r12,4
    add r13,4
    dec ecx
    jnz .ss_res_lp
    ; dump E1
    mov al,'E'
    call bm_emit_ser
    mov al,'1'
    call bm_emit_ser
    mov r12,[coh_enc_ptr]
    xor ecx,ecx
.ss_de1:
    cmp ecx,8
    jae .ss_de1_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_de1
.ss_de1_done:
    ; ================= encoder block0 chunk2: attention =================
    ; rmsnorm_attn: enc -> bufT
    mov rax,[coh_enc_ptr]
    mov [coh_gx],rax
    mov rax,[coh_bufT]
    mov [coh_gy],rax
    lea rsi,[k_suf_nattw]
    call coh_ram_named
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],13
    mov dword [coh_bcols],1280
    call coh_rmsnorm
    mov al,'N'
    call bm_emit_ser
    mov al,'B'
    call bm_emit_ser
    mov r12,[coh_bufT]
    xor ecx,ecx
.ss_dNB:
    cmp ecx,8
    jae .ss_dNB_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dNB
.ss_dNB_done:
    ; stage attn weights
    ; Q GEMV
    lea rsi,[k_suf_attqw]
    call coh_stage_named_into
    mov [coh_gw],rax
    mov rax,[coh_bufT]
    mov [coh_gx],rax
    mov rax,[coh_q_ptr]
    mov [coh_gy],rax
    mov dword [coh_gm],1280
    mov dword [coh_gkorig],1280
    mov dword [coh_gbatch],13
    call coh_gemv_splitk
    ; K GEMV
    lea rsi,[k_suf_attkw]
    call coh_stage_named_into
    mov [coh_gw],rax
    mov rax,[coh_bufT]
    mov [coh_gx],rax
    mov rax,[coh_k_ptr]
    mov [coh_gy],rax
    mov dword [coh_gm],1280
    mov dword [coh_gkorig],1280
    mov dword [coh_gbatch],13
    call coh_gemv_splitk
    ; V GEMV
    lea rsi,[k_suf_attvw]
    call coh_stage_named_into
    mov [coh_gw],rax
    mov rax,[coh_bufT]
    mov [coh_gx],rax
    mov rax,[coh_v_ptr]
    mov [coh_gy],rax
    mov dword [coh_gm],1280
    mov dword [coh_gkorig],1280
    mov dword [coh_gbatch],13
    call coh_gemv_splitk
    mov al,'Q'
    call bm_emit_ser
    mov al,'B'
    call bm_emit_ser
    mov r12,[coh_q_ptr]
    xor ecx,ecx
.ss_dQB:
    cmp ecx,8
    jae .ss_dQB_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dQB
.ss_dQB_done:
    ; qknorm Q
    lea rsi,[k_suf_qnormw]
    call coh_ram_named
    mov rsi,rax
    mov rdi,[coh_q_ptr]
    call coh_qknorm
    ; qknorm K
    lea rsi,[k_suf_knormw]
    call coh_ram_named
    mov rsi,rax
    mov rdi,[coh_k_ptr]
    call coh_qknorm
    mov al,'Q'
    call bm_emit_ser
    mov al,'A'
    call bm_emit_ser
    mov r12,[coh_q_ptr]
    xor ecx,ecx
.ss_dQA:
    cmp ecx,8
    jae .ss_dQA_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dQA
.ss_dQA_done:
    ; rope tables + apply
    call coh_rope_tables
    mov rdi,[coh_q_ptr]
    call coh_rope_apply
    mov rdi,[coh_k_ptr]
    call coh_rope_apply
    mov al,'Q'
    call bm_emit_ser
    mov al,'R'
    call bm_emit_ser
    mov r12,[coh_q_ptr]
    add r12,5120
    xor ecx,ecx
.ss_dQR:
    cmp ecx,8
    jae .ss_dQR_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dQR
.ss_dQR_done:
    ; attention CPU
    call coh_attn_compute
    mov al,'T'
    call bm_emit_ser
    mov al,'A'
    call bm_emit_ser
    mov r12,[coh_att_ptr]
    xor ecx,ecx
.ss_dTA:
    cmp ecx,8
    jae .ss_dTA_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dTA
.ss_dTA_done:
    ; o GEMV: att -> bufT
    lea rsi,[k_suf_attow]
    call coh_stage_named_into
    mov [coh_gw],rax
    mov rax,[coh_att_ptr]
    mov [coh_gx],rax
    mov rax,[coh_bufT]
    mov [coh_gy],rax
    mov dword [coh_gm],1280
    mov dword [coh_gkorig],1280
    mov dword [coh_gbatch],13
    call coh_gemv_splitk
    ; bias o
    mov rax,[coh_bufT]
    mov [coh_gy],rax
    lea rsi,[k_suf_attob]
    call coh_ram_named
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],13
    mov dword [coh_bcols],1280
    mov dword [coh_bstride],1280
    mov dword [coh_mask_from],0xffffffff
    call coh_bias_mask
    ; residual: coh_enc += bufT
    mov r12,[coh_enc_ptr]
    mov r13,[coh_bufT]
    mov ecx,13*1280
.ss_res2_lp:
    movss xmm0,[r12]
    addss xmm0,[r13]
    movss [r12],xmm0
    add r12,4
    add r13,4
    dec ecx
    jnz .ss_res2_lp
    ; dump E2
    mov al,'E'
    call bm_emit_ser
    mov al,'2'
    call bm_emit_ser
    mov r12,[coh_enc_ptr]
    xor ecx,ecx
.ss_dE2:
    cmp ecx,8
    jae .ss_dE2_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dE2
.ss_dE2_done:
    ; ================= encoder block0 chunk3: conv module =================
    ; rmsnorm_conv: enc -> bufT
    mov rax,[coh_enc_ptr]
    mov [coh_gx],rax
    mov rax,[coh_bufT]
    mov [coh_gy],rax
    lea rsi,[k_suf_nconvw]
    call coh_ram_named
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],13
    mov dword [coh_bcols],1280
    call coh_rmsnorm
    ; stage pw1/pw2
    ; dw + dwbias RAM ptrs
    lea rsi,[k_suf_dww]
    call coh_ram_named
    mov [coh_dw_ptr],rax
    lea rsi,[k_suf_dwb]
    call coh_ram_named
    mov [coh_dwb_ptr],rax
    ; pw1 GEMV: bufT -> coh_pw [13][2560]
    lea rsi,[k_suf_epw1w]
    call coh_stage_named_into
    mov [coh_gw],rax
    mov rax,[coh_bufT]
    mov [coh_gx],rax
    mov rax,[coh_pw_ptr]
    mov [coh_gy],rax
    mov dword [coh_gm],2560
    mov dword [coh_gkorig],1280
    mov dword [coh_gbatch],13
    call coh_gemv_splitk
    ; bias pw1
    mov rax,[coh_pw_ptr]
    mov [coh_gy],rax
    lea rsi,[k_suf_epw1b]
    call coh_ram_named
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],13
    mov dword [coh_bcols],2560
    mov dword [coh_bstride],2560
    mov dword [coh_mask_from],0xffffffff
    call coh_bias_mask
    mov al,'P'
    call bm_emit_ser
    mov al,'W'
    call bm_emit_ser
    mov r12,[coh_pw_ptr]
    xor ecx,ecx
.ss_dPW:
    cmp ecx,8
    jae .ss_dPW_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dPW
.ss_dPW_done:
    ; GLU
    call coh_glu
    mov al,'G'
    call bm_emit_ser
    mov al,'L'
    call bm_emit_ser
    mov r12,[coh_glu_ptr]
    xor ecx,ecx
.ss_dGL:
    cmp ecx,8
    jae .ss_dGL_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dGL
.ss_dGL_done:
    ; dw conv9 + bias (CPU)
    call coh_dwconv9
    mov al,'D'
    call bm_emit_ser
    mov al,'W'
    call bm_emit_ser
    mov r12,[coh_conv_ptr]
    xor ecx,ecx
.ss_dDW:
    cmp ecx,8
    jae .ss_dDW_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dDW
.ss_dDW_done:
    ; silu conv in-place (GPU)
    mov rdi,[coh_conv_ptr]
    mov esi,1280
    mov edx,1280
    mov ecx,13
    call coh_silu_launch
    ; pw2 GEMV: conv -> bufT
    lea rsi,[k_suf_epw2w]
    call coh_stage_named_into
    mov [coh_gw],rax
    mov rax,[coh_conv_ptr]
    mov [coh_gx],rax
    mov rax,[coh_bufT]
    mov [coh_gy],rax
    mov dword [coh_gm],1280
    mov dword [coh_gkorig],1280
    mov dword [coh_gbatch],13
    call coh_gemv_splitk
    ; bias pw2
    mov rax,[coh_bufT]
    mov [coh_gy],rax
    lea rsi,[k_suf_epw2b]
    call coh_ram_named
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],13
    mov dword [coh_bcols],1280
    mov dword [coh_bstride],1280
    mov dword [coh_mask_from],0xffffffff
    call coh_bias_mask
    ; residual: coh_enc += bufT
    mov r12,[coh_enc_ptr]
    mov r13,[coh_bufT]
    mov ecx,13*1280
.ss_res3_lp:
    movss xmm0,[r12]
    addss xmm0,[r13]
    movss [r12],xmm0
    add r12,4
    add r13,4
    dec ecx
    jnz .ss_res3_lp
    ; dump E3
    mov al,'E'
    call bm_emit_ser
    mov al,'3'
    call bm_emit_ser
    mov r12,[coh_enc_ptr]
    xor ecx,ecx
.ss_dE3:
    cmp ecx,8
    jae .ss_dE3_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dE3
.ss_dE3_done:
    ; ================= encoder block0 chunk4: FF2 =================
    mov rax,[coh_enc_ptr]
    mov [coh_gx],rax
    mov rax,[coh_bufT]
    mov [coh_gy],rax
    lea rsi,[k_suf_nff2w]
    call coh_ram_named
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],13
    mov dword [coh_bcols],1280
    call coh_rmsnorm
    lea rsi,[k_suf_ff2gw]
    call coh_stage_named_into
    mov [coh_gw],rax
    mov rax,[coh_bufT]
    mov [coh_gx],rax
    mov rax,[coh_bufP]
    mov [coh_gy],rax
    mov dword [coh_gm],3840
    mov dword [coh_gkorig],1280
    mov dword [coh_gbatch],13
    call coh_gemv_splitk
    lea rsi,[k_suf_ff2uw]
    call coh_stage_named_into
    mov [coh_gw],rax
    mov rax,[coh_bufT]
    mov [coh_gx],rax
    mov rax,[coh_ff2_ptr]
    mov [coh_gy],rax
    mov dword [coh_gm],3840
    mov dword [coh_gkorig],1280
    mov dword [coh_gbatch],13
    call coh_gemv_splitk
    mov rax,[coh_bufP]
    mov [coh_gy],rax
    lea rsi,[k_suf_ff2gb]
    call coh_ram_named
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],13
    mov dword [coh_bcols],3840
    mov dword [coh_bstride],3840
    mov dword [coh_mask_from],0xffffffff
    call coh_bias_mask
    mov rax,[coh_ff2_ptr]
    mov [coh_gy],rax
    lea rsi,[k_suf_ff2ub]
    call coh_ram_named
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],13
    mov dword [coh_bcols],3840
    mov dword [coh_bstride],3840
    mov dword [coh_mask_from],0xffffffff
    call coh_bias_mask
    mov rdi,[coh_bufP]
    mov esi,3840
    mov edx,3840
    mov ecx,13
    call coh_silu_launch
    mov r12,[coh_bufP]
    mov r13,[coh_ff2_ptr]
    mov ecx,13*3840
.ss_mul4_lp:
    movss xmm0,[r12]
    mulss xmm0,[r13]
    movss [r12],xmm0
    add r12,4
    add r13,4
    dec ecx
    jnz .ss_mul4_lp
    lea rsi,[k_suf_ff2dw]
    call coh_stage_named_into
    mov [coh_gw],rax
    mov rax,[coh_bufP]
    mov [coh_gx],rax
    mov rax,[coh_bufT]
    mov [coh_gy],rax
    mov dword [coh_gm],1280
    mov dword [coh_gkorig],3840
    mov dword [coh_gbatch],13
    call coh_gemv_splitk
    mov rax,[coh_bufT]
    mov [coh_gy],rax
    lea rsi,[k_suf_ff2db]
    call coh_ram_named
    mov [coh_bias_ptr],rax
    mov dword [coh_brows],13
    mov dword [coh_bcols],1280
    mov dword [coh_bstride],1280
    mov dword [coh_mask_from],0xffffffff
    call coh_bias_mask
    mov r12,[coh_enc_ptr]
    mov r13,[coh_bufT]
    mov ecx,13*1280
    movss xmm1,[k_coh_half]
.ss_res4_lp:
    movss xmm0,[r13]
    mulss xmm0,xmm1
    addss xmm0,[r12]
    movss [r12],xmm0
    add r12,4
    add r13,4
    dec ecx
    jnz .ss_res4_lp
    ; dump E4 row0
    mov al,'E'
    call bm_emit_ser
    mov al,'4'
    call bm_emit_ser
    mov r12,[coh_enc_ptr]
    xor ecx,ecx
.ss_dE4:
    cmp ecx,8
    jae .ss_dE4_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dE4
.ss_dE4_done:
    ; dump E5 row12
    mov al,'E'
    call bm_emit_ser
    mov al,'5'
    call bm_emit_ser
    mov r12,[coh_enc_ptr]
    add r12,12*1280*4
    xor ecx,ecx
.ss_dE5:
    cmp ecx,8
    jae .ss_dE5_done
    mov eax,[r12+rcx*4]
    call eng_hex32
    inc ecx
    jmp .ss_dE5
.ss_dE5_done:
    ret

; ---- coh_ram_ptr(rdi=name) -> rax = RAM data ptr of tensor ----
coh_ram_ptr:
    push rbx
    call gg_tensor
    mov rax,[rax+tensor.offset]
    add rax,[data_base]
    pop rbx
    ret

; ---- coh_stage_w(rdi=name) -> rax = VRAM va (single <=16MiB chunk) ----
coh_stage_w:
    push rbx
    push r12
    push r13
    push r14
    call gg_tensor
    mov r12,[rax+tensor.offset]
    add r12,[data_base]
    mov r13,[rax+tensor.bytes]
    mov rdi,r13
    xor esi,esi
    call alloc_checked
    mov r14,rax
    mov rdi,[stage]
    mov rsi,r12
    mov rdx,r13
    call stream_to_gpu
    mov rdi,r14
    mov rsi,[stage]
    mov rdx,r13
    call gpu_dma_copy
    sfence
    mov rax,r14
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---- coh_gemv: globals coh_gw/coh_gx/coh_gy/coh_gm/coh_gk/coh_gbatch ----
coh_gemv:
    push r12
    mov rax,[qmd_pool]
    mov [target_pool],rax
    cld
    lea rdi,[args]
    xor eax,eax
    mov ecx,6
    rep stosq
    mov rax,[coh_gw]
    mov [args+0x00],rax
    mov rax,[coh_gx]
    mov [args+0x08],rax
    mov rax,[coh_gy]
    mov [args+0x10],rax
    mov eax,[coh_gm]
    mov [args+0x18],eax
    mov eax,[coh_gk]
    mov [args+0x1c],eax
    mov eax,[coh_gk_stride]
    test eax,eax
    jnz .cg_stride_ok
    mov eax,[coh_gk]
    shr eax,5
    imul eax,34
.cg_stride_ok:
    mov [args+0x20],eax
    mov eax,[coh_gflags]
    mov [args+0x24],eax
    mov eax,[coh_gbatch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],64
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_gemv_q8_1w
    mov esi,[coh_gm]
    shr esi,2
    call launch_ex
    call flush_graph
    pop r12
    ret

; ---- coh_silu_launch(rdi=ptr, esi=width, edx=stride, ecx=rows) in-place ----
coh_silu_launch:
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13d,esi
    mov r14d,edx
    mov r15d,ecx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    cld
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,r12
    mov [args+0x00],rax
    mov [args+0x08],rax
    mov [args+0x10],r13d
    mov [args+0x18],r14d
    mov [args+0x20],r14d
    mov [grid_y],r15d
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],48
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_silu
    mov esi,1
    call launch_ex
    call flush_graph
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; ---- coh_bias_mask: buf=[coh_gy], bias=[coh_bias_ptr], rows=[coh_brows], cols=[coh_bcols], mask_from=[coh_mask_from] ----
coh_bias_mask:
    mov dword [coh_bi],0
.bm_row:
    mov eax,[coh_bi]
    cmp eax,[coh_brows]
    jae .bm_done
    cmp eax,[coh_mask_from]
    jae .bm_zero_row
    mov dword [coh_bj],0
.bm_col:
    mov eax,[coh_bj]
    cmp eax,[coh_bcols]
    jae .bm_next
    mov rax,[coh_gy]
    mov edx,[coh_bi]
    imul edx,[coh_bstride]
    shl edx,2
    add rax,rdx
    mov edx,[coh_bj]
    movss xmm0,[rax+rdx*4]
    mov r8,[coh_bias_ptr]
    addss xmm0,[r8+rdx*4]
    movss [rax+rdx*4],xmm0
    inc dword [coh_bj]
    jmp .bm_col
.bm_zero_row:
    mov dword [coh_bj],0
.bmz_col:
    mov eax,[coh_bj]
    cmp eax,[coh_bcols]
    jae .bm_next
    mov rax,[coh_gy]
    mov edx,[coh_bi]
    imul edx,[coh_bstride]
    shl edx,2
    add rax,rdx
    mov edx,[coh_bj]
    xorps xmm0,xmm0
    movss [rax+rdx*4],xmm0
    inc dword [coh_bj]
    jmp .bmz_col
.bm_next:
    inc dword [coh_bi]
    jmp .bm_row
.bm_done:
    ret

; ---- coh_transpose: dir0 src[C][T][F]->dst[T*F][C]; dir1 inverse ----
coh_transpose:
.ct_fwd:
    mov dword [coh_tt],0
.ct_t:
    mov eax,[coh_tt]
    cmp eax,[coh_tr_T]
    jae .ct_done
    mov dword [coh_tf],0
.ct_f:
    mov eax,[coh_tf]
    cmp eax,[coh_tr_F]
    jae .ct_next_t
    mov dword [coh_tc],0
.ct_c:
    mov eax,[coh_tc]
    cmp eax,[coh_tr_C]
    jae .ct_next_f
    cmp dword [coh_tr_dir],1
    je .ct_inv_idx
    mov eax,[coh_tc]
    imul eax,[coh_tr_T]
    add eax,[coh_tt]
    imul eax,[coh_tr_F]
    add eax,[coh_tf]
    mov r8,[coh_tr_src]
    movss xmm0,[r8+rax*4]
    mov eax,[coh_tt]
    imul eax,[coh_tr_F]
    add eax,[coh_tf]
    imul eax,[coh_tr_DS]
    add eax,[coh_tc]
    mov r8,[coh_tr_dst]
    movss [r8+rax*4],xmm0
    jmp .ct_c_nx
.ct_inv_idx:
    mov eax,[coh_tt]
    imul eax,[coh_tr_F]
    add eax,[coh_tf]
    imul eax,[coh_tr_SS]
    add eax,[coh_tc]
    mov r8,[coh_tr_src]
    movss xmm0,[r8+rax*4]
    mov eax,[coh_tc]
    imul eax,[coh_tr_T]
    add eax,[coh_tt]
    imul eax,[coh_tr_F]
    add eax,[coh_tf]
    mov r8,[coh_tr_dst]
    movss [r8+rax*4],xmm0
.ct_c_nx:
    inc dword [coh_tc]
    jmp .ct_c
.ct_next_f:
    inc dword [coh_tf]
    jmp .ct_f
.ct_next_t:
    inc dword [coh_tt]
    jmp .ct_t
.ct_done:
    ret

; ---- coh_transpose3: src[T*F][C] -> dst[T][C*F] (globals coh_tr_C/T/F) ----
coh_transpose3:
    mov dword [coh_tt],0
.ct3_t:
    mov eax,[coh_tt]
    cmp eax,[coh_tr_T]
    jae .ct3_done
    mov dword [coh_tf],0
.ct3_f:
    mov eax,[coh_tf]
    cmp eax,[coh_tr_F]
    jae .ct3_next_t
    mov dword [coh_tc],0
.ct3_c:
    mov eax,[coh_tc]
    cmp eax,[coh_tr_C]
    jae .ct3_next_f
    mov eax,[coh_tt]
    imul eax,[coh_tr_F]
    add eax,[coh_tf]
    imul eax,[coh_tr_SS]
    add eax,[coh_tc]
    mov r8,[coh_tr_src]
    movss xmm0,[r8+rax*4]
    mov eax,[coh_tt]
    imul eax,[coh_tr_C]
    imul eax,[coh_tr_F]
    mov edx,[coh_tc]
    imul edx,[coh_tr_F]
    add eax,edx
    add eax,[coh_tf]
    mov r8,[coh_tr_dst]
    movss [r8+rax*4],xmm0
    inc dword [coh_tc]
    jmp .ct3_c
.ct3_next_f:
    inc dword [coh_tf]
    jmp .ct3_f
.ct3_next_t:
    inc dword [coh_tt]
    jmp .ct3_t
.ct3_done:
    ret

; ---- coh_dwconv: in-place depthwise stride2 conv on [coh_bufA] ----
coh_dwconv:
    mov dword [coh_c],0
.dw_c:
    mov eax,[coh_c]
    cmp eax,256
    jae .dw_done
    mov r12,[coh_bufA]
    mov eax,[coh_c]
    imul eax,[coh_dw_Tin]
    imul eax,[coh_dw_Fin]
    shl eax,2
    add r12,rax
    mov r13,[coh_bufA]
    mov eax,[coh_c]
    imul eax,[coh_dw_Tout]
    imul eax,[coh_dw_Fout]
    shl eax,2
    add r13,rax
    mov r14,[coh_dw_w]
    mov eax,[coh_c]
    imul eax,36
    add r14,rax
    mov r15,[coh_dw_b]
    mov eax,[coh_c]
    movss xmm15,[r15+rax*4]
    mov dword [coh_oh],0
.dw_oh:
    mov eax,[coh_oh]
    cmp eax,[coh_dw_valid]
    jae .dw_next_c
    mov dword [coh_ow],0
.dw_ow:
    mov eax,[coh_ow]
    cmp eax,[coh_dw_Fout]
    jae .dw_next_oh
    movaps xmm0,xmm15
    xor r8d,r8d
.dw_kh:
    cmp r8d,3
    jae .dw_st
    mov eax,[coh_oh]
    imul eax,2
    add eax,r8d
    dec eax
    jl .dw_kh_nx
    cmp eax,[coh_dw_Tin]
    jae .dw_kh_nx
    imul eax,[coh_dw_Fin]
    mov r9,rax
    xor r10d,r10d
.dw_kw:
    cmp r10d,3
    jae .dw_kh_nx
    mov eax,[coh_ow]
    imul eax,2
    add eax,r10d
    dec eax
    jl .dw_kw_nx
    cmp eax,[coh_dw_Fin]
    jae .dw_kw_nx
    mov edx,r8d
    imul edx,3
    add edx,r10d
    movss xmm1,[r14+rdx*4]
    lea rax,[r9+rax]
    mulss xmm1,[r12+rax*4]
    addss xmm0,xmm1
.dw_kw_nx:
    inc r10d
    jmp .dw_kw
.dw_kh_nx:
    inc r8d
    jmp .dw_kh
.dw_st:
    mov eax,[coh_oh]
    imul eax,[coh_dw_Fout]
    add eax,[coh_ow]
    movss [r13+rax*4],xmm0
    inc dword [coh_ow]
    jmp .dw_ow
.dw_next_oh:
    inc dword [coh_oh]
    jmp .dw_oh
.dw_next_c:
    inc dword [coh_c]
    jmp .dw_c
.dw_done:
    ret

; ---- coh_gemv_splitk: globals coh_gw/coh_gx/coh_gy/coh_gm/coh_gkorig/coh_gbatch ----
; For each 1024-col slice: copy x slice into coh_sx [batch][1024] (zero-padded),
; launch coh_gemv K=1024 with w offset s*1088, row_stride=(Korig/32)*34,
; flags=add_res for slices>0.
coh_gemv_splitk:
    push r12
    push r13
    mov rax,[coh_gw]
    mov [coh_gw0],rax
    mov rax,[coh_gx]
    mov [coh_gx0],rax
    mov eax,[coh_gkorig]
    add eax,1023
    shr eax,10
    mov r12d,eax            ; nslices
    mov dword [coh_sk_s],0
.sk_lp:
    mov eax,[coh_sk_s]
    cmp eax,r12d
    jae .sk_done
    mov dword [coh_sk_b],0
.sk_b:
    mov eax,[coh_sk_b]
    cmp eax,[coh_gbatch]
    jae .sk_launch
    ; zero sx row
    mov rdi,[coh_sx_ptr]
    mov eax,[coh_sk_b]
    shl eax,12            ; byte offset b*1024 floats*4 = b<<12
    add rdi,rax
    xor eax,eax
    mov ecx,1024
    cld
    rep stosd
    ; copy cols [s*1024, min(Korig,(s+1)*1024))
    mov eax,[coh_sk_s]
    shl eax,10            ; col0
    mov r13d,eax
    mov eax,[coh_gkorig]
    mov edx,[coh_sk_s]
    inc edx
    shl edx,10            ; col1 = min(Korig, (s+1)*1024)
    cmp eax,edx
    jbe .sk_ce_ok
    mov eax,edx
.sk_ce_ok:
    mov r14d,eax          ; col_end in r14d (preserved? no calls in copy loop below)
    mov r8,[coh_gx0]
    mov eax,[coh_sk_b]
    imul eax,[coh_gkorig]
    shl eax,2
    add r8,rax            ; gx row ptr
    mov r9,[coh_sx_ptr]
    mov eax,[coh_sk_b]
    shl eax,12
    add r9,rax            ; sx row ptr (byte offset b*1024*4: shl12 = *4096 ✓)
    mov ecx,r13d
.sk_cp_lp:
    cmp ecx,r14d
    jae .sk_cp_done
    mov edx,ecx
    sub edx,r13d
    movss xmm0,[r8+rcx*4]
    movss [r9+rdx*4],xmm0
    inc ecx
    jmp .sk_cp_lp
.sk_cp_done:
    inc dword [coh_sk_b]
    jmp .sk_b
.sk_launch:
    mov eax,[coh_gkorig]
    shr eax,5
    imul eax,34
    mov [coh_gk_stride],eax
    mov dword [coh_gk],1024
    mov rax,[coh_gw0]
    mov edx,[coh_sk_s]
    imul edx,1088
    add rax,rdx
    mov [coh_gw],rax
    mov rax,[coh_sx_ptr]
    mov [coh_gx],rax
    cmp dword [coh_sk_s],0
    je .sk_f0
    mov dword [coh_gflags],1
    jmp .sk_call
.sk_f0:
    mov dword [coh_gflags],0
.sk_call:
    call coh_gemv
    inc dword [coh_sk_s]
    jmp .sk_lp
.sk_done:
    mov dword [coh_gflags],0
    mov dword [coh_gk_stride],0
    pop r13
    pop r12
    ret

; ---- coh_rmsnorm: src=[coh_gx] dst=[coh_gy] w=[coh_bias_ptr] rows=[coh_brows] cols=[coh_bcols] ----
coh_rmsnorm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov dword [coh_rn_i],0
.rn_row:
    mov eax,[coh_rn_i]
    cmp eax,[coh_brows]
    jae .rn_done
    xorps xmm0,xmm0
    mov r12,[coh_gx]
    mov eax,[coh_rn_i]
    imul eax,[coh_bcols]
    shl eax,2
    add r12,rax
    xor r13d,r13d
.rn_sum:
    cmp r13d,[coh_bcols]
    jae .rn_mean
    movss xmm1,[r12+r13*4]
    mulss xmm1,xmm1
    addss xmm0,xmm1
    inc r13d
    jmp .rn_sum
.rn_mean:
    mov eax,[coh_bcols]
    cvtsi2ss xmm1,eax
    divss xmm0,xmm1
    addss xmm0,[k_coh_rmseps]
    sqrtss xmm0,xmm0
    movss xmm1,[k_coh_one]
    divss xmm1,xmm0
    mov r14,[coh_bias_ptr]
    mov r15,[coh_gy]
    mov eax,[coh_rn_i]
    imul eax,[coh_bcols]
    shl eax,2
    add r15,rax
    xor r13d,r13d
.rn_apply:
    cmp r13d,[coh_bcols]
    jae .rn_next
    movss xmm0,[r12+r13*4]
    mulss xmm0,xmm1
    mulss xmm0,[r14+r13*4]
    movss [r15+r13*4],xmm0
    inc r13d
    jmp .rn_apply
.rn_next:
    inc dword [coh_rn_i]
    jmp .rn_row
.rn_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---- coh_exp2: xmm0=2^x (scalar SSE poly), clobbers xmm1-xmm5,eax ----
coh_exp2:
    roundss xmm1,xmm0,4
    movaps xmm2,xmm1
    cvttps2dq xmm2,xmm2
    movd eax,xmm2
    add eax,127
    shl eax,23
    movd xmm2,eax
    subss xmm0,xmm1
    mulss xmm0,[k_coh_ln2f]
    movss xmm1,[k_ce7]
    mulss xmm1,xmm0
    addss xmm1,[k_ce6]
    mulss xmm1,xmm0
    addss xmm1,[k_ce5]
    mulss xmm1,xmm0
    addss xmm1,[k_ce4]
    mulss xmm1,xmm0
    addss xmm1,[k_ce3]
    mulss xmm1,xmm0
    addss xmm1,[k_ce2]
    mulss xmm1,xmm0
    addss xmm1,[k_coh_one]
    mulss xmm1,xmm0
    addss xmm1,[k_coh_one]
    mulss xmm1,xmm2
    movaps xmm0,xmm1
    ret

; ---- coh_exp_f32: xmm0=e -> exp(e) ----
coh_exp_f32:
    mulss xmm0,[k_coh_log2e]
    jmp coh_exp2

; ---- coh_qknorm: rdi=buf[13][1280], rsi=w[160] per-head in-place ----
coh_qknorm:
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13,rsi
    mov dword [coh_qk_t],0
.qk_t:
    mov eax,[coh_qk_t]
    cmp eax,13
    jae .qk_done
    mov dword [coh_qk_h],0
.qk_h:
    mov eax,[coh_qk_h]
    cmp eax,8
    jae .qk_next_t
    mov eax,[coh_qk_t]
    shl eax,8
    lea eax,[eax+eax*4]
    mov edx,[coh_qk_h]
    shl edx,5
    lea edx,[edx+edx*4]
    add eax,edx
    shl eax,2
    lea r14,[r12+rax]
    xorps xmm0,xmm0
    xor ecx,ecx
.qk_sum:
    cmp ecx,160
    jae .qk_mean
    movss xmm1,[r14+rcx*4]
    mulss xmm1,xmm1
    addss xmm0,xmm1
    inc ecx
    jmp .qk_sum
.qk_mean:
    divss xmm0,[k_coh_160f]
    addss xmm0,[k_coh_rmseps]
    sqrtss xmm0,xmm0
    movss xmm1,[k_coh_one]
    divss xmm1,xmm0
    xor ecx,ecx
.qk_apply:
    cmp ecx,160
    jae .qk_next_h
    movss xmm0,[r14+rcx*4]
    mulss xmm0,xmm1
    mulss xmm0,[r13+rcx*4]
    movss [r14+rcx*4],xmm0
    inc ecx
    jmp .qk_apply
.qk_next_h:
    inc dword [coh_qk_h]
    jmp .qk_h
.qk_next_t:
    inc dword [coh_qk_t]
    jmp .qk_t
.qk_done:
    pop r14
    pop r13
    pop r12
    ret

; ---- coh_rope_tables: cos/sin [13][160] into coh_cos_ptr/coh_sin_ptr ----
coh_rope_tables:
    push r12
    mov dword [coh_rt_i],0
.rt_i:
    mov eax,[coh_rt_i]
    cmp eax,80
    jae .rt_done
    cvtsi2ss xmm0,eax
    mulss xmm0,[k_coh_inv80]
    mulss xmm0,[k_coh_negln10000]
    mulss xmm0,[k_coh_log2e]
    call coh_exp2
    movss [coh_rt_inv],xmm0
    mov dword [coh_rt_t],0
.rt_t:
    mov eax,[coh_rt_t]
    cmp eax,13
    jae .rt_next_i
    cvtsi2ss xmm0,eax
    mulss xmm0,[coh_rt_inv]
    movss [coh_rt_tmp],xmm0
    fld dword [coh_rt_tmp]
    fcos
    fstp dword [coh_rt_val]
    mov eax,[coh_rt_t]
    shl eax,7
    mov edx,eax
    shr edx,2
    add eax,edx
    add eax,[coh_rt_i]
    mov r12,[coh_cos_ptr]
    movss xmm0,[coh_rt_val]
    movss [r12+rax*4],xmm0
    add eax,80
    movss [r12+rax*4],xmm0
    fld dword [coh_rt_tmp]
    fsin
    fstp dword [coh_rt_val]
    mov eax,[coh_rt_t]
    shl eax,7
    mov edx,eax
    shr edx,2
    add eax,edx
    add eax,[coh_rt_i]
    mov r12,[coh_sin_ptr]
    movss xmm0,[coh_rt_val]
    movss [r12+rax*4],xmm0
    add eax,80
    movss [r12+rax*4],xmm0
    inc dword [coh_rt_t]
    jmp .rt_t
.rt_next_i:
    inc dword [coh_rt_i]
    jmp .rt_i
.rt_done:
    pop r12
    ret

; ---- coh_rope_apply: rdi=buf[13][1280] in-place, tables ready ----
coh_rope_apply:
    push r12
    push r15
    mov r12,rdi
    xor r13d,r13d
.rp_t:
    cmp r13d,13
    jae .rp_done
    xor r14d,r14d
.rp_h:
    cmp r14d,8
    jae .rp_next_t
    mov eax,r13d
    shl eax,8
    lea eax,[eax+eax*4]
    mov edx,r14d
    shl edx,5
    lea edx,[edx+edx*4]
    add eax,edx
    shl eax,2
    lea r15,[r12+rax]
    xor ecx,ecx
.rp_j:
    cmp ecx,80
    jae .rp_next_h
    mov eax,r13d
    shl eax,7
    mov edx,eax
    shr edx,2
    add eax,edx
    add eax,ecx
    mov r8,[coh_cos_ptr]
    movss xmm0,[r8+rax*4]
    mov r8,[coh_sin_ptr]
    movss xmm1,[r8+rax*4]
    movss xmm2,[r15+rcx*4]
    movss xmm3,[r15+rcx*4+320]
    movaps xmm4,xmm2
    mulss xmm4,xmm0
    movaps xmm5,xmm3
    mulss xmm5,xmm1
    subss xmm4,xmm5
    mulss xmm3,xmm0
    mulss xmm2,xmm1
    addss xmm3,xmm2
    movss [r15+rcx*4],xmm4
    movss [r15+rcx*4+320],xmm3
    inc ecx
    jmp .rp_j
.rp_next_h:
    inc r14d
    jmp .rp_h
.rp_next_t:
    inc r13d
    jmp .rp_t
.rp_done:
    pop r15
    pop r12
    ret

; ---- coh_attn_compute: Q/K/V -> coh_att_ptr (CPU, T=13,H=8,HD=160) ----
coh_attn_compute:
    push r12
    push r13
    push r14
    mov rdi,[coh_att_ptr]
    xor eax,eax
    mov ecx,13*1280
    cld
    rep stosd
    mov dword [coh_at_h],0
.at_h:
    mov eax,[coh_at_h]
    cmp eax,8
    jae .at_done
    mov dword [coh_at_t],0
.at_t:
    mov eax,[coh_at_t]
    cmp eax,13
    jae .at_next_h
    mov dword [coh_at_s],0
.at_s:
    mov eax,[coh_at_s]
    cmp eax,13
    jae .at_softmax
    xorps xmm0,xmm0
    mov dword [coh_at_d],0
.at_d:
    mov eax,[coh_at_d]
    cmp eax,160
    jae .at_dot_done
    mov eax,[coh_at_t]
    shl eax,8
    lea eax,[eax+eax*4]
    mov edx,[coh_at_h]
    shl edx,5
    lea edx,[edx+edx*4]
    add eax,edx
    add eax,[coh_at_d]
    mov r12,[coh_q_ptr]
    movss xmm1,[r12+rax*4]
    mov eax,[coh_at_s]
    shl eax,8
    lea eax,[eax+eax*4]
    mov edx,[coh_at_h]
    shl edx,5
    lea edx,[edx+edx*4]
    add eax,edx
    add eax,[coh_at_d]
    mov r13,[coh_k_ptr]
    mulss xmm1,[r13+rax*4]
    addss xmm0,xmm1
    inc dword [coh_at_d]
    jmp .at_d
.at_dot_done:
    mulss xmm0,[k_coh_scale160]
    mov eax,[coh_at_s]
    movss [coh_scores+rax*4],xmm0
    inc dword [coh_at_s]
    jmp .at_s
.at_softmax:
    movss xmm1,[k_coh_neginf]
    xor ecx,ecx
.at_max_lp:
    cmp ecx,13
    jae .at_max_done
    movss xmm0,[coh_scores+rcx*4]
    maxss xmm1,xmm0
    inc ecx
    jmp .at_max_lp
.at_max_done:
    movss [coh_at_max],xmm1
    xorps xmm0,xmm0
    movss [coh_at_sum],xmm0
    mov dword [coh_at_s],0
.at_exp_lp:
    mov eax,[coh_at_s]
    cmp eax,13
    jae .at_norm
    movss xmm0,[coh_scores+rax*4]
    subss xmm0,[coh_at_max]
    call coh_exp_f32
    mov eax,[coh_at_s]
    movss [coh_scores+rax*4],xmm0
    addss xmm0,[coh_at_sum]
    movss [coh_at_sum],xmm0
    inc dword [coh_at_s]
    jmp .at_exp_lp
.at_norm:
    mov dword [coh_at_s],0
.at_norm_lp:
    mov eax,[coh_at_s]
    cmp eax,13
    jae .at_accum
    movss xmm0,[coh_scores+rax*4]
    divss xmm0,[coh_at_sum]
    mov eax,[coh_at_s]
    movss [coh_scores+rax*4],xmm0
    inc dword [coh_at_s]
    jmp .at_norm_lp
.at_accum:
    mov dword [coh_at_s],0
.at_acc_s:
    mov eax,[coh_at_s]
    cmp eax,13
    jae .at_next_t
    mov dword [coh_at_d],0
.at_acc_d:
    mov eax,[coh_at_d]
    cmp eax,160
    jae .at_acc_next_s
    mov eax,[coh_at_t]
    shl eax,8
    lea eax,[eax+eax*4]
    mov edx,[coh_at_h]
    shl edx,5
    lea edx,[edx+edx*4]
    add eax,edx
    add eax,[coh_at_d]
    mov r12,[coh_att_ptr]
    mov r14d,eax
    mov eax,[coh_at_s]
    shl eax,8
    lea eax,[eax+eax*4]
    mov edx,[coh_at_h]
    shl edx,5
    lea edx,[edx+edx*4]
    add eax,edx
    add eax,[coh_at_d]
    mov r13,[coh_v_ptr]
    movss xmm0,[r13+rax*4]
    mov eax,[coh_at_s]
    mulss xmm0,[coh_scores+rax*4]
    addss xmm0,[r12+r14*4]
    movss [r12+r14*4],xmm0
    inc dword [coh_at_d]
    jmp .at_acc_d
.at_acc_next_s:
    inc dword [coh_at_s]
    jmp .at_acc_s
.at_next_t:
    inc dword [coh_at_t]
    jmp .at_t
.at_next_h:
    inc dword [coh_at_h]
    jmp .at_h
.at_done:
    pop r14
    pop r13
    pop r12
    ret

; ---- coh_glu: pw[13][2560] -> glu[13][1280], glu=a*sigmoid(b) ----
coh_glu:
    push r12
    push r13
    mov dword [coh_gl_t],0
.gl_t:
    mov eax,[coh_gl_t]
    cmp eax,13
    jae .gl_done
    mov dword [coh_gl_d],0
.gl_d:
    mov eax,[coh_gl_d]
    cmp eax,1280
    jae .gl_next_t
    mov eax,[coh_gl_t]
    shl eax,9
    lea eax,[eax+eax*4]
    mov edx,[coh_gl_d]
    add eax,edx
    mov r12,[coh_pw_ptr]
    movss xmm0,[r12+rax*4]
    movss [coh_gl_a],xmm0
    add eax,1280
    movss xmm0,[r12+rax*4]
    mulss xmm0,[k_coh_negone]
    call coh_exp_f32
    addss xmm0,[k_coh_one]
    movss xmm1,[k_coh_one]
    divss xmm1,xmm0
    movss xmm2,[coh_gl_a]
    mulss xmm2,xmm1
    mov eax,[coh_gl_t]
    shl eax,8
    lea eax,[eax+eax*4]
    add eax,[coh_gl_d]
    mov r13,[coh_glu_ptr]
    movss [r13+rax*4],xmm2
    inc dword [coh_gl_d]
    jmp .gl_d
.gl_next_t:
    inc dword [coh_gl_t]
    jmp .gl_t
.gl_done:
    pop r13
    pop r12
    ret

; ---- coh_dwconv9: glu[t][c] -> conv[t][c], dw[c][9] RAM, bias[c] RAM ----
coh_dwconv9:
    push r12
    push r13
    push r14
    mov dword [coh_dw_t],0
.dw_t:
    mov eax,[coh_dw_t]
    cmp eax,13
    jae .dw_done
    mov dword [coh_dw_c],0
.dw_c:
    mov eax,[coh_dw_c]
    cmp eax,1280
    jae .dw_next_t
    mov r14,[coh_dwb_ptr]
    mov ecx,[coh_dw_c]
    movss xmm0,[r14+rcx*4]
    mov dword [coh_dw_tap],0
.dw_tap:
    mov eax,[coh_dw_tap]
    cmp eax,9
    jae .dw_store
    mov eax,[coh_dw_t]
    add eax,[coh_dw_tap]
    sub eax,4
    cmp eax,0
    jl .dw_skip
    cmp eax,13
    jae .dw_skip
    mov r12d,eax
    shl eax,8
    lea eax,[eax+eax*4]
    add eax,[coh_dw_c]
    mov r12,[coh_glu_ptr]
    movss xmm1,[r12+rax*4]
    mov eax,[coh_dw_c]
    imul eax,9
    add eax,[coh_dw_tap]
    mov r13,[coh_dw_ptr]
    mulss xmm1,[r13+rax*4]
    addss xmm0,xmm1
.dw_skip:
    inc dword [coh_dw_tap]
    jmp .dw_tap
.dw_store:
    mov eax,[coh_dw_t]
    shl eax,8
    lea eax,[eax+eax*4]
    add eax,[coh_dw_c]
    mov r12,[coh_conv_ptr]
    movss [r12+rax*4],xmm0
    inc dword [coh_dw_c]
    jmp .dw_c
.dw_next_t:
    inc dword [coh_dw_t]
    jmp .dw_t
.dw_done:
    pop r14
    pop r13
    pop r12
    ret


; ---- coh_build_name(rsi=suffix) -> rax=coh_name_buf = "enc."+dec(coh_enc_i)+suffix ----
coh_build_name:
    lea rdi,[coh_name_buf]
    mov dword [rdi],0x2e636e65
    add rdi,4
    mov eax,[coh_enc_i]
    xor edx,edx
    mov ecx,10
    div ecx
    test eax,eax
    jz .bn_low
    add al,48
    mov [rdi],al
    inc rdi
.bn_low:
    add dl,48
    mov [rdi],dl
    inc rdi
.bn_cp:
    mov al,[rsi]
    mov [rdi],al
    inc rdi
    inc rsi
    test al,al
    jnz .bn_cp
    lea rax,[coh_name_buf]
    ret

; ---- coh_stage_named(rsi=suffix) -> rax=VRAM va ----
coh_stage_named:
    call coh_build_name
    mov rdi,rax
    jmp coh_stage_w

; ---- coh_ram_named(rsi=suffix) -> rax=RAM ptr ----
coh_ram_named:
    call coh_build_name
    mov rdi,rax
    jmp coh_ram_ptr


; ---- coh_stage_into(rdi=name): stage tensor into reusable coh_wbig VRAM buf ----
coh_stage_into:
    push r12
    push r13
    call gg_tensor
    mov r12,[rax+tensor.offset]
    add r12,[data_base]
    mov r13,[rax+tensor.bytes]
    mov rdi,[stage]
    mov rsi,r12
    mov rdx,r13
    call stream_to_gpu
    mov rdi,[coh_wbig_ptr]
    mov rsi,[stage]
    mov rdx,r13
    call gpu_dma_copy
    sfence
    mov rax,[coh_wbig_ptr]
    pop r13
    pop r12
    ret

coh_stage_named_into:
    call coh_build_name
    mov rdi,rax
    jmp coh_stage_into

; ---- coh_qknorm128: rdi=buf[13][1024], rsi=w[128] per-head in-place ----
coh_qknorm128:
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13,rsi
    mov dword [coh_qk_t],0
.qk128_t:
    mov eax,[coh_qk_t]
    cmp eax,13
    jae .qk128_done
    mov dword [coh_qk_h],0
.qk128_h:
    mov eax,[coh_qk_h]
    cmp eax,8
    jae .qk128_next_t
    mov eax,[coh_qk_t]
    shl eax,10
    mov edx,[coh_qk_h]
    shl edx,7
    add eax,edx
    shl eax,2
    lea r14,[r12+rax]
    xorps xmm0,xmm0
    xor ecx,ecx
.qk128_sum:
    cmp ecx,128
    jae .qk128_mean
    movss xmm1,[r14+rcx*4]
    mulss xmm1,xmm1
    addss xmm0,xmm1
    inc ecx
    jmp .qk128_sum
.qk128_mean:
    divss xmm0,[k_coh_128f]
    addss xmm0,[k_coh_rmseps]
    sqrtss xmm0,xmm0
    movss xmm1,[k_coh_one]
    divss xmm1,xmm0
    xor ecx,ecx
.qk128_apply:
    cmp ecx,128
    jae .qk128_next_h
    movss xmm0,[r14+rcx*4]
    mulss xmm0,xmm1
    mulss xmm0,[r13+rcx*4]
    movss [r14+rcx*4],xmm0
    inc ecx
    jmp .qk128_apply
.qk128_next_h:
    inc dword [coh_qk_h]
    jmp .qk128_h
.qk128_next_t:
    inc dword [coh_qk_t]
    jmp .qk128_t
.qk128_done:
    pop r14
    pop r13
    pop r12
    ret

vis_pipe_ret:
    ret
vis_after_pipeline:
    ; Populate shared HUD metrics struct (exact geometry + VRAM breakdown + 64K ctx)
    mov rbx,[bm_env_ptr]
    mov rbx,[rbx+ENV_HUD_METRICS]
    mov qword [rbx+HM_CTX_POS],0
    mov rax,[max_seq]
    mov [rbx+HM_CTX_MAX],rax
    mov rax,[nlayer]
    mov [rbx+HM_LAYERS],rax
    mov rcx,[experts]
    mov [rbx+HM_EXPERTS],rcx
    xor edx,edx
    test rcx,rcx
    setnz dl
    mov [rbx+HM_IS_35B],edx
    mov rax,[data_bytes]
    shr rax,20
    mov [rbx+HM_WTS_MB],rax
    mov [bm_wts_mb],rax
    ; Exact FP16 KV MiB = (nlayer - nlinear + mtp_ready) * 2 * kv_bytes / 1 MiB
    mov rax,[nlayer]
    sub rax,[nlinear]
    movzx edx,byte [mtp_ready]
    add rax,rdx
    shl rax,1
    imul rax,[kv_bytes]
    shr rax,20
    mov [rbx+HM_KV_MB],rax
    mov [bm_kv_mb],rax
    mov dword [rbx+HM_INFERRING],0
    mov dword [rbx+HM_THINK_ON],0

    ; Register model-agnostic hal/llm_ops.inc vtable in BOOTX64.EFI!
    mov rax,[bm_env_ptr]
    mov rbx,[rax+ENV_LLM_OPS]
    test rbx,rbx
    jz .skip_ops
    lea rcx,[bm_llm_reset]
    mov [rbx+LLM_OPS_RESET],rcx
    lea rcx,[bm_llm_encode]
    mov [rbx+LLM_OPS_ENCODE],rcx
    lea rcx,[bm_llm_decode_piece]
    mov [rbx+LLM_OPS_DECODE_PIECE],rcx
    lea rcx,[bm_llm_prefill]
    mov [rbx+LLM_OPS_PREFILL],rcx
    lea rcx,[bm_llm_greedy_head]
    mov [rbx+LLM_OPS_GREEDY_HEAD],rcx
    lea rcx,[bm_llm_decode_step]
    mov [rbx+LLM_OPS_DECODE_STEP],rcx
    lea rcx,[bm_llm_commit_last]
    mov [rbx+LLM_OPS_COMMIT_LAST],rcx
    lea rcx,[bm_llm_get_info]
    mov [rbx+LLM_OPS_GET_INFO],rcx
    lea rcx,[bm_llm_ctx_switch]
    mov [rbx+LLM_OPS_CTX_SWITCH],rcx
    lea rcx,[bm_llm_ctx_reset]
    mov [rbx+LLM_OPS_CTX_RESET],rcx
.skip_ops:

    ; Bring up bare-metal NIC + DHCPv4 AFTER 20.5 GiB GPU weight upload so
    ; the e1000 RX ring never overflows during boot!
    mov rax,[bm_env_ptr]
    call [rax+ENV_NET_INIT]

    ; Hand control to the model-agnostic Self-Evolving Bare-Metal OS!
    mov rax,[bm_env_ptr]
    call [rax+ENV_OS_RUN]

bm_return:
    mov rsp,[bm_saved_rsp]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Dynamic GGUF Metadata Extraction (general.name & general.architecture)
; Supports Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, Qwen3.5-0.8B, etc. automatically!
; ============================================================================
section .text
bm_copy_gguf_str:
    ; rdi=dst, esi=max_chars, rdx=gg_meta_val_ptr -> eax=1 copied / 0 absent
    test rdx,rdx
    jz .no
    cmp dword [rdx],8                   ; GGUF_TYPE_STRING
    jne .no
    mov rcx,[rdx+4]                     ; string byte length
    test rcx,rcx
    jz .no
    cmp rcx,rsi
    jbe .len_ok
    mov rcx,rsi
.len_ok:
    lea r8,[rdx+12]
    xor r9d,r9d
.cp:
    cmp r9,rcx
    jae .fin
    mov al,[r8+r9]
    cmp al,32
    jb .fin
    cmp al,126
    ja .fin
    mov [rdi+r9],al
    inc r9
    jmp .cp
.fin:
    mov byte [rdi+r9],0
    test r9,r9
    jz .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

bm_copy_zstr:
    ; rdi=dst, rsi=src_zstr
.lp:
    mov al,[rsi]
    mov [rdi],al
    inc rsi
    inc rdi
    test al,al
    jnz .lp
    ret

bm_extract_gguf_meta:
    push rbx
    ; 1. general.name -> bm_model_name
    lea rdi,[k_gg_name]
    call gg_meta
    lea rdi,[bm_model_name]
    mov esi,48
    mov rdx,rax
    call bm_copy_gguf_str
    test eax,eax
    jnz .have_name
    lea rdi,[bm_model_name]
    lea rsi,[k_def_name_08b]
    cmp qword [experts],0
    je .def_nm
    lea rsi,[k_def_name_35b]
.def_nm:
    call bm_copy_zstr

.have_name:
    ; 2. general.architecture -> bm_model_arch
    lea rdi,[k_gg_arch]
    call gg_meta
    lea rdi,[bm_model_arch]
    mov esi,24
    mov rdx,rax
    call bm_copy_gguf_str
    test eax,eax
    jnz .have_arch
    lea rdi,[bm_model_arch]
    lea rsi,[arch_dense]
    cmp qword [experts],0
    je .def_ar
    lea rsi,[arch_moe]
.def_ar:
    call bm_copy_zstr

.have_arch:
    ; 3. Derive short prompt/badge prefix bm_model_short (up to first '-'/' ' or 12 chars)
    lea rsi,[bm_model_name]
    lea rdi,[bm_model_short]
    xor ecx,ecx
.sh_lp:
    cmp ecx,12
    jae .sh_end
    mov al,[rsi+rcx]
    test al,al
    jz .sh_end
    cmp al,'-'
    je .sh_end
    cmp al,' '
    je .sh_end
    mov [rdi+rcx],al
    inc ecx
    jmp .sh_lp
.sh_end:
    mov byte [rdi+rcx],0
    test ecx,ecx
    jnz .done
    lea rdi,[bm_model_short]
    lea rsi,[k_def_short]
    call bm_copy_zstr
.done:
    pop rbx
    ret

; ============================================================================
; hal/llm_ops.inc SysV-ABI Implementations (all preserve rbx,rbp,r12-r15!)
; ============================================================================
bm_llm_reset:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    call clear_state
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_HUD_METRICS]
    mov qword [rcx+HM_CTX_POS],0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; u64 bm_llm_encode(rdi=text, rsi=len, rdx=out_ids, rcx=max_ids) -> rax=count
bm_llm_encode:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    test rsi,rsi
    jz .zero
    test rcx,rcx
    jz .zero
    ; Clamp input byte length to min(len, max_ids, 65536) because BPE emits <= 1 tok/byte!
    cmp rsi,rcx
    jbe .c1
    mov rsi,rcx
.c1:
    mov rax,65536
    cmp rsi,rax
    jbe .c2
    mov rsi,rax
.c2:
    mov rbp,rdx                         ; save out_ids start
    ; encode_text(rsi=text, rdx=len, rdi=out_ids) -> rdi=out_end
    mov rax,rdi                         ; text
    mov rdi,rdx                         ; out_ids
    mov rdx,rsi                         ; len
    mov rsi,rax                         ; text
    call encode_text
    mov rax,rdi
    sub rax,rbp
    shr rax,2
    jmp .out
.zero:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; (rax=bytes_ptr, rdx=len) bm_llm_decode_piece(edi=tok_id)
bm_llm_decode_piece:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    call decode_token_piece             ; returns rsi=merge_buf, rdx=len
    mov rax,rsi
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; void bm_llm_prefill(rdi=ids_ptr, rsi=count)
bm_llm_prefill:
    cmp byte [is_granite],0
    je .trig_no
    mov rax,[bm_env_ptr]
    mov rcx,[rax+280]
    test rcx,rcx
    jnz .trig_posset
    mov byte [g_img_inject],0
    jmp .trig_chk
.trig_posset:
    mov [g_img_pos],rcx
    mov byte [g_img_inject],1
.trig_chk:
    cmp qword [rax+288],0
    je .trig_no
    mov qword [rax+288],0
    cmp qword [g_ppm_buf],0
    je .trig_no
    push rdi
    push rsi
    push rbp
    mov rsi,[g_ppm_buf]
    call ppm_parse
    call vis_pipeline
    pop rbp
    pop rsi
    pop rdi
.trig_no:
    push rbx
    cmp byte [vram_blob],0
    je .llm_wts_base
    mov rax,[ctx_active]
    mov rax,[ctx_wts+rax*8]
    jmp .llm_wts_set
.llm_wts_base:
    mov rax,[wts_base]
.llm_wts_set:
    mov [weights],rax
    push rbp
    push r12
    push r13
    push r14
    push r15
    test rsi,rsi
    jz .done
    mov rdx,rsi
    mov rsi,rdi
    call bm_prefill_ids
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_HUD_METRICS]
    mov rax,[position]
    mov [rcx+HM_CTX_POS],rax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; eax=tok_id bm_llm_greedy_head(void)
bm_llm_greedy_head:
    push rbx
    cmp byte [vram_blob],0
    je .llm_wts_base
    mov rax,[ctx_active]
    mov rax,[ctx_wts+rax*8]
    jmp .llm_wts_set
.llm_wts_base:
    mov rax,[wts_base]
.llm_wts_set:
    mov [weights],rax
    push rbp
    push r12
    push r13
    push r14
    push r15
    call greedy_head
.ds_skip_G:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; eax=tok_id bm_llm_decode_step(edi=tok_id)
bm_llm_decode_step:
    push rbx
    cmp byte [vram_blob],0
    je .llm_wts_base
    mov rax,[ctx_active]
    mov rax,[ctx_wts+rax*8]
    jmp .llm_wts_set
.llm_wts_base:
    mov rax,[wts_base]
.llm_wts_set:
    mov [weights],rax
    push rbp
    push r12
    push r13
    push r14
    push r15
    call decode_step_and_head
.ds_skip_D:
    push rax
    mov rcx,[bm_env_ptr]
    mov rcx,[rcx+ENV_HUD_METRICS]
    mov rdx,[position]
    mov [rcx+HM_CTX_POS],rdx
    pop rax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; void bm_llm_commit_last(edi=tok_id)
bm_llm_commit_last:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [bm_last_tok],edi
    lea rsi,[bm_last_tok]
    mov edx,1
    call forward
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_HUD_METRICS]
    mov rax,[position]
    mov [rcx+HM_CTX_POS],rax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; void bm_llm_get_info(rdi=out_llm_info_128b)
bm_llm_ctx_switch:
    jmp bm_ctx_switch
bm_llm_ctx_reset:
    jmp bm_ctx_reset_slot
bm_llm_get_info:
    lea rax,[bm_model_name]
    mov [rdi+LLM_INFO_NAME_PTR],rax
    lea rax,[bm_model_arch]
    mov [rdi+LLM_INFO_ARCH_PTR],rax
    mov rax,[position]
    mov [rdi+LLM_INFO_CTX_POS],rax
    mov rax,[max_seq]
    mov [rdi+LLM_INFO_CTX_MAX],rax
    mov rax,[nlayer]
    mov [rdi+LLM_INFO_N_LAYERS],rax
    mov rax,[experts]
    mov [rdi+LLM_INFO_N_EXPERTS],rax
    mov eax,[tok_start]
    mov [rdi+LLM_INFO_TOK_IM_START],eax
    mov eax,[tok_end]
    mov [rdi+LLM_INFO_TOK_IM_END],eax
    mov eax,[tok_think]
    mov [rdi+LLM_INFO_TOK_THINK_S],eax
    mov eax,[tok_think_end]
    mov [rdi+LLM_INFO_TOK_THINK_E],eax
    mov dword [rdi+LLM_INFO_FAMILY_ID],0 ; FAM_QWEN_CHATML
    mov dword [rdi+LLM_INFO_FLAGS],1     ; has_think_tokens
    lea rax,[bm_model_short]
    mov [rdi+LLM_INFO_SHORT_PTR],rax
    mov rax,[bm_wts_mb]
    mov [rdi+LLM_INFO_WTS_MB],rax
    mov rax,[bm_kv_mb]
    mov [rdi+LLM_INFO_KV_MB],rax
    mov eax,[bm_tok_tr_open]
    mov [rdi+LLM_INFO_TOK_TR_OPEN],eax
    mov eax,[bm_tok_tr_close]
    mov [rdi+LLM_INFO_TOK_TR_CLOSE],eax
    mov eax,[tok_eos]
    mov [rdi+LLM_INFO_TOK_EOS],eax
    ret

bm_prefill_ids:
.bpi_skip:
    mov [bm_chunk_in],rsi
    mov [bm_chunk_rem],rdx
.lp:
    mov rdx,[bm_chunk_rem]
    test rdx,rdx
    jz .done
    mov eax,CHUNK
    cmp rdx,rax
    cmova rdx,rax
    mov [bm_chunk_sz],rdx
    mov rsi,[bm_chunk_in]
    call forward
    mov rax,[bm_env_ptr]
    call [rax+ENV_NET_POLL_RX]
    mov rax,[bm_chunk_sz]
    sub [bm_chunk_rem],rax
    shl rax,2
    add [bm_chunk_in],rax
    jmp .lp
.done:
    ret

; ============================================================================
; Bare-Metal Shims replacing nvrm.o & syscalls.o (ZERO Linux syscalls!)
; ============================================================================
gpu_init:
    xor eax,eax
    ret

gpu_alloc:
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_GPU_ALLOC]

gpu_dma_copy:
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_GPU_DMA_COPY]

bm_blob_read:
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_BLOB_READ]

gpu_submit_compute:
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_GPU_SUBMIT]

gpu_wait_u64:
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_GPU_WAIT_U64]

gpu_fill_qmd_base:
    mov r10,rcx
    mov rax,[bm_env_ptr]
    jmp [rax+ENV_GPU_FILL_QMD]

bm_emit:
    push rcx
    mov rcx,[bm_env_ptr]
    call [rcx+ENV_EMIT]
    pop rcx
    ret

bm_emit_ser:
    push rcx
    mov rcx,[bm_env_ptr]
    call [rcx+ENV_EMIT_SER]
    pop rcx
    ret

sys_openat_ro:
    mov eax,3
    ret

sys_fstat:
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_GGUF_SIZE]
    mov [rsi+48],rax
    xor eax,eax
    ret

sys_mmap_file:
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_GGUF_BASE]
    ret

sys_close:
    xor eax,eax
    ret

sys_write_all:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13,rdx
    xor ebx,ebx
.lp:
    cmp rbx,r13
    jae .done
    movzx eax,byte [r12+rbx]
    cmp al,10
    jne .not_nl
    mov al,13
    call bm_emit
    mov al,10
    call bm_emit
    jmp .nxt
.not_nl:
    cmp al,9
    jne .not_tab
    mov al,' '
    call bm_emit
    call bm_emit
    jmp .nxt
.not_tab:
    cmp al,32
    jb .nxt
    cmp al,126
    jbe .raw
    call bm_emit_ser
    jmp .nxt
.raw:
    call bm_emit
.nxt:
    inc rbx
    jmp .lp
.done:
    mov rax,r13
    pop r13
    pop r12
    pop rbx
    ret

sys_write_str:
    push rdi
    call str_len
    pop rsi
    mov rdx,rax
    mov edi,1
    jmp sys_write_all

sys_print_u64:
    push rbx
    push rcx
    push rdx
    sub rsp,32
    lea rbx,[rsp+31]
    mov byte [rbx],0
    mov rax,rdi
    test rax,rax
    jnz .div
    dec rbx
    mov byte [rbx],'0'
    jmp .pr
.div:
    test rax,rax
    jz .pr
    xor edx,edx
    mov ecx,10
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    jmp .div
.pr:
    mov rdi,rbx
    call sys_write_str
    add rsp,32
    pop rdx
    pop rcx
    pop rbx
    ret

str_len:
    xor eax,eax
.lp:
    cmp byte [rdi+rax],0
    je .done
    inc rax
    jmp .lp
.done:
    ret

usage_error:
fatal:
    call sys_write_str
    lea rdi,[newline]
    call sys_write_str
    jmp bm_return
success:
    jmp bm_return
next_option:
parse_f32:
    xorps xmm0,xmm0
    ret

; ============================================================================
; Data & BSS
; ============================================================================
section .rodata
k_dummy_path:   db 'MODEL.GGUF',0
k_gg_name:      db 'general.name',0
k_gg_arch:      db 'general.architecture',0
k_def_name_35b: db 'Qwen3.5-35B-A3B',0
k_def_name_08b: db 'Qwen3.5-0.8B',0
k_def_short:    db 'Qwen',0
k_tok_tr_open:  db '<tool_response>'
k_tok_tr_close: db '</tool_response>'
newline:        db 10,0
k_bm_open:      db 'M3-Engine: Parsing GGUF v3 header in RAM...',10,0
k_bm_init:      db 'M3-Engine: Building graph geometry & BPE tokenizer...',10,0
k_bm_upload:    db 'M3-Engine: Uploading weights -> RTX 3090 GDDR6X via 0xC7B5 DMA...',10,0
k_bm_alloc:     db 'M3-Engine: Packing IMMA Q8 views, DeltaNet/KV states & decode graph...',10,0
k_bm_ready:     db '*** BARE-METAL LLM ENGINE READY ON REAL RTX 3090 (ZERO LINUX!) ***',10,0
k_vis_patch_name: db 'patch_emb.weight'
k_vis_patch_bias: db 'patch_emb.bias'
k_vis_pos_emb: db 'pos_emb.weight'
k_vis_ln1_w: db 'blk.0.ln1_w'
k_vis_ln1_b: db 'blk.0.ln1_b'
k_vis_q_w: db 'blk.0.q.weight'
k_vis_q_b: db 'blk.0.q.bias'
k_vis_k_w: db 'blk.0.k.weight'
k_vis_k_b: db 'blk.0.k.bias'
k_vis_v_w: db 'blk.0.v.weight'
k_vis_v_b: db 'blk.0.v.bias'
k_vis_out_w: db 'blk.0.out.weight'
k_vis_out_b: db 'blk.0.out.bias'
k_vis_attn_scale: dd 0x3df15bef
k_ppm_hdr: db 'P6',10,'512 512',10,'255',10
k_vis_patch_scale: dd 0x3c008081
k_vis_one: dd 0x3f800000
k_ds0_lnw: db 'ds.0.ln_w'
k_ds0_lnb: db 'ds.0.ln_b'
k_ds0_l1w: db 'ds.0.l1.weight'
k_ds0_l1b: db 'ds.0.l1.bias'
k_ds0_l2w: db 'ds.0.l2.weight'
k_ds0_l2b: db 'ds.0.l2.bias'
k_ds1_lnw: db 'ds.1.ln_w'
k_ds1_lnb: db 'ds.1.ln_b'
k_ds1_l1w: db 'ds.1.l1.weight'
k_ds1_l1b: db 'ds.1.l1.bias'
k_ds1_l2w: db 'ds.1.l2.weight'
k_ds1_l2b: db 'ds.1.l2.bias'
k_ds2_lnw: db 'ds.2.ln_w'
k_ds2_lnb: db 'ds.2.ln_b'
k_ds2_l1w: db 'ds.2.l1.weight'
k_ds2_l1b: db 'ds.2.l1.bias'
k_ds2_l2w: db 'ds.2.l2.weight'
k_ds2_l2b: db 'ds.2.l2.bias'
k_vis_postln_w: db 'post_ln_w'
k_vis_postln_b: db 'post_ln_b'
k_vis_lnin_w: db 'conn.ln_in_w'
k_vis_lnin_b: db 'conn.ln_in_b'
k_vis_cproj_w: db 'conn.proj.weight'
k_vis_pos2d: db 'conn.pos2d'
k_vis_lnmid_w: db 'conn.ln_mid_w'
k_vis_lnmid_b: db 'conn.ln_mid_b'
k_vis_cfc2_w: db 'conn.fc2.weight'
k_vis_lnout_w: db 'conn.ln_out_w'
k_vis_lnout_b: db 'conn.ln_out_b'
k_vis_ln2_w: db 'blk.0.ln2_w'
k_vis_ln2_b: db 'blk.0.ln2_b'
k_vis_fc1_w: db 'blk.0.fc1.weight'
k_vis_fc1_b: db 'blk.0.fc1.bias'
k_vis_fc2_w: db 'blk.0.fc2.weight'
k_vis_fc2_b: db 'blk.0.fc2.bias'
k_vl0_ln1w: db 'blk.0.ln1_w'
k_vl0_ln1b: db 'blk.0.ln1_b'
k_vl0_qw: db 'blk.0.q.weight'
k_vl0_qb: db 'blk.0.q.bias'
k_vl0_kw: db 'blk.0.k.weight'
k_vl0_kb: db 'blk.0.k.bias'
k_vl0_vw: db 'blk.0.v.weight'
k_vl0_vb: db 'blk.0.v.bias'
k_vl0_outw: db 'blk.0.out.weight'
k_vl0_outb: db 'blk.0.out.bias'
k_vl0_ln2w: db 'blk.0.ln2_w'
k_vl0_ln2b: db 'blk.0.ln2_b'
k_vl0_fc1w: db 'blk.0.fc1.weight'
k_vl0_fc1b: db 'blk.0.fc1.bias'
k_vl0_fc2w: db 'blk.0.fc2.weight'
k_vl0_fc2b: db 'blk.0.fc2.bias'
k_vl1_ln1w: db 'blk.1.ln1_w'
k_vl1_ln1b: db 'blk.1.ln1_b'
k_vl1_qw: db 'blk.1.q.weight'
k_vl1_qb: db 'blk.1.q.bias'
k_vl1_kw: db 'blk.1.k.weight'
k_vl1_kb: db 'blk.1.k.bias'
k_vl1_vw: db 'blk.1.v.weight'
k_vl1_vb: db 'blk.1.v.bias'
k_vl1_outw: db 'blk.1.out.weight'
k_vl1_outb: db 'blk.1.out.bias'
k_vl1_ln2w: db 'blk.1.ln2_w'
k_vl1_ln2b: db 'blk.1.ln2_b'
k_vl1_fc1w: db 'blk.1.fc1.weight'
k_vl1_fc1b: db 'blk.1.fc1.bias'
k_vl1_fc2w: db 'blk.1.fc2.weight'
k_vl1_fc2b: db 'blk.1.fc2.bias'
k_vl2_ln1w: db 'blk.2.ln1_w'
k_vl2_ln1b: db 'blk.2.ln1_b'
k_vl2_qw: db 'blk.2.q.weight'
k_vl2_qb: db 'blk.2.q.bias'
k_vl2_kw: db 'blk.2.k.weight'
k_vl2_kb: db 'blk.2.k.bias'
k_vl2_vw: db 'blk.2.v.weight'
k_vl2_vb: db 'blk.2.v.bias'
k_vl2_outw: db 'blk.2.out.weight'
k_vl2_outb: db 'blk.2.out.bias'
k_vl2_ln2w: db 'blk.2.ln2_w'
k_vl2_ln2b: db 'blk.2.ln2_b'
k_vl2_fc1w: db 'blk.2.fc1.weight'
k_vl2_fc1b: db 'blk.2.fc1.bias'
k_vl2_fc2w: db 'blk.2.fc2.weight'
k_vl2_fc2b: db 'blk.2.fc2.bias'
k_vl3_ln1w: db 'blk.3.ln1_w'
k_vl3_ln1b: db 'blk.3.ln1_b'
k_vl3_qw: db 'blk.3.q.weight'
k_vl3_qb: db 'blk.3.q.bias'
k_vl3_kw: db 'blk.3.k.weight'
k_vl3_kb: db 'blk.3.k.bias'
k_vl3_vw: db 'blk.3.v.weight'
k_vl3_vb: db 'blk.3.v.bias'
k_vl3_outw: db 'blk.3.out.weight'
k_vl3_outb: db 'blk.3.out.bias'
k_vl3_ln2w: db 'blk.3.ln2_w'
k_vl3_ln2b: db 'blk.3.ln2_b'
k_vl3_fc1w: db 'blk.3.fc1.weight'
k_vl3_fc1b: db 'blk.3.fc1.bias'
k_vl3_fc2w: db 'blk.3.fc2.weight'
k_vl3_fc2b: db 'blk.3.fc2.bias'
k_vl4_ln1w: db 'blk.4.ln1_w'
k_vl4_ln1b: db 'blk.4.ln1_b'
k_vl4_qw: db 'blk.4.q.weight'
k_vl4_qb: db 'blk.4.q.bias'
k_vl4_kw: db 'blk.4.k.weight'
k_vl4_kb: db 'blk.4.k.bias'
k_vl4_vw: db 'blk.4.v.weight'
k_vl4_vb: db 'blk.4.v.bias'
k_vl4_outw: db 'blk.4.out.weight'
k_vl4_outb: db 'blk.4.out.bias'
k_vl4_ln2w: db 'blk.4.ln2_w'
k_vl4_ln2b: db 'blk.4.ln2_b'
k_vl4_fc1w: db 'blk.4.fc1.weight'
k_vl4_fc1b: db 'blk.4.fc1.bias'
k_vl4_fc2w: db 'blk.4.fc2.weight'
k_vl4_fc2b: db 'blk.4.fc2.bias'
k_vl5_ln1w: db 'blk.5.ln1_w'
k_vl5_ln1b: db 'blk.5.ln1_b'
k_vl5_qw: db 'blk.5.q.weight'
k_vl5_qb: db 'blk.5.q.bias'
k_vl5_kw: db 'blk.5.k.weight'
k_vl5_kb: db 'blk.5.k.bias'
k_vl5_vw: db 'blk.5.v.weight'
k_vl5_vb: db 'blk.5.v.bias'
k_vl5_outw: db 'blk.5.out.weight'
k_vl5_outb: db 'blk.5.out.bias'
k_vl5_ln2w: db 'blk.5.ln2_w'
k_vl5_ln2b: db 'blk.5.ln2_b'
k_vl5_fc1w: db 'blk.5.fc1.weight'
k_vl5_fc1b: db 'blk.5.fc1.bias'
k_vl5_fc2w: db 'blk.5.fc2.weight'
k_vl5_fc2b: db 'blk.5.fc2.bias'
k_vl6_ln1w: db 'blk.6.ln1_w'
k_vl6_ln1b: db 'blk.6.ln1_b'
k_vl6_qw: db 'blk.6.q.weight'
k_vl6_qb: db 'blk.6.q.bias'
k_vl6_kw: db 'blk.6.k.weight'
k_vl6_kb: db 'blk.6.k.bias'
k_vl6_vw: db 'blk.6.v.weight'
k_vl6_vb: db 'blk.6.v.bias'
k_vl6_outw: db 'blk.6.out.weight'
k_vl6_outb: db 'blk.6.out.bias'
k_vl6_ln2w: db 'blk.6.ln2_w'
k_vl6_ln2b: db 'blk.6.ln2_b'
k_vl6_fc1w: db 'blk.6.fc1.weight'
k_vl6_fc1b: db 'blk.6.fc1.bias'
k_vl6_fc2w: db 'blk.6.fc2.weight'
k_vl6_fc2b: db 'blk.6.fc2.bias'
k_vl7_ln1w: db 'blk.7.ln1_w'
k_vl7_ln1b: db 'blk.7.ln1_b'
k_vl7_qw: db 'blk.7.q.weight'
k_vl7_qb: db 'blk.7.q.bias'
k_vl7_kw: db 'blk.7.k.weight'
k_vl7_kb: db 'blk.7.k.bias'
k_vl7_vw: db 'blk.7.v.weight'
k_vl7_vb: db 'blk.7.v.bias'
k_vl7_outw: db 'blk.7.out.weight'
k_vl7_outb: db 'blk.7.out.bias'
k_vl7_ln2w: db 'blk.7.ln2_w'
k_vl7_ln2b: db 'blk.7.ln2_b'
k_vl7_fc1w: db 'blk.7.fc1.weight'
k_vl7_fc1b: db 'blk.7.fc1.bias'
k_vl7_fc2w: db 'blk.7.fc2.weight'
k_vl7_fc2b: db 'blk.7.fc2.bias'
k_vl8_ln1w: db 'blk.8.ln1_w'
k_vl8_ln1b: db 'blk.8.ln1_b'
k_vl8_qw: db 'blk.8.q.weight'
k_vl8_qb: db 'blk.8.q.bias'
k_vl8_kw: db 'blk.8.k.weight'
k_vl8_kb: db 'blk.8.k.bias'
k_vl8_vw: db 'blk.8.v.weight'
k_vl8_vb: db 'blk.8.v.bias'
k_vl8_outw: db 'blk.8.out.weight'
k_vl8_outb: db 'blk.8.out.bias'
k_vl8_ln2w: db 'blk.8.ln2_w'
k_vl8_ln2b: db 'blk.8.ln2_b'
k_vl8_fc1w: db 'blk.8.fc1.weight'
k_vl8_fc1b: db 'blk.8.fc1.bias'
k_vl8_fc2w: db 'blk.8.fc2.weight'
k_vl8_fc2b: db 'blk.8.fc2.bias'
k_vl9_ln1w: db 'blk.9.ln1_w'
k_vl9_ln1b: db 'blk.9.ln1_b'
k_vl9_qw: db 'blk.9.q.weight'
k_vl9_qb: db 'blk.9.q.bias'
k_vl9_kw: db 'blk.9.k.weight'
k_vl9_kb: db 'blk.9.k.bias'
k_vl9_vw: db 'blk.9.v.weight'
k_vl9_vb: db 'blk.9.v.bias'
k_vl9_outw: db 'blk.9.out.weight'
k_vl9_outb: db 'blk.9.out.bias'
k_vl9_ln2w: db 'blk.9.ln2_w'
k_vl9_ln2b: db 'blk.9.ln2_b'
k_vl9_fc1w: db 'blk.9.fc1.weight'
k_vl9_fc1b: db 'blk.9.fc1.bias'
k_vl9_fc2w: db 'blk.9.fc2.weight'
k_vl9_fc2b: db 'blk.9.fc2.bias'
k_vl10_ln1w: db 'blk.10.ln1_w'
k_vl10_ln1b: db 'blk.10.ln1_b'
k_vl10_qw: db 'blk.10.q.weight'
k_vl10_qb: db 'blk.10.q.bias'
k_vl10_kw: db 'blk.10.k.weight'
k_vl10_kb: db 'blk.10.k.bias'
k_vl10_vw: db 'blk.10.v.weight'
k_vl10_vb: db 'blk.10.v.bias'
k_vl10_outw: db 'blk.10.out.weight'
k_vl10_outb: db 'blk.10.out.bias'
k_vl10_ln2w: db 'blk.10.ln2_w'
k_vl10_ln2b: db 'blk.10.ln2_b'
k_vl10_fc1w: db 'blk.10.fc1.weight'
k_vl10_fc1b: db 'blk.10.fc1.bias'
k_vl10_fc2w: db 'blk.10.fc2.weight'
k_vl10_fc2b: db 'blk.10.fc2.bias'
k_vl11_ln1w: db 'blk.11.ln1_w'
k_vl11_ln1b: db 'blk.11.ln1_b'
k_vl11_qw: db 'blk.11.q.weight'
k_vl11_qb: db 'blk.11.q.bias'
k_vl11_kw: db 'blk.11.k.weight'
k_vl11_kb: db 'blk.11.k.bias'
k_vl11_vw: db 'blk.11.v.weight'
k_vl11_vb: db 'blk.11.v.bias'
k_vl11_outw: db 'blk.11.out.weight'
k_vl11_outb: db 'blk.11.out.bias'
k_vl11_ln2w: db 'blk.11.ln2_w'
k_vl11_ln2b: db 'blk.11.ln2_b'
k_vl11_fc1w: db 'blk.11.fc1.weight'
k_vl11_fc1b: db 'blk.11.fc1.bias'
k_vl11_fc2w: db 'blk.11.fc2.weight'
k_vl11_fc2b: db 'blk.11.fc2.bias'
k_vl12_ln1w: db 'blk.12.ln1_w'
k_vl12_ln1b: db 'blk.12.ln1_b'
k_vl12_qw: db 'blk.12.q.weight'
k_vl12_qb: db 'blk.12.q.bias'
k_vl12_kw: db 'blk.12.k.weight'
k_vl12_kb: db 'blk.12.k.bias'
k_vl12_vw: db 'blk.12.v.weight'
k_vl12_vb: db 'blk.12.v.bias'
k_vl12_outw: db 'blk.12.out.weight'
k_vl12_outb: db 'blk.12.out.bias'
k_vl12_ln2w: db 'blk.12.ln2_w'
k_vl12_ln2b: db 'blk.12.ln2_b'
k_vl12_fc1w: db 'blk.12.fc1.weight'
k_vl12_fc1b: db 'blk.12.fc1.bias'
k_vl12_fc2w: db 'blk.12.fc2.weight'
k_vl12_fc2b: db 'blk.12.fc2.bias'
k_vl13_ln1w: db 'blk.13.ln1_w'
k_vl13_ln1b: db 'blk.13.ln1_b'
k_vl13_qw: db 'blk.13.q.weight'
k_vl13_qb: db 'blk.13.q.bias'
k_vl13_kw: db 'blk.13.k.weight'
k_vl13_kb: db 'blk.13.k.bias'
k_vl13_vw: db 'blk.13.v.weight'
k_vl13_vb: db 'blk.13.v.bias'
k_vl13_outw: db 'blk.13.out.weight'
k_vl13_outb: db 'blk.13.out.bias'
k_vl13_ln2w: db 'blk.13.ln2_w'
k_vl13_ln2b: db 'blk.13.ln2_b'
k_vl13_fc1w: db 'blk.13.fc1.weight'
k_vl13_fc1b: db 'blk.13.fc1.bias'
k_vl13_fc2w: db 'blk.13.fc2.weight'
k_vl13_fc2b: db 'blk.13.fc2.bias'
k_vl14_ln1w: db 'blk.14.ln1_w'
k_vl14_ln1b: db 'blk.14.ln1_b'
k_vl14_qw: db 'blk.14.q.weight'
k_vl14_qb: db 'blk.14.q.bias'
k_vl14_kw: db 'blk.14.k.weight'
k_vl14_kb: db 'blk.14.k.bias'
k_vl14_vw: db 'blk.14.v.weight'
k_vl14_vb: db 'blk.14.v.bias'
k_vl14_outw: db 'blk.14.out.weight'
k_vl14_outb: db 'blk.14.out.bias'
k_vl14_ln2w: db 'blk.14.ln2_w'
k_vl14_ln2b: db 'blk.14.ln2_b'
k_vl14_fc1w: db 'blk.14.fc1.weight'
k_vl14_fc1b: db 'blk.14.fc1.bias'
k_vl14_fc2w: db 'blk.14.fc2.weight'
k_vl14_fc2b: db 'blk.14.fc2.bias'
k_vl15_ln1w: db 'blk.15.ln1_w'
k_vl15_ln1b: db 'blk.15.ln1_b'
k_vl15_qw: db 'blk.15.q.weight'
k_vl15_qb: db 'blk.15.q.bias'
k_vl15_kw: db 'blk.15.k.weight'
k_vl15_kb: db 'blk.15.k.bias'
k_vl15_vw: db 'blk.15.v.weight'
k_vl15_vb: db 'blk.15.v.bias'
k_vl15_outw: db 'blk.15.out.weight'
k_vl15_outb: db 'blk.15.out.bias'
k_vl15_ln2w: db 'blk.15.ln2_w'
k_vl15_ln2b: db 'blk.15.ln2_b'
k_vl15_fc1w: db 'blk.15.fc1.weight'
k_vl15_fc1b: db 'blk.15.fc1.bias'
k_vl15_fc2w: db 'blk.15.fc2.weight'
k_vl15_fc2b: db 'blk.15.fc2.bias'
k_vl16_ln1w: db 'blk.16.ln1_w'
k_vl16_ln1b: db 'blk.16.ln1_b'
k_vl16_qw: db 'blk.16.q.weight'
k_vl16_qb: db 'blk.16.q.bias'
k_vl16_kw: db 'blk.16.k.weight'
k_vl16_kb: db 'blk.16.k.bias'
k_vl16_vw: db 'blk.16.v.weight'
k_vl16_vb: db 'blk.16.v.bias'
k_vl16_outw: db 'blk.16.out.weight'
k_vl16_outb: db 'blk.16.out.bias'
k_vl16_ln2w: db 'blk.16.ln2_w'
k_vl16_ln2b: db 'blk.16.ln2_b'
k_vl16_fc1w: db 'blk.16.fc1.weight'
k_vl16_fc1b: db 'blk.16.fc1.bias'
k_vl16_fc2w: db 'blk.16.fc2.weight'
k_vl16_fc2b: db 'blk.16.fc2.bias'
k_vl17_ln1w: db 'blk.17.ln1_w'
k_vl17_ln1b: db 'blk.17.ln1_b'
k_vl17_qw: db 'blk.17.q.weight'
k_vl17_qb: db 'blk.17.q.bias'
k_vl17_kw: db 'blk.17.k.weight'
k_vl17_kb: db 'blk.17.k.bias'
k_vl17_vw: db 'blk.17.v.weight'
k_vl17_vb: db 'blk.17.v.bias'
k_vl17_outw: db 'blk.17.out.weight'
k_vl17_outb: db 'blk.17.out.bias'
k_vl17_ln2w: db 'blk.17.ln2_w'
k_vl17_ln2b: db 'blk.17.ln2_b'
k_vl17_fc1w: db 'blk.17.fc1.weight'
k_vl17_fc1b: db 'blk.17.fc1.bias'
k_vl17_fc2w: db 'blk.17.fc2.weight'
k_vl17_fc2b: db 'blk.17.fc2.bias'
k_vl18_ln1w: db 'blk.18.ln1_w'
k_vl18_ln1b: db 'blk.18.ln1_b'
k_vl18_qw: db 'blk.18.q.weight'
k_vl18_qb: db 'blk.18.q.bias'
k_vl18_kw: db 'blk.18.k.weight'
k_vl18_kb: db 'blk.18.k.bias'
k_vl18_vw: db 'blk.18.v.weight'
k_vl18_vb: db 'blk.18.v.bias'
k_vl18_outw: db 'blk.18.out.weight'
k_vl18_outb: db 'blk.18.out.bias'
k_vl18_ln2w: db 'blk.18.ln2_w'
k_vl18_ln2b: db 'blk.18.ln2_b'
k_vl18_fc1w: db 'blk.18.fc1.weight'
k_vl18_fc1b: db 'blk.18.fc1.bias'
k_vl18_fc2w: db 'blk.18.fc2.weight'
k_vl18_fc2b: db 'blk.18.fc2.bias'
k_vl19_ln1w: db 'blk.19.ln1_w'
k_vl19_ln1b: db 'blk.19.ln1_b'
k_vl19_qw: db 'blk.19.q.weight'
k_vl19_qb: db 'blk.19.q.bias'
k_vl19_kw: db 'blk.19.k.weight'
k_vl19_kb: db 'blk.19.k.bias'
k_vl19_vw: db 'blk.19.v.weight'
k_vl19_vb: db 'blk.19.v.bias'
k_vl19_outw: db 'blk.19.out.weight'
k_vl19_outb: db 'blk.19.out.bias'
k_vl19_ln2w: db 'blk.19.ln2_w'
k_vl19_ln2b: db 'blk.19.ln2_b'
k_vl19_fc1w: db 'blk.19.fc1.weight'
k_vl19_fc1b: db 'blk.19.fc1.bias'
k_vl19_fc2w: db 'blk.19.fc2.weight'
k_vl19_fc2b: db 'blk.19.fc2.bias'
k_vl20_ln1w: db 'blk.20.ln1_w'
k_vl20_ln1b: db 'blk.20.ln1_b'
k_vl20_qw: db 'blk.20.q.weight'
k_vl20_qb: db 'blk.20.q.bias'
k_vl20_kw: db 'blk.20.k.weight'
k_vl20_kb: db 'blk.20.k.bias'
k_vl20_vw: db 'blk.20.v.weight'
k_vl20_vb: db 'blk.20.v.bias'
k_vl20_outw: db 'blk.20.out.weight'
k_vl20_outb: db 'blk.20.out.bias'
k_vl20_ln2w: db 'blk.20.ln2_w'
k_vl20_ln2b: db 'blk.20.ln2_b'
k_vl20_fc1w: db 'blk.20.fc1.weight'
k_vl20_fc1b: db 'blk.20.fc1.bias'
k_vl20_fc2w: db 'blk.20.fc2.weight'
k_vl20_fc2b: db 'blk.20.fc2.bias'
k_vl21_ln1w: db 'blk.21.ln1_w'
k_vl21_ln1b: db 'blk.21.ln1_b'
k_vl21_qw: db 'blk.21.q.weight'
k_vl21_qb: db 'blk.21.q.bias'
k_vl21_kw: db 'blk.21.k.weight'
k_vl21_kb: db 'blk.21.k.bias'
k_vl21_vw: db 'blk.21.v.weight'
k_vl21_vb: db 'blk.21.v.bias'
k_vl21_outw: db 'blk.21.out.weight'
k_vl21_outb: db 'blk.21.out.bias'
k_vl21_ln2w: db 'blk.21.ln2_w'
k_vl21_ln2b: db 'blk.21.ln2_b'
k_vl21_fc1w: db 'blk.21.fc1.weight'
k_vl21_fc1b: db 'blk.21.fc1.bias'
k_vl21_fc2w: db 'blk.21.fc2.weight'
k_vl21_fc2b: db 'blk.21.fc2.bias'
k_vl22_ln1w: db 'blk.22.ln1_w'
k_vl22_ln1b: db 'blk.22.ln1_b'
k_vl22_qw: db 'blk.22.q.weight'
k_vl22_qb: db 'blk.22.q.bias'
k_vl22_kw: db 'blk.22.k.weight'
k_vl22_kb: db 'blk.22.k.bias'
k_vl22_vw: db 'blk.22.v.weight'
k_vl22_vb: db 'blk.22.v.bias'
k_vl22_outw: db 'blk.22.out.weight'
k_vl22_outb: db 'blk.22.out.bias'
k_vl22_ln2w: db 'blk.22.ln2_w'
k_vl22_ln2b: db 'blk.22.ln2_b'
k_vl22_fc1w: db 'blk.22.fc1.weight'
k_vl22_fc1b: db 'blk.22.fc1.bias'
k_vl22_fc2w: db 'blk.22.fc2.weight'
k_vl22_fc2b: db 'blk.22.fc2.bias'
k_vl23_ln1w: db 'blk.23.ln1_w'
k_vl23_ln1b: db 'blk.23.ln1_b'
k_vl23_qw: db 'blk.23.q.weight'
k_vl23_qb: db 'blk.23.q.bias'
k_vl23_kw: db 'blk.23.k.weight'
k_vl23_kb: db 'blk.23.k.bias'
k_vl23_vw: db 'blk.23.v.weight'
k_vl23_vb: db 'blk.23.v.bias'
k_vl23_outw: db 'blk.23.out.weight'
k_vl23_outb: db 'blk.23.out.bias'
k_vl23_ln2w: db 'blk.23.ln2_w'
k_vl23_ln2b: db 'blk.23.ln2_b'
k_vl23_fc1w: db 'blk.23.fc1.weight'
k_vl23_fc1b: db 'blk.23.fc1.bias'
k_vl23_fc2w: db 'blk.23.fc2.weight'
k_vl23_fc2b: db 'blk.23.fc2.bias'
k_vl24_ln1w: db 'blk.24.ln1_w'
k_vl24_ln1b: db 'blk.24.ln1_b'
k_vl24_qw: db 'blk.24.q.weight'
k_vl24_qb: db 'blk.24.q.bias'
k_vl24_kw: db 'blk.24.k.weight'
k_vl24_kb: db 'blk.24.k.bias'
k_vl24_vw: db 'blk.24.v.weight'
k_vl24_vb: db 'blk.24.v.bias'
k_vl24_outw: db 'blk.24.out.weight'
k_vl24_outb: db 'blk.24.out.bias'
k_vl24_ln2w: db 'blk.24.ln2_w'
k_vl24_ln2b: db 'blk.24.ln2_b'
k_vl24_fc1w: db 'blk.24.fc1.weight'
k_vl24_fc1b: db 'blk.24.fc1.bias'
k_vl24_fc2w: db 'blk.24.fc2.weight'
k_vl24_fc2b: db 'blk.24.fc2.bias'
k_vl25_ln1w: db 'blk.25.ln1_w'
k_vl25_ln1b: db 'blk.25.ln1_b'
k_vl25_qw: db 'blk.25.q.weight'
k_vl25_qb: db 'blk.25.q.bias'
k_vl25_kw: db 'blk.25.k.weight'
k_vl25_kb: db 'blk.25.k.bias'
k_vl25_vw: db 'blk.25.v.weight'
k_vl25_vb: db 'blk.25.v.bias'
k_vl25_outw: db 'blk.25.out.weight'
k_vl25_outb: db 'blk.25.out.bias'
k_vl25_ln2w: db 'blk.25.ln2_w'
k_vl25_ln2b: db 'blk.25.ln2_b'
k_vl25_fc1w: db 'blk.25.fc1.weight'
k_vl25_fc1b: db 'blk.25.fc1.bias'
k_vl25_fc2w: db 'blk.25.fc2.weight'
k_vl25_fc2b: db 'blk.25.fc2.bias'
k_vl26_ln1w: db 'blk.26.ln1_w'
k_vl26_ln1b: db 'blk.26.ln1_b'
k_vl26_qw: db 'blk.26.q.weight'
k_vl26_qb: db 'blk.26.q.bias'
k_vl26_kw: db 'blk.26.k.weight'
k_vl26_kb: db 'blk.26.k.bias'
k_vl26_vw: db 'blk.26.v.weight'
k_vl26_vb: db 'blk.26.v.bias'
k_vl26_outw: db 'blk.26.out.weight'
k_vl26_outb: db 'blk.26.out.bias'
k_vl26_ln2w: db 'blk.26.ln2_w'
k_vl26_ln2b: db 'blk.26.ln2_b'
k_vl26_fc1w: db 'blk.26.fc1.weight'
k_vl26_fc1b: db 'blk.26.fc1.bias'
k_vl26_fc2w: db 'blk.26.fc2.weight'
k_vl26_fc2b: db 'blk.26.fc2.bias'
k_vis_lcg_scale: dd 0x38000000
k_vis_half:      dd 0x3f000000
k_vis_win_offsets: dd 0,2048,65536,1048576,4194304

section .bss
bm_env_ptr:     resq 1
bm_saved_rsp:   resq 1
bm_chunk_in:    resq 1
bm_chunk_rem:   resq 1
bm_chunk_sz:    resq 1
bm_wts_mb:      resq 1
bm_kv_mb:       resq 1
bm_last_tok:    resd 1
bm_tok_tr_open: resd 1
bm_tok_tr_close: resd 1
first_id:       resd 1
device:         resd 1
kv_half:        resb 1
use_imma:       resb 1
no_think:       resb 1
raw_mode:       resb 1
alignb 8
gen_count:      resq 1
prompt_text:    resq 1
processed:      resq 1
bm_model_name:  resb 64
bm_model_arch:  resb 32
bm_model_short: resb 24

; Include the EXACT unmodified battle-tested Qwen3.5/3.6 MoE engine modules!
%include "gguf_qwen35.asm"
%include "host_device.asm"
%include "host_graph.asm"
%include "host_tokenizer.asm"
%include "host_sampling.asm"
