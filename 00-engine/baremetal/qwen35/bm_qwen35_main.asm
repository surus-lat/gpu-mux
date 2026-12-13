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
extern k_embed_q8_fast,k_gemv_q8_1w,k_gemv_q8_4w,k_gemv_q8_swiglu_1w,k_gemv_q8_swiglu_4w
extern k_gemv_q4k_1w,k_moe_gate_up_swiglu_q4k,k_moe_down_q5k_accum,k_moe_down_q4k_accum,k_gemv_q6k_1w,k_gemv_f32_4w
extern k_rmsnorm_256,k_conv4_l2_fused,k_delta128_fast,k_rmsnorm_swiglu_heads
extern k_vit_ln,k_vit_bias,k_vit_add,k_vit_gelu,k_vit_softmax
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
    jmp vis_gate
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

vis_gate:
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
    je .no_vis
    mov rax,[bm_env_ptr]
    cmp qword [rax+ENV_VIS_SIZE],0
    je .no_vis
.vis_go:
    cld
    push rbx
    push r12
    push r13
    push r14
    push r15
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
    mov eax,12345
    mov r12d,1024
.vis_lcg_row:
    mov ecx,768
.vis_lcg:
    imul eax,eax,1103515245
    add eax,12345
    mov edx,eax
    shr edx,16
    and edx,32767
    cvtsi2ss xmm0,edx
    mulss xmm0,[k_vis_lcg_scale]
    subss xmm0,[k_vis_half]
    movss [rbx],xmm0
    add rbx,4
    dec ecx
    jnz .vis_lcg
    add rbx,1024
    dec r12d
    jnz .vis_lcg_row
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
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_xb]
    mov [args+0x00],rax
    lea rsi,[k_vis_ln1_w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vis_ln1_b]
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
.vis_ldlp:
    cmp ecx,8
    jae .vis_ldone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_ldlp
.vis_ldone:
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
.vis_l2lp:
    cmp ecx,8
    jae .vis_l2done
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l2lp
.vis_l2done:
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
.vis_l3lp:
    cmp ecx,8
    jae .vis_l3done
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_l3lp
.vis_l3done:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,12
    rep stosq
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vis_q_w]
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
    lea rsi,[k_vis_q_b]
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
    lea rsi,[k_vis_k_w]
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
    lea rsi,[k_vis_k_b]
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
    mov rax,[vis_lnb]
    mov [args+0x08],rax
    lea rsi,[k_vis_v_w]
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
    lea rsi,[k_vis_v_b]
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
    mov rsi,[vis_qb]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,0x51
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.vis_qdlp:
    cmp ecx,8
    jae .vis_qddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .vis_qdlp
.vis_qddone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 attention: 16 heads x 72, padded width 96 ----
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
    mov rdi,[stage]
    mov rsi,[vis_qb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.att_q_h:
    xor r9d,r9d
.att_q_t:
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
.att_q_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mulss xmm0,[k_vis_attn_scale]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .att_q_d
    inc r9d
    cmp r9d,1024
    jb .att_q_t
    inc r8d
    cmp r8d,16
    jb .att_q_h
    mov rdi,[vis_qh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_kb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.att_k_h:
    xor r9d,r9d
.att_k_t:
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
.att_k_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .att_k_d
    inc r9d
    cmp r9d,1024
    jb .att_k_t
    inc r8d
    cmp r8d,16
    jb .att_k_h
    mov rdi,[vis_kh]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov rdi,[stage]
    mov rsi,[vis_vb]
    mov rdx,1024*1152*4
    call gpu_dma_copy
    sfence
    mov rsi,[stage]
    mov rdi,[vis_sys]
    xor r8d,r8d
.att_v_h:
    xor r9d,r9d
.att_v_t:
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
.att_v_d:
    mov ecx,r10d
    add ecx,r11d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    shl ecx,10
    add ecx,r12d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .att_v_d
    inc r9d
    cmp r9d,1024
    jb .att_v_t
    inc r8d
    cmp r8d,16
    jb .att_v_h
    mov rdi,[vis_vt]
    mov rsi,[vis_sys]
    mov rdx,16*1024*96*4
    call gpu_dma_copy
    sfence
    mov qword [vis_hcnt],0
.att_hlp:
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
    jne .att_nos
    mov rdi,[stage]
    mov rsi,[vis_scores]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'S'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.att_slp:
    cmp ecx,8
    jae .att_sdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .att_slp
.att_sdone:
    mov al,10
    call bm_emit_ser
.att_nos:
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
    jne .att_noa
    mov rdi,[stage]
    mov rsi,[vis_p2]
    mov rdx,32
    call gpu_dma_copy
    sfence
    mov al,'A'
    call bm_emit_ser
    mov rsi,[stage]
    xor ecx,ecx
.att_alp:
    cmp ecx,8
    jae .att_adone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .att_alp
.att_adone:
    mov al,10
    call bm_emit_ser
.att_noa:
    inc qword [vis_hcnt]
    cmp qword [vis_hcnt],16
    jb .att_hlp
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
.att_c_h:
    xor r9d,r9d
.att_c_t:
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
.att_c_d:
    mov ecx,r10d
    add ecx,r12d
    movss xmm0,[rsi+rcx*4]
    mov ecx,r10d
    add ecx,r11d
    movss [rdi+rcx*4],xmm0
    inc r10d
    cmp r10d,72
    jb .att_c_d
    inc r9d
    cmp r9d,1024
    jb .att_c_t
    inc r8d
    cmp r8d,16
    jb .att_c_h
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
.att_tlp:
    cmp ecx,8
    jae .att_tdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .att_tlp
.att_tdone:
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
    lea rsi,[k_vis_out_w]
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
    lea rsi,[k_vis_out_b]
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
.att_rlp:
    cmp ecx,8
    jae .att_rdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .att_rlp
.att_rdone:
    mov al,10
    call bm_emit_ser
    ; ---- P3-2b layer0 back half: LN2 + MLP(fc1,GELU,fc2) + residual ----
    mov rdi,1024*4304*4
    xor esi,esi
    call alloc_checked
    mov [vis_fc1t],rax
    mov rdi,1024*5120*4
    xor esi,esi
    call alloc_checked
    mov [vis_fc1b],rax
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
    lea rsi,[k_vis_ln2_w]
    mov ecx,11
    call vis_find_tensor
    mov rax,[rax+tensor.offset]
    add rax,[vis_reg_base]
    mov [vis_tva],rax
    mov rax,[vis_tva]
    mov [args+0x08],rax
    lea rsi,[k_vis_ln2_b]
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
.bh_nlp:
    cmp ecx,8
    jae .bh_ndone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bh_nlp
.bh_ndone:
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
    lea rsi,[k_vis_fc1_w]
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
.bh_flp:
    cmp ecx,8
    jae .bh_fdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bh_flp
.bh_fdone:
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
.bh_zlp:
    cmp ecx,8
    jae .bh_zdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bh_zlp
.bh_zdone:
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
    lea rsi,[k_vis_fc1_b]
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
.bh_dlp:
    cmp ecx,8
    jae .bh_ddone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bh_dlp
.bh_ddone:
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
.bh_glp:
    cmp ecx,8
    jae .bh_gdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bh_glp
.bh_gdone:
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
.bh_plp:
    cmp ecx,8
    jae .bh_pdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bh_plp
.bh_pdone:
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
    lea rsi,[k_vis_fc2_w]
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
.bh_elp:
    cmp ecx,8
    jae .bh_edone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bh_elp
.bh_edone:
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
.bh_wlp:
    cmp ecx,8
    jae .bh_wdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bh_wlp
.bh_wdone:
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
    lea rsi,[k_vis_fc2_b]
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
.bh_clp:
    cmp ecx,8
    jae .bh_cdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bh_clp
.bh_cdone:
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
.bh_blp:
    cmp ecx,8
    jae .bh_bdone
    mov eax,[rsi+rcx*4]
    call eng_hex32
    inc ecx
    jmp .bh_blp
.bh_bdone:
    mov al,10
    call bm_emit_ser
    jmp .vis_restore
.vis_notfound:
    mov al,'!'
    call bm_emit_ser
    mov al,10
    call bm_emit_ser
.vis_restore:
    cmp byte [blob_mode],0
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
.no_vis:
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
k_vis_ln2_w: db 'blk.0.ln2_w'
k_vis_ln2_b: db 'blk.0.ln2_b'
k_vis_fc1_w: db 'blk.0.fc1.weight'
k_vis_fc1_b: db 'blk.0.fc1.bias'
k_vis_fc2_w: db 'blk.0.fc2.weight'
k_vis_fc2_b: db 'blk.0.fc2.bias'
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
