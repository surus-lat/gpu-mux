%define MAX_WIDTH 32768
section .rodata
recurrent_key: db 'attention.recurrent_layers',0
one: dd 1.0
k_up_ok: db "UPOK",10,0
k_up_bad: db "UPBAD",10,0
k_gh_lg: db "LG=",0
k_gh_hd: db " HD=",0
k_db2_bat: db "DB2BAT ",0
k_db2_bak: db "DB2BAK ",0
k_db2_stl: db "DB2STL ",0
k_db2_mig: db "DB2MIG ",0
k_db2_pfb: db "DB2PFB ",0
k_db2_pft: db "DB2PFT ",0
k_db2_stp: db "DB2STP ",0
k_db2_mpv: db "DB2MPV ",0
k_db2_mct: db "DB2MCT ",0
k_db2_mcn: db "DB2MCN ",0
k_db2_mtl: db "DB2MTL ",0
k_db2_pdw: db "DB2PDW ",0
k_db2_diag: db "DB2DIAG ",0
k_db2_di2: db "DB2DI2 ",0
k_db2_rsp: db "DB2RSP ",0
k_db2_dic: db "DB2DIC ",0
k_db2_bsp: db "DB2BSP ",0
k_db2_wkp: db "DB2WKP ",0
k_db2_wkb: db "DB2WKB ",0
k_db2_bdw: db "DB2BDW ",0
k_db2_dmp: db "DB2DMP ",0
k_db2_hrd: db "DB2HRD ",0
k_db2_sp:  db " ",0
k_db2_chk: db "DB2CHK ",0
state_err: db 'Unsupported model geometry or tensor',10,0
seq_err: db 'Maximum sequence length exceeded',10,0
emb_name: db 'token_embd.weight',0
lm_name: db 'output.weight',0
final_norm_name: db 'output_norm.weight',0
%macro TABLE 1
    dq %1 %+ _f32,%1 %+ _f16,0,0,0,0,0,0,%1 %+ _q8,0,0,0
    dq %1 %+ _q4k,%1 %+ _q5k,%1 %+ _q6k
    dq 0,0,0,0,0,0,0,0,%1 %+ _iq4xs,0,0,0,0,0,0,%1 %+ _bf16
%endmacro
gemv_types: TABLE k_gemv
embed_types: TABLE k_embed
expert_gate_up_types: TABLE k_moe_expert_gate_up_swiglu
expert_down_types: TABLE k_moe_expert_down_accum
section .bss
nlayer: resq 1
nlinear: resq 1
interval: resq 1
recurrent_flags: resq 1
dim: resq 1
nhead: resq 1
nkv: resq 1
gqa_shift: resq 1
hdim: resq 1
rope_dim: resq 1
theta: resq 1
epsilon: resq 1
hkey: resq 1
hvalue: resq 1
experts: resq 1
topk: resq 1
qwidth: resq 1
kvwidth: resq 1
keywidth: resq 1
valuewidth: resq 1
convwidth: resq 1
vocab: resq 1
ffwidth: resq 1
sharedwidth: resq 1
expert_scale: resq 1
embed: resq 1
lm_head: resq 1
final_norm: resq 1
max_seq: resq 1
position: resq 1
batch: resq 1
keybuf: resb 128
layers: resq 64*40
state_ptrs: resq 64*2
; --- P1 per-sequence contexts (bm_ctx_* below): slot 1 mirror of the active
; pointer set + position. Slot 0 lives in [state_ptrs]/[position] as before;
; bm_ctx_switch swaps the two sets and rebuilds the baked decode graph.
ctx_ptrs2:   resq 64*2
ctx_pos2:    resq 1
; --- P1 seq-batched decode (granite first): seqtab {u32 kv_off_elems,
; u32 start_pos} x2 (16B/entry), lazy 2-seq KV arena swapped into
; state_ptrs while seq_mode=1. Default 0 = single-seq paths unchanged.
seq_mode:    resq 1
seqtab_va:   resq 1
seq_state_va: resq 1
seqtab_cpu:  resb 32
seq_kv_ptrs: resq 64*2
prep_pool:    resq 1
seq_pf_cnt:   resq 1
seq_mig_res:  resq 1
seq_pf_res:   resq 1
seq_mig_cnt:  resq 1
seq_mig_ctrl: resq 1
seq_mig_dst:   resq 1
seq_mig_src:   resq 1
seq_mig_srcoff: resq 1
seq_zero_va:   resq 1
seq_cp_dst:    resq 1
seq_cp_src:    resq 1
seq_cp_left:   resq 1
seq_cp_rows:   resq 1
seq_noflush:   resb 1
resb 7
seq_kv_done: resb 1
seq_ids:     resd 2
seq_out:     resd 2
seq_tokA:    resq 1
seq_tokB:    resq 1
db2_iter:    resq 1
db2_ids:     resd 64
db2_idsB:    resd 64
db2_nA:      resq 1
db2_nB:      resq 1
db2_dbg:     resb 1
resb 7
db2_row:     resq 1
db2_idsp:    resq 1
db2_outp:    resq 1
db2_posA:    resq 1
db2_posB:    resq 1
seq_pos_tmp: resq 1
seq_mig_i:   resq 1
seq_slice_bytes: resq 1
seq_pf_ptr:  resq 1
seq_pf_rem:  resq 1
seq_pf_chunk: resq 1
seq_out_first: resq 1
seq_out_posb: resq 1
seq_first_tmp: resq 1
seq_refA:    resq 1
seq_refB:    resq 1
db2_refids:  resd 2
ctx_active:  resq 1
; Per-context baked decode pools: switching contexts swaps [dec_pool] /
; [dec_long] / [dec_linked] instead of rebuilding the whole graph (the
; rebuild cost showed up as a ~3x wall-time hit on the outer chat,
; window 16). Slot pools are built once, lazily, on first switch.
ctx_pools:     resq 2
ctx_totcnt:    resq 2
ctx_fwdcnt:    resq 2
ctx_wts:       resq 2
ctx_wts_base:  resq 2
wts_base:      resq 1
ctx_wts_loaded: resq 1
ctx_declong:   resb 2
ctx_declinked: resb 2
resb 6
ssm_bytes: resq 1
conv_bytes: resq 1
kv_bytes: resq 1
temp: resq 1
; 20 activation buffers (CHUNK * MAX_WIDTH * 4 each)
sx: resq 1
sx_norm: resq 1
sqkv: resq 1
sz: resq 1
sa: resq 1
sb: resq 1
sconv: resq 1
sq: resq 1
sk: resq 1
sv: resq 1
sout: resq 1
snorm: resq 1
sgate: resq 1
sup: resq 1
sdn: resq 1
sroute: resq 1
ssroute: resq 1
sids: resq 1
sprob: resq 1
srouted: resq 1
s_exp_cnt: resq 1
s_exp_off: resq 1
s_sorted_tok: resq 1
s_sorted_slot: resq 1
s_sorted_prob: resq 1
s_moe_out: resq 1
route_deferred: resd 1
alignb 8
decode_q_input: resq 1
imma_input: resq 1
imma_q: resq 1
imma_sc: resq 1
logits: resq 1
state_va: resq 1
token_ids_va: resq 1
rope_va: resq 1
head_in: resq 1
kv_at: resq 1
rope_freq: resd 256
alignb 64
rope_host: resd CHUNK*256
section .text
bad_shape:
    lea rdi,[state_err]
    jmp fatal
; Append a null-terminated string. Leave RDI on the terminating byte.
append_str:
    lodsb
    stosb
    test al,al
    jnz append_str
    dec rdi
    ret
; Read architecture-specific U32 or F32 scalar metadata, default zero.
parameter_address:
    push rdi
    lea rdi,[key_arch]
    call gg_meta
    mov rcx,[rax+4]
    lea rsi,[rax+12]
    lea rdi,[keybuf]
    rep movsb
    mov al,'.'
    stosb
    pop rsi
    call append_str
    lea rdi,[keybuf]
    jmp gg_meta
parameter:
    call parameter_address
    test rax,rax
    jz .done
    mov ecx,[rax]
    cmp ecx,4
    je .load
    cmp ecx,6
    jne bad_shape
.load:
    mov eax,[rax+4]
.done:
    ret
%macro PARAM 2
section .rodata
%%key: db %2,0
section .text
    lea rdi,[%%key]
    call parameter
    mov [%1],rax
%endmacro
%macro RANGE 3
    cmp qword [%1],%2
    jb bad_shape
    cmp qword [%1],%3
    ja bad_shape
%endmacro
%macro REQUIRED 2
    lea rdi,[%2]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [%1],rax
%endmacro
graph_init:
    mov qword [nlinear],0
    PARAM nlayer,'block_count'
    PARAM interval,'full_attention_interval'
    cmp qword [interval],0
    jne .interval
    mov qword [interval],4
.interval:
    lea rdi,[recurrent_key]
    call parameter_address
    mov [recurrent_flags],rax
    test rax,rax
    jz .schedule
    cmp dword [rax],9
    jne bad_shape
    cmp dword [rax+4],7
    jne bad_shape
    mov rcx,[rax+8]
    cmp rcx,[nlayer]
    jb bad_shape
.schedule:
    PARAM dim,'embedding_length'
    PARAM nhead,'attention.head_count'
    PARAM nkv,'attention.head_count_kv'
    PARAM hdim,'attention.key_length'
    PARAM rope_dim,'rope.dimension_count'
    PARAM theta,'rope.freq_base'
    PARAM epsilon,'attention.layer_norm_rms_epsilon'
    PARAM hkey,'ssm.group_count'
    PARAM hvalue,'ssm.time_step_rank'
    PARAM experts,'expert_count'
    PARAM topk,'expert_used_count'
    PARAM expert_scale,'expert_weights_scale'
    cmp dword [expert_scale],0
    jne .scale
    mov dword [expert_scale],0x3f800000
.scale:
    cmp qword [experts],0
    jne .expert_width
    PARAM ffwidth,'feed_forward_length'
    jmp .ff_size
.expert_width:
    PARAM ffwidth,'expert_feed_forward_length'
    PARAM sharedwidth,'expert_shared_feed_forward_length'
    RANGE sharedwidth,32,MAX_WIDTH
    test byte [sharedwidth],31
    jnz bad_shape
.ff_size:
    RANGE ffwidth,32,MAX_WIDTH
    test byte [ffwidth],31
    jnz bad_shape
    PARAM temp,'ssm.state_size'
    RANGE temp,128,128
    PARAM temp,'ssm.conv_kernel'
    RANGE temp,4,4
    RANGE nlayer,1,64
    RANGE dim,32,4096
    RANGE nhead,1,64
    RANGE nkv,1,64
    RANGE hkey,1,32
    RANGE hvalue,1,64
    RANGE rope_dim,2,256
    RANGE max_seq,1,65536
    test byte [dim],31
    jnz bad_shape
    test byte [rope_dim],1
    jnz bad_shape
    RANGE experts,0,512
    RANGE topk,0,16
    mov rax,[experts]
    cmp rax,[topk]
    jb bad_shape
    test rax,rax
    jnz .has_experts
    cmp qword [topk],0
    jne bad_shape
    jmp .dense
.has_experts:
    mov rax,[topk]
    imul rax,[dim]
    cmp rax,MAX_WIDTH
    ja bad_shape
    mov rax,[topk]
    imul rax,[ffwidth]
    cmp rax,MAX_WIDTH
    ja bad_shape
    cmp qword [topk],0
    je bad_shape
.dense:
    cmp qword [hdim],128
    je .hdim
    cmp qword [hdim],256
    jne bad_shape
.hdim:
    mov rax,[hdim]
    cmp rax,[rope_dim]
    jb bad_shape
    imul rax,[nhead]
    cmp rax,MAX_WIDTH/2
    ja bad_shape
    mov [qwidth],rax
    mov rax,[hdim]
    imul rax,[nkv]
    mov [kvwidth],rax
    imul rax,[max_seq]
    shl rax,2
    mov cl,[kv_half]
    shr rax,cl
    mov [kv_bytes],rax
    mov rax,[hkey]
    lea rcx,[rax-1]
    test rax,rcx
    jnz bad_shape
    shl rax,7
    mov [keywidth],rax
    mov rcx,[hvalue]
    shl rcx,7
    mov [valuewidth],rcx
    lea rax,[rcx+rax*2]
    mov [convwidth],rax
    imul rax,12
    mov [conv_bytes],rax
    shl rcx,9
    mov [ssm_bytes],rcx
    mov rax,[nhead]
    xor edx,edx
    div qword [nkv]
    test rdx,rdx
    jnz bad_shape
    lea rcx,[rax-1]
    test rax,rcx
    jnz bad_shape
    bsf rax,rax
    mov [gqa_shift],rax
    REQUIRED embed,emb_name
    mov ecx,[rax+tensor.n]
    mov [vocab],rcx
    cmp ecx,262144
    ja bad_shape
    lea rdi,[lm_name]
    call gg_tensor
    test rax,rax
    cmovz rax,[embed]
    mov [lm_head],rax
    cmp byte [is_qwen4],0
    jne .q4_meta
    mov byte [mtp_ready],0
    PARAM temp,'nextn_predict_layers'
    mov rax,[temp]
    cmp rax,[nlayer]
    jae bad_shape
    sub [nlayer],rax
    REQUIRED final_norm,final_norm_name
    jmp .meta_done
.q4_meta:
    call qwen4_init_meta
.meta_done:
%macro SHAPE 4-5 0
    mov rdi,%1
    test rdi,rdi
    jz bad_shape
    mov rax,%2
    cmp [rdi+tensor.k],eax
    jne bad_shape
    mov rax,%3
    cmp [rdi+tensor.n],eax
    jne bad_shape
    mov rax,%4
    cmp [rdi+tensor.experts],eax
    jne bad_shape
    mov eax,[rdi+tensor.type]
    %if %5
        test eax,eax
        jnz bad_shape
    %else
        cmp qword [gemv_types+rax*8],0
        je bad_shape
    %endif
%endmacro
    SHAPE [embed],[dim],[vocab],1
    SHAPE [lm_head],[dim],[vocab],1
    cmp byte [is_qwen4],0
    jne .skip_fnorm_shape
    SHAPE [final_norm],[dim],1,1,1
.skip_fnorm_shape:
    xor r12d,r12d
    lea r13,[layers]
.layer:
    lea rdi,[keybuf]
    mov dword [rdi],'blk.'
    add rdi,4
    mov eax,r12d
    cmp eax,10
    jb .digit
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    stosb
    mov eax,edx
.digit:
    add al,'0'
    stosb
    mov al,'.'
    stosb
    mov r14,rdi
    %assign field 0
%macro FIELD 2
    %xdefine %1 (8*field)
    %assign field field+1
section .rodata
%%name: db %2,0
section .text
    mov rdi,r14
    lea rsi,[%%name]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    mov [r13+%1],rax
%endmacro
    FIELD AN,'attn_norm.weight'
    FIELD PN,'post_attention_norm.weight'
    FIELD QKV,'attn_qkv.weight'
    FIELD Z,'attn_gate.weight'
    FIELD ALPHA,'ssm_alpha.weight'
    FIELD BETA,'ssm_beta.weight'
    FIELD CONV,'ssm_conv1d.weight'
    FIELD ACOEF,'ssm_a'
    FIELD DT,'ssm_dt.bias'
    FIELD SN,'ssm_norm.weight'
    FIELD SO,'ssm_out.weight'
    FIELD WQ,'attn_q.weight'
    FIELD WK,'attn_k.weight'
    FIELD WV,'attn_v.weight'
    FIELD WO,'attn_output.weight'
    FIELD QN,'attn_q_norm.weight'
    FIELD KN,'attn_k_norm.weight'
    FIELD DG,'ffn_gate.weight'
    FIELD DU,'ffn_up.weight'
    FIELD DDW,'ffn_down.weight'
    FIELD ROUTER,'ffn_gate_inp.weight'
    FIELD EG,'ffn_gate_exps.weight'
    FIELD EU,'ffn_up_exps.weight'
    FIELD ED,'ffn_down_exps.weight'
    FIELD SG,'ffn_gate_shexp.weight'
    FIELD SU,'ffn_up_shexp.weight'
    FIELD SD,'ffn_down_shexp.weight'
    FIELD SROUTER,'ffn_gate_inp_shexp.weight'
    %xdefine HC_AN (8*28)
    %xdefine HC_AD (8*29)
    %xdefine HC_AI (8*30)
    %xdefine HC_AU (8*31)
    %xdefine HC_FN (8*32)
    %xdefine HC_FD (8*33)
    %xdefine HC_FI (8*34)
    %xdefine HC_FU (8*35)
    cmp byte [is_qwen4],0
    je .no_q4_layer
    call qwen4_init_layer
.no_q4_layer:
    cmp r12,[nlayer]
    jae .mtp_layer_flag
    mov rcx,[recurrent_flags]
    test rcx,rcx
    jz .interval_flag
    movzx edx,byte [rcx+r12+16]
    jmp .validate_flag
.interval_flag:
    lea rax,[r12+1]
    xor edx,edx
    div qword [interval]
.validate_flag:
    test edx,edx
    setnz al
    cmp qword [r13+QKV],0
    setne cl
    cmp al,cl
    jne bad_shape
    movzx eax,al
    add [nlinear],rax
    jmp .layer_flag_ok
.mtp_layer_flag:
    cmp qword [r13+QKV],0
    jne bad_shape
.layer_flag_ok:
    cmp byte [is_qwen4],0
    jne .skip_an_pn_shape
    SHAPE [r13+AN],[dim],1,1,1
    SHAPE [r13+PN],[dim],1,1,1
.skip_an_pn_shape:
    cmp qword [r13+QKV],0
    je .full_shapes
    SHAPE [r13+QKV],[dim],[convwidth],1
    SHAPE [r13+Z],[dim],[valuewidth],1
    SHAPE [r13+ALPHA],[dim],[hvalue],1
    SHAPE [r13+BETA],[dim],[hvalue],1
    SHAPE [r13+CONV],4,[convwidth],1,1
    SHAPE [r13+ACOEF],[hvalue],1,1,1
    SHAPE [r13+DT],[hvalue],1,1,1
    SHAPE [r13+SN],128,1,1,1
    SHAPE [r13+SO],[valuewidth],[dim],1
    jmp .ff_shapes
.full_shapes:
    mov rcx,[qwidth]
    add rcx,rcx
    SHAPE [r13+WQ],[dim],rcx,1
    SHAPE [r13+WK],[dim],[kvwidth],1
    SHAPE [r13+WV],[dim],[kvwidth],1
    SHAPE [r13+WO],[qwidth],[dim],1
    cmp qword [r13+QN],0
    je .qn_shape_skip
    SHAPE [r13+QN],[hdim],1,1,1
.qn_shape_skip:
    cmp qword [r13+KN],0
    je .kn_shape_skip
    SHAPE [r13+KN],[hdim],1,1,1
.kn_shape_skip:
.ff_shapes:
    cmp qword [experts],0
    je .ff_dense
    SHAPE [r13+ROUTER],[dim],[experts],1
    SHAPE [r13+EG],[dim],[ffwidth],[experts]
    SHAPE [r13+EU],[dim],[ffwidth],[experts]
    SHAPE [r13+ED],[ffwidth],[dim],[experts]
    SHAPE [r13+SG],[dim],[sharedwidth],1
    SHAPE [r13+SU],[dim],[sharedwidth],1
    SHAPE [r13+SD],[sharedwidth],[dim],1
    SHAPE [r13+SROUTER],[dim],1,1
    jmp .checked
.ff_dense:
    SHAPE [r13+DG],[dim],[ffwidth],1
    SHAPE [r13+DU],[dim],[ffwidth],1
    SHAPE [r13+DDW],[ffwidth],[dim],1
.checked:
    add r13,320
    inc r12
    mov rax,[nlayer]
    movzx ecx,byte [mtp_ready]
    add rax,rcx
    cmp r12,rax
    jb .layer
    ret

; Allocate compact exact-sized token-major activation buffers for CHUNK=512
; (~141 MiB on 35B, ~72 MiB on 0.8B -> keeps peak VRAM < 22.2 GiB at 32K!)
; and exact per-layer persistent hybrid state.
%macro ACT_SLOT_BYTES 2
    ; Computes 256B-aligned bytes = ((CHUNK * (%2) * 4) + 255) & ~255, adds to R12
    mov rax,%2
    imul rax,CHUNK*4
    add rax,255
    and rax,~255
    mov [%1],r12
    add r12,rax
%endmacro

; alloc_state(rdi = bytes) -> rax = VRAM VA. Allocates one per-layer state buffer (attention
; KV or DeltaNet conv/SSM state) in graph_alloc's .layer loop, which runs last and keeps the
; layer index in r12. On failure the host build reports the largest --max-seq that fits.
alloc_state:
    xor esi,esi
    call gpu_alloc
    test rax,rax
%ifdef BAREMETAL_BRIDGE
    jz fail_gpu                     ; bare metal has no --max-seq and must not leak probe allocations
%else
    jz fail_state
%endif
    ret

%ifndef BAREMETAL_BRIDGE
STATE_PROBE_BYTES equ 2<<20         ; granule used to measure the VRAM still free
STATE_PROBE_MAX equ 65536           ; probe at most 128 GiB
STATE_MARGIN equ 64<<20             ; page rounding of the 2 MiB-paged state buffers
STATE_SEQ_ALIGN equ 256             ; suggested --max-seq is a multiple of this

; Per-layer state did not fit. Every other buffer is already allocated, so measure the free
; VRAM and solve for the attention cache length that fits:
;   free + KV already allocated - DeltaNet state still to allocate - margin
;   >= 2 * attention layers * bytes per position * max_seq
; The process exits through fatal, which releases the probe allocations.
fail_state:
    xor ebx,ebx                     ; attention layers in total
    xor r13d,r13d                   ; attention layers already allocated (index < r12)
    xor r15d,r15d                   ; DeltaNet state bytes still needed (index >= r12)
    mov r10,[nlayer]
    movzx eax,byte [mtp_ready]
    add r10,rax
    xor ecx,ecx
    lea rdx,[layers]
.walk:
    cmp qword [rdx+QKV],0
    jne .deltanet
    inc rbx
    cmp rcx,r12
    jae .walk_next
    inc r13
    jmp .walk_next
.deltanet:
    cmp rcx,r12
    jb .walk_next
    add r15,[conv_bytes]
    add r15,[ssm_bytes]
.walk_next:
    add rdx,320
    inc rcx
    cmp rcx,r10
    jb .walk
    xor r14d,r14d                   ; free VRAM found by the probe
.probe:
    mov rax,STATE_PROBE_MAX*STATE_PROBE_BYTES
    cmp r14,rax
    jae .probed
    mov edi,STATE_PROBE_BYTES
    xor esi,esi
    call gpu_alloc
    test rax,rax
    jz .probed
    add r14,STATE_PROBE_BYTES
    jmp .probe
.probed:
    test rbx,rbx
    jz .no_fit
    mov rax,[kv_bytes]
    imul rax,r13
    shl rax,1                       ; K and V of the attention layers already allocated
    add rax,r14
    sub rax,r15
    sub rax,STATE_MARGIN
    jle .no_fit
    mov r8,rax                      ; budget for the whole attention cache
    mov rax,[kv_bytes]
    xor edx,edx
    div qword [max_seq]             ; exact: kv_bytes = max_seq * bytes per position
    imul rax,rbx
    shl rax,1                       ; cache bytes per position over all attention layers
    mov rcx,rax
    mov rax,r8
    xor edx,edx
    div rcx
    and rax,~(STATE_SEQ_ALIGN-1)
    cmp rax,STATE_SEQ_ALIGN
    jb .no_fit
    cmp rax,[max_seq]
    jae .no_fit                     ; the shortfall is not the cache: keep the generic message
    mov r12,rax
    lea rdi,[bad_seq_head]
    call sys_write_str
    mov rdi,[max_seq]
    call sys_print_u64
    lea rdi,[bad_seq_mid]
    call sys_write_str
    mov rdi,r12
    call sys_print_u64
    lea rdi,[bad_seq_tail]
    jmp fatal
.no_fit:
    lea rdi,[bad_gpu]
    jmp fatal
%endif

graph_alloc:
    push r12
    push r13
    push r14
    push r15
    ; Compute exact per-token max widths across DeltaNet, Full-Attn, and MoE
    mov r8,[convwidth]
    mov rax,[qwidth]
    add rax,rax
    cmp r8,rax
    cmovb r8,rax                    ; r8 = w_qkv = max(convwidth, 2*qwidth)
    cmp r8,8192
    jae .w_qkv_ok
    mov r8d,8192                    ; >= cross-arch DeltaNet/QKV ceiling (e.g. 6144)
.w_qkv_ok:
    mov r9,[valuewidth]
    cmp r9,[qwidth]
    cmovb r9,[qwidth]
    cmp r9,[keywidth]
    cmovb r9,[keywidth]
    cmp r9,[kvwidth]
    cmovb r9,[kvwidth]              ; r9 = w_val = max(valuewidth, qwidth, keywidth, kvwidth)
    cmp r9,4096
    jae .w_val_ok
    mov r9d,4096
.w_val_ok:
    mov r10,[keywidth]
    cmp r10,[kvwidth]
    cmovb r10,[kvwidth]             ; r10 = w_key = max(keywidth, kvwidth)
    cmp r10,2048
    jae .w_key_ok
    mov r10d,2048
.w_key_ok:
    mov r11,[topk]
    test r11,r11
    jnz .w_tk_ok
    mov r11d,1                      ; r11 = w_tk = max(topk, 1)
.w_tk_ok:
    mov rcx,[ffwidth]
    imul rcx,r11
    cmp rcx,[sharedwidth]
    cmovb rcx,[sharedwidth]
    cmp rcx,8192
    jae .w_ff_ok
    mov ecx,8192                    ; >= cross-arch FFN ceiling & argmax scratch
.w_ff_ok:                           ; rcx = w_ff
    mov rdx,[experts]
    cmp rdx,256
    jae .w_exp_ok
    mov edx,256                     ; rdx = w_exp = max(experts, 256)
.w_exp_ok:
    mov rsi,[hvalue]
    cmp rsi,64
    jae .w_hv_ok
    mov esi,64                      ; >= cross-arch DeltaNet head ceiling
.w_hv_ok:
    mov r13,[dim]
    cmp r13,2048
    jae .w_dim_ok
    mov r13d,2048                   ; >= cross-arch hidden-dim ceiling
.w_dim_ok:
    ; Pass 1: compute offsets relative to 0 in R12 (stored temporarily in slot vars)
    xor r12d,r12d
    ACT_SLOT_BYTES sx,r13
    ACT_SLOT_BYTES sx_norm,r13
    ACT_SLOT_BYTES sdn,r13
    ACT_SLOT_BYTES srouted,r13
    ACT_SLOT_BYTES sqkv,r8
    ACT_SLOT_BYTES sconv,r8
    ACT_SLOT_BYTES sz,r9
    ACT_SLOT_BYTES sout,r9
    ACT_SLOT_BYTES snorm,r9
    ACT_SLOT_BYTES sq,r9
    ACT_SLOT_BYTES sv,r9
    ACT_SLOT_BYTES sk,r10
    ACT_SLOT_BYTES sa,rsi
    ACT_SLOT_BYTES sb,rsi
    ACT_SLOT_BYTES sgate,rcx
    ACT_SLOT_BYTES sup,rcx
    ACT_SLOT_BYTES sroute,rdx
    ACT_SLOT_BYTES ssroute,1
    ACT_SLOT_BYTES sids,r11
    ACT_SLOT_BYTES sprob,r11
    ACT_SLOT_BYTES s_sorted_tok,r11
    ACT_SLOT_BYTES s_sorted_slot,r11
    ACT_SLOT_BYTES s_sorted_prob,r11
    ; Small fixed-size bucketing arrays (s_exp_cnt, s_exp_off: 4096 B each)
    mov [s_exp_cnt],r12
    add r12,4096
    mov [s_exp_off],r12
    add r12,10240                   ; offsets plus up to 512 four-word tile descriptors
    ; Deterministic routed MoE prefill output buffer: [CHUNK * topk * dim] f32 (only if MoE!)
    mov [s_moe_out],r12
    cmp qword [experts],0
    je .act_alloc_now
    mov rax,[dim]
    imul rax,r11
    imul rax,CHUNK*4
    add rax,255
    and rax,~255
    add r12,rax
.act_alloc_now:
    mov rdi,r12
    xor esi,esi
    call alloc_checked
    ; Rebase all 26 activation/MoE pointers by base VA in RAX
    lea rdi,[sx]
    mov ecx,26
.rebase_act:
    add [rdi],rax
    add rdi,8
    loop .rebase_act
    pop r15
    pop r14
    pop r13
    pop r12

    cmp byte [is_qwen4],0
    je .no_q4_alloc
    call qwen4_alloc
.no_q4_alloc:
    cmp byte [use_imma],0
    je .have_imma
    mov rdi,MAX_WIDTH*CHUNK*9/8
    xor esi,esi
    call alloc_checked
    mov [imma_q],rax
    add rax,MAX_WIDTH*CHUNK
    mov [imma_sc],rax
    call prepare_imma_weights
.have_imma:
    mov edi,4<<20
    xor esi,esi
    call alloc_checked
    mov [logits],rax
    mov rax,[ctrl]
    add rax,0x3000
    mov [state_va],rax
    add rax,0x100
    mov [token_ids_va],rax
    mov edi,CHUNK*1024
    mov esi,2|16                    ; BAR-mapped WC VRAM for fast GPU RoPE reads + NT burst writes
    call alloc_checked
    mov [rope_va],rax
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.layer:
    mov rdi,[kv_bytes]
    mov r15,rdi
    cmp qword [r13+QKV],0
    je .alloc
    mov rdi,[conv_bytes]
    mov r15,[ssm_bytes]
.alloc:
    call alloc_state
    mov [r14],rax
    mov rdi,r15
    call alloc_state
    mov [r14+8],rax
    inc r12
    add r13,320
    add r14,16
    mov rax,[nlayer]
    movzx ecx,byte [mtp_ready]
    add rax,rcx
    cmp r12,rax
    jb .layer
    call update_rope_freq
    call clear_state
    ; NOTE: context-1 state is allocated LAZILY on first bm_ctx_switch(1).
    ; Eager allocation here shifted the bump-heap layout and regressed
    ; decode ~10x on hardware (window 14) — never move it back to init.
    ; Build the persistent graph for the initial context length.
    jmp build_decode_graph

; Recompute cached inverse frequencies for partial RoPE (called on init + cross-arch switch).
global update_rope_freq
update_rope_freq:
    xor ecx,ecx
.freq:
    cvtsi2ss xmm0,ecx
    addss xmm0,xmm0
    cvtsi2ss xmm1,qword [rope_dim]
    divss xmm0,xmm1
    movss [temp],xmm0
    fld dword [temp]
    fchs
    fld dword [theta]
    fyl2x
    fld st0
    frndint
    fxch st1
    fsub st0,st1
    f2xm1
    fld1
    faddp
    fscale
    fstp st1
    fstp dword [rope_freq+rcx*4]
    inc ecx
    lea eax,[rcx*2]
    cmp rax,[rope_dim]
    jb .freq
    ret

clear_state:
    mov qword [position],0
    mov rdi,[stage]
    xor eax,eax
    mov rcx,[ssm_bytes]
    cmp rcx,[conv_bytes]
    cmovb rcx,[conv_bytes]
    shr rcx,3
    rep stosq
    sfence
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.zero:
    cmp qword [r13+QKV],0
    je .skip
    mov rdi,[r14]
    mov rsi,[stage]
    mov rdx,[conv_bytes]
    call gpu_dma_copy
    mov rdi,[r14+8]
    mov rsi,[stage]
    mov rdx,[ssm_bytes]
    call gpu_dma_copy
.skip:
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .zero
    cmp byte [is_qwen4],0
    je .clear_done
    call qwen4_clear_state
.clear_done:
    ret


; ============================================================================
; bm_ctx_alloc_second - allocate context-1 state set (mirror of init alloc)
; ============================================================================
bm_ctx_alloc_second:
    cld
    push r12
    push r13
    push r14
    push r15
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[ctx_ptrs2]
.ctx2_layer:
    mov rdi,[kv_bytes]
    mov r15,rdi
    cmp qword [r13+QKV],0
    je .ctx2_alloc
    mov rdi,[conv_bytes]
    mov r15,[ssm_bytes]
.ctx2_alloc:
    xor esi,esi
    call alloc_checked
    mov [r14],rax
    mov rdi,r15
    xor esi,esi
    call alloc_checked
    mov [r14+8],rax
    inc r12
    add r13,320
    add r14,16
    mov rax,[nlayer]
    movzx ecx,byte [mtp_ready]
    add rax,rcx
    cmp r12,rax
    jb .ctx2_layer
    ; Zero-fill the GDN recurrent/conv states from the zeroed stage buffer
    ; (attention KV buffers are overwritten by position before being read).
    mov rdi,[stage]
    xor eax,eax
    mov rcx,[ssm_bytes]
    cmp rcx,[conv_bytes]
    cmovb rcx,[conv_bytes]
    shr rcx,3
    rep stosq
    sfence
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[ctx_ptrs2]
.ctx2_zero:
    cmp qword [r13+QKV],0
    je .ctx2_skip
    mov rdi,[r14]
    mov rsi,[stage]
    mov rdx,[conv_bytes]
    call gpu_dma_copy
    mov rdi,[r14+8]
    mov rsi,[stage]
    mov rdx,[ssm_bytes]
    call gpu_dma_copy
.ctx2_skip:
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .ctx2_zero
    mov qword [ctx_pos2],0
    mov qword [ctx_active],0
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; ============================================================================
; bm_ctx_switch(edi=slot 0|1) - make slot the active context: swap
; [state_ptrs]<->[ctx_ptrs2] and [position]<->[ctx_pos2], then rebuild the
; baked single-token decode graph (emit reads current ptrs/position).
; ============================================================================


; ============================================================================
; bm_ctx_upload_wts2 - upload second-model weights (PLE superblock slot,
; repurposed when is_qwen4==0) into a fresh VRAM region for ctx1.
; Returns RAX = region base, or 0 when no wts2 blob is present.
; Same-geometry/same-tokenizer weights only (tensor metadata from the
; primary GGUF stays valid; tensor data differs). IMMA packed views are
; primary-weights-specific, so IMMA is disabled for future emits.
; ============================================================================
bm_ctx_upload_wts2:
    cld
    ; edi = slot. DMA that slot's weights file (RAM src ctx_wts[slot])
    ; into the [weights] VRAM region if not already loaded.
    ; Returns rax=1 loaded/already, 0 = no source (region untouched).
    push r12
    push r13
    push r14
    push r15
    push rbp
    mov ebp,edi
    cmp [ctx_wts_loaded],rbp
    je .up_present
    cmp byte [vram_blob],0
    jne .up_vram
    cmp byte [blob_mode],0
    jne .up_blob
    mov r13,[ctx_wts+rbp*8]
    test r13,r13
    jz .up_none
    cmp byte [is_qwen4],0
    jne .up_none
    mov r12,[weights]
    mov r14,[data_bytes]
.up_loop:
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
    jnz .up_loop
    mov [ctx_wts_loaded],rbp
    jmp .up_present
.up_blob:
    cmp byte [is_qwen4],0
    jne .up_none
    mov r12,[weights]
    mov r13,[blob_hdr]
    cmp ebp,1
    jne .up_b0
    mov r13,[blob_hdr+16]
.up_b0:
    mov r14,[data_bytes]
.up_bloop:
    mov r15d,16<<20
    cmp r14,r15
    cmovb r15,r14
    xor edi,edi
    cmp ebp,1
    jne .up_bid
    mov edi,2
.up_bid:
    mov rsi,r13
    mov rdx,[stage]
    mov rcx,r15
    call bm_blob_read
    mov rdi,r12
    mov rsi,[stage]
    mov rdx,r15
    call gpu_dma_copy
    add r12,r15
    add r13,r15
    sub r14,r15
    jnz .up_bloop
    mov [ctx_wts_loaded],rbp
    jmp .up_present
.up_vram:
    cmp byte [is_qwen4],0
    jne .up_none
    mov rax,[ctx_wts+rbp*8]
    test rax,rax
    jz .up_none
    mov [weights],rax
    mov [ctx_wts_loaded],rbp
    push rax
    mov al,0x57
    call bm_emit_ser
    pop rax
    call eng_hex32
    mov al,10
    call bm_emit_ser
.up_present:
    mov eax,1
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    ret
.up_none:
    xor eax,eax
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    ret

bm_ctx_switch:
    cld
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r8d,edi
    cmp r8d,1
    ja .ctxsw_done
    cmp [ctx_active],r8
    je .ctxsw_done
    ; P2b: cross-arch switch -> reparse target arch metadata + tokenizer
    cmp byte [arch2_present],0
    je .ctxsw_arch_done
    cmp byte [arch2_same],0
    jne .ctxsw_arch_done
    cmp byte [ctx_arch],r8b
    je .ctxsw_arch_done
    push r8
    cmp byte [blob_mode],0
    jne .ctxsw_blob_src
    cmp r8d,1
    jne .ctxsw_use_prim
    mov rax,[bm_env_ptr]
    mov rax,[rax+240]
    mov [file_base],rax
    mov rax,[bm_env_ptr]
    mov rax,[rax+248]
    mov rcx,[file_base]
    add rax,rcx
    mov [file_end],rax
    jmp .ctxsw_parsed_src
.ctxsw_use_prim:
    mov rax,[prim_file_base]
    mov [file_base],rax
    mov rax,[prim_file_end]
    mov [file_end],rax
    jmp .ctxsw_parsed_src
.ctxsw_blob_src:
    mov edi,r8d
    cmp edi,1
    jne .ctxsw_b0
    mov edi,2
    mov rax,[bm_env_ptr]
    mov rcx,[rax+248]
    jmp .ctxsw_bsz
.ctxsw_b0:
    xor edi,edi
    mov rax,[bm_env_ptr]
    mov rcx,[rax+8]
.ctxsw_bsz:
    xor esi,esi
    mov rdx,[blob_win]
    cmp rcx,33554432
    jbe .ctxsw_bszang
    mov ecx,33554432
.ctxsw_bszang:
    call bm_blob_read
    mov rax,[blob_win]
    mov [file_base],rax
    cmp r8d,1
    jne .ctxsw_bend0
    mov rax,[bm_env_ptr]
    mov rax,[rax+248]
    jmp .ctxsw_bend
.ctxsw_bend0:
    mov rax,[bm_env_ptr]
    mov rax,[rax+8]
.ctxsw_bend:
    add rax,[blob_win]
    mov [file_end],rax
.ctxsw_parsed_src:
    call gg_parse_at
    call graph_init
    call update_rope_freq
    call tokenizer_init
    call tok_tr_refresh
    call bm_extract_gguf_meta
    cmp byte [blob_mode],0
    je .ctxsw_nohdr
    mov rax,[data_base]
    sub rax,[blob_win]
    cmp r8d,1
    jne .ctxsw_hdr0
    mov [blob_hdr+16],rax
    jmp .ctxsw_nohdr
.ctxsw_hdr0:
    mov [blob_hdr],rax
.ctxsw_nohdr:
    pop r8
    mov [ctx_arch],r8b
    mov qword [ctx_wts_loaded],2
.ctxsw_arch_done:
    cmp r8d,1
    jne .ctxsw_noalloc
    cmp qword [ctx_ptrs2],0
    jne .ctxsw_noalloc
    push r8
    call bm_ctx_alloc_second
    pop r8
.ctxsw_noalloc:
    mov edi,r8d
    push r8
    call bm_ctx_upload_wts2
    pop r8
    ; P2b: repack IMMA views for the just-uploaded arch weights (init only
    ; packed the primary arch; scratch buffers may not exist yet either).
    cmp byte [use_imma],0
    je .ctxsw_noimm
    push r8
    cmp qword [imma_q],0
    jne .ctxsw_imm_prep
    mov rdi,MAX_WIDTH*CHUNK*9/8
    xor esi,esi
    call alloc_checked
    mov [imma_q],rax
    add rax,MAX_WIDTH*CHUNK
    mov [imma_sc],rax
.ctxsw_imm_prep:
    call prepare_imma_weights
    pop r8
.ctxsw_noimm:
.wts_keep:
    ; Save current pool triple into the outgoing slot
    mov rax,[ctx_active]
    mov rcx,[dec_pool]
    mov [ctx_pools+rax*8],rcx
    movzx ecx,byte [dec_long]
    mov [ctx_declong+rax],cl
    movzx ecx,byte [dec_linked]
    mov [ctx_declinked+rax],cl
    mov rcx,[dec_tot_cnt]
    mov [ctx_totcnt+rax*8],rcx
    mov rcx,[dec_fwd_cnt]
    mov [ctx_fwdcnt+rax*8],rcx
    ; Swap position + state pointer sets (as before)
    mov rax,[position]
    mov rcx,[ctx_pos2]
    mov [position],rcx
    mov [ctx_pos2],rax
    lea rsi,[state_ptrs]
    lea rdi,[ctx_ptrs2]
    xor edx,edx
.ctxsw_lp:
    mov rax,[rsi+rdx*8]
    mov rcx,[rdi+rdx*8]
    mov [rsi+rdx*8],rcx
    mov [rdi+rdx*8],rax
    inc rdx
    cmp rdx,128
    jb .ctxsw_lp
    mov [ctx_active],r8
    ; Load target context's baked pool (build once, lazily)
    cmp qword [ctx_pools+r8*8],0
    jne .ctxsw_havepool
    mov edi,2<<20
    mov esi,2|8|16
    call alloc_checked
    mov [dec_pool],rax
    call build_decode_graph
    mov rax,[ctx_active]
    mov rcx,[dec_pool]
    mov [ctx_pools+rax*8],rcx
    movzx ecx,byte [dec_long]
    mov [ctx_declong+rax],cl
    movzx ecx,byte [dec_linked]
    mov [ctx_declinked+rax],cl
    mov rcx,[dec_tot_cnt]
    mov [ctx_totcnt+rax*8],rcx
    mov rcx,[dec_fwd_cnt]
    mov [ctx_fwdcnt+rax*8],rcx
    jmp .ctxsw_done
.ctxsw_havepool:
    mov rax,[ctx_pools+r8*8]
    mov [dec_pool],rax
    movzx eax,byte [ctx_declong+r8]
    mov [dec_long],al
    movzx eax,byte [ctx_declinked+r8]
    mov [dec_linked],al
    mov rcx,[ctx_totcnt+r8*8]
    mov [dec_tot_cnt],rcx
    mov rcx,[ctx_fwdcnt+r8*8]
    mov [dec_fwd_cnt],rcx
    mov byte [dec_inv_all],1
.ctxsw_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; bm_ctx_reset_slot(edi=slot) - zero that context (position=0, GDN states),
; restoring the previously active context afterwards.
; ============================================================================
bm_ctx_reset_slot:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov r13,[ctx_active]
    mov edi,r12d
    call bm_ctx_switch
    call clear_state
    mov edi,r13d
    call bm_ctx_switch
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

%macro Q8_DECODE_WEIGHT 2
    mov %1,[%2+tensor.offset]
    add %1,[weights]
    cmp qword [%2+tensor.imma],0
    cmovne %1,[%2+tensor.imma]
%endmacro

; --- Graph Construction Helpers ---
%macro ARG 2
    mov rax,%2
    mov [args+8*%1],rax
%endmacro
%macro ARG32_AT 2
    mov eax,%2
    mov [args+%1],eax
%endmacro
%macro ARG64_AT 2
    mov rax,%2
    mov [args+%1],rax
%endmacro
%macro WEIGHT_VA 2
    mov rax,%2
    mov rax,[rax+tensor.offset]
    add rax,[weights]
    mov [args+%1],rax
%endmacro
%macro WEIGHT 2
    mov rax,%2
    test rax,rax
    jz bad_shape
    cmp dword [rax+tensor.type],0
    jne bad_shape
    mov rax,[rax+tensor.offset]
    add rax,[weights]
    mov [args+8*%1],rax
%endmacro
%macro OP 2
    mov edi,%1
    mov rsi,%2
    call launch
%endmacro
%macro OP_EX 5
    ; %1=sym, %2=grid_x, %3=block_x, %4=regs, %5=shmem
    mov dword [k_block_x],%3
    mov dword [k_regs],%4
    mov dword [k_shmem],%5
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,%1
    mov rsi,%2
    call launch_ex
%endmacro

; Legacy fallback GEMV macro (used for cold synthetic formats like F16 MoE)
%macro GEMV 3-7 1,1,0,gemv_types
    mov rdx,%1
    test rdx,rdx
    jz bad_shape
    ARG 0,[rdx+tensor.offset]
    mov rax,[weights]
    add [args],rax
    ARG 1,%2
    ARG 2,%3
    ARG 3,[sids]
    mov eax,[rdx+tensor.k]
    mov [args+32],rax
    mov rcx,[rdx+tensor.row]
    mov [args+40],rcx
    mov esi,[rdx+tensor.n]
    mov [args+48],rsi
    ARG 7,%4
    %ifnidn %7,expert_down_types
        mov [grid_z],eax
    %endif
    ARG 8,%5
    ARG 9,%6
    mov ecx,[rdx+tensor.type]
    mov edi,[%7+rcx*8]
    test edi,edi
    jz bad_shape
    call launch
    mov dword [grid_z],1
%endmacro

%macro VECTOR 6
    ARG 0,%2
    ARG 1,%3
    ARG 2,%4
    ARG 3,%5
    ARG 4,%6
    mov rsi,[args+24]
    add rsi,31
    shr rsi,5
    OP %1,rsi
%endmacro

; Vectorized RMSNorm using k_rmsnorm_256 (works for any dim % 4 == 0, any batch!)
; RDI=x_va, RSI=w_tensor, RDX=y_va, RCX=batch
emit_rmsnorm:
    mov qword [imma_input],0
    mov qword [decode_q_input],0
    mov [args+0x00],rdi
    mov rax,[rsi+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    mov [args+0x10],rdx
    mov eax,[dim]
    mov [args+0x18],eax
    mov eax,[epsilon]
    mov [args+0x1c],eax
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [dim]
    divss xmm0,xmm1
    movss [args+0x20],xmm0
    mov dword [grid_y],1
    mov dword [grid_z],1
    cmp ecx,1
    jne .float
    cmp byte [use_imma],0
    je .float
    cmp dword [dim],2048
    je .packed
    cmp dword [dim],1024
    jne .float
.packed:
    ; The decode quantizer and normalized FP32 view share the same reduction.
    mov [decode_q_input],rdx
    ARG64_AT 0x28,[imma_q]
    ARG64_AT 0x30,[imma_sc]
    OP_EX k_norm_quant256,1,256,56,1024
    ret
.float:
    OP_EX k_rmsnorm_256,rcx,256,48,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret

; Vectorized residual add: dst = a + b for total_elems floats (multiple of 4)
; RDI=a_va, RSI=b_va, RDX=dst_va, RCX=total_elems
emit_vec_add:
    mov [args+0x00],rdi
    mov [args+0x08],rsi
    mov [args+0x10],rdx
    mov [args+0x18],ecx
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea rsi,[rcx+511]
    shr rsi,9
    OP_EX k_vec_add_128,rsi,128,24,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret

; Fast single-matrix GEMV dispatcher:
;   RDI = tensor ptr, RSI = x_va, RDX = y_va, ECX = flags (bit0=add_res, bit1=mul_sig),
;   R8  = scale_va (for bit1), R9D = prefer_4w (1 = use 4w when K>=1024 & Q8_0)
; Uses turbo 128-thread Zero-I2FP kernels for Q8_0, Q4_K, Q6_K, F32; fallback otherwise.
emit_fast_gemv:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi                     ; tensor
    mov r12,rsi                     ; x_va
    mov r13,rdx                     ; y_va
    mov r14d,ecx                    ; flags
    mov r15,r8                      ; scale_va
    mov eax,[rbx+tensor.type]
    mov ecx,[rbx+tensor.k]
    cmp eax,8
    je .try_q8
    cmp eax,12
    je .try_q4k
    cmp eax,13
    je .try_q5k
    cmp eax,14
    je .try_q6k
    test r14d,r14d
    jnz .fallback                   ; F32/F16/Q5K with add_res -> fallback
    cmp eax,0
    je .try_f32
    cmp eax,30
    je .try_bf16
    jmp .fallback

.try_q8:
    ; Use 4-step 8B-aligned LDG.E.64 HMMA.16816.F32.F16 when batch >= 16, M % 64 == 0, K % 128 == 0, W_va % 8 == 0!
    cmp qword [batch],16
    jb .try_q8_gemv
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .try_q8_gemv
    test ecx,127
    jnz .try_q8_gemv
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,7
    jnz .try_q8_gemv
    cmp qword [batch],64
    jb .hmma
    cmp byte [use_imma],0
    je .hmma
    cmp qword [rbx+tensor.imma],0
    je .hmma
    test r14d,2                     ; scaled residual uses the HMMA epilogue
    jnz .hmma
    test ecx,255
    jnz .hmma
    cmp ecx,MAX_WIDTH
    ja .hmma
    cmp r12,[imma_input]
    je .quantized
    mov [imma_input],r12
    ; The shared quantizer and GEMMs read B at state + 16.
    ARG64_AT 0x00,[imma_q]
    ARG64_AT 0x08,[imma_sc]
    mov [args+0x10],r12
    mov rax,[state_va]
    sub rax,8
    mov [args+0x18],rax
    mov [args+0x20],ecx
    mov esi,[batch]
    add esi,127
    and esi,-128
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_quant_q8_batch,rsi,256,32,1024
.quantized:
    mov [args+0x00],r13
    mov rax,[rbx+tensor.imma]
    mov [args+0x08],rax
    ARG64_AT 0x10,[imma_q]
    ARG64_AT 0x18,[imma_sc]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x20],rax
    mov eax,[rbx+tensor.n]
    mov [args+0x28],eax
    shr eax,6
    mov [grid_y],eax
    ARG32_AT 0x2c,[rbx+tensor.k]
    ARG32_AT 0x30,[rbx+tensor.row]
    mov [args+0x34],r14d
    mov esi,[batch]
    add esi,127
    shr esi,7
    mov eax,[grid_y]
    imul eax,esi
    mov edi,k_gemm_imma_64x128_q8_0
    mov dword [k_block_x],256
    mov dword [k_regs],128
    mov dword [k_shmem],0x7800
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],8192
    cmp eax,40
    jae .imma_launch
    cmp qword [batch],192
    ja .imma64
    mov eax,[rbx+tensor.n]
    cmp eax,1024
    ja .imma64
    mov edi,k_gemm_imma_16x16_sk4_q8_0
    mov esi,eax
    shr esi,4
    mov eax,[batch]
    add eax,15
    shr eax,4
    mov [grid_y],eax
    mov dword [k_block_x],128
    mov dword [k_regs],64
    mov dword [k_shmem],0x2400
    jmp .imma_launch
.imma64:
    mov edi,k_gemm_imma_q8_0
    mov esi,[batch]
    add esi,63
    shr esi,6
    mov dword [k_regs],80
    mov dword [k_shmem],0x4800
.imma_launch:
    call launch_ex
    jmp .done
.hmma:
    mov eax,[rbx+tensor.n]
    mov [args+0x00],r13             ; Y_va
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags (bit0=add_res, bit1=mul_sigmoid)
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d                ; ceil(B / 64)
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17       ; 64 KB SMEM -> 4 CTAs/SM!
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6                       ; M / 64
    mov edi,k_gemm_q8_0_hmma_sm86
    call launch_ex
    jmp .done

.try_q8_gemv:
    test ecx,255
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax             ; M
    mov [args+0x1c],ecx             ; K
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax             ; row_stride
    mov [args+0x24],r14d            ; flags
    mov [args+0x28],r15             ; scale_va
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    test r9d,r9d
    jz .q8_1w
    cmp ecx,1024
    jb .q8_1w
    mov esi,[rbx+tensor.n]
    OP_EX k_gemv_q8_4w,rsi,128,48,1024
    jmp .done
.q8_1w:
    cmp qword [rbx+tensor.imma],0
    jne .q8_has_imma
    mov edi,k_gemv_q8_1w
    jmp .q8_layout
.q8_has_imma:
    ARG64_AT 0x00,[rbx+tensor.imma]
    mov edi,k_gemv_q8_planar
    cmp qword [batch],1
    jne .q8_layout
    test ecx,1023
    jnz .q8_layout
    ; Preserve the matrix arguments while the quantizer uses the common cbuf.
    mov rsi,args
    sub rsp,48
    mov rdi,rsp
    mov ecx,6
    rep movsq
    mov rdi,r12
    mov ecx,[rbx+tensor.k]
    call emit_decode_quant
    mov rsi,rsp
    mov rdi,args
    mov ecx,6
    rep movsq
    add rsp,48
    ARG64_AT 0x70,[imma_q]
    ARG64_AT 0x78,[imma_sc]
    mov edi,k_gemv_q8_dp4a
.q8_layout:
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX edi,rsi,128,64,1024
    jmp .done

.try_q4k:
    test r14d,2
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax
    mov [args+0x1c],ecx
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax
    mov [args+0x24],r14d
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q4k_1w,rsi,128,48,1024
    jmp .done

.try_q5k:
    cmp qword [batch],16
    jb .try_q5k_gemv
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .try_q5k_gemv
    test ecx,255
    jnz .try_q5k_gemv
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,15
    jnz .try_q5k_gemv
    mov [args+0x00],r13             ; Y_va
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_q5k_hmma_sm86
    call launch_ex
    jmp .done
.try_q5k_gemv:
    test r14d,2
    jnz .fallback
    test ecx,255
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax
    mov [args+0x1c],ecx
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax
    mov [args+0x24],r14d
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    mov dword [grid_z],1
    cmp dword [rbx+tensor.n],256
    jb .q5_1w
    mov edi,k_gemv_q5k_b4
    cmp qword [batch],4
    je .q5_bn_go
    mov edi,k_gemv_q5k_b2
    cmp qword [batch],2
    jne .q5_1w
.q5_bn_go:
    mov dword [grid_y],1
    OP_EX edi,rsi,128,64,1024
    jmp .done
.q5_1w:
    mov eax,[batch]
    mov [grid_y],eax
    OP_EX k_gemv_q5k_1w,rsi,128,64,1024
    jmp .done

.try_q6k:
    cmp qword [batch],16
    jb .try_q6k_dec
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .try_q6k_dec
    test ecx,255
    jnz .try_q6k_dec
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,1
    jnz .try_q6k_dec
    mov [args+0x00],r13             ; Y_va
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_q6k_hmma_sm86
    call launch_ex
    jmp .done
.try_q6k_dec:
    cmp byte [use_imma],0
    je .q6_f32
    cmp qword [batch],1
    jne .q6_f32
    test ecx,255
    jnz .q6_f32
    test r14d,2
    jnz .fallback
    mov rdi,r12
    call emit_decode_quant
    mov [args],r13
    WEIGHT_VA 0x08,rbx
    ARG64_AT 0x10,[imma_q]
    ARG32_AT 0x18,[rbx+tensor.n]
    ARG32_AT 0x1c,[rbx+tensor.k]
    ARG32_AT 0x20,[rbx+tensor.row]
    mov [args+0x24],r14d
    ARG64_AT 0x28,[imma_sc]
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_matvec_q6_k_q8_1,rsi,128,48,1024
    jmp .done
.q6_f32:
    test r14d,2
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax
    mov [args+0x1c],ecx
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax
    mov [args+0x24],r14d
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    mov dword [grid_z],1
    cmp dword [rbx+tensor.n],256
    jb .q6_1w
    mov edi,k_gemv_q6k_b4
    cmp qword [batch],4
    je .q6_bn_go
    mov edi,k_gemv_q6k_b2
    cmp qword [batch],2
    jne .q6_1w
.q6_bn_go:
    mov dword [grid_y],1
    OP_EX edi,rsi,128,64,1024
    jmp .done
.q6_1w:
    mov eax,[batch]
    mov [grid_y],eax
    OP_EX k_gemv_q6k_1w,rsi,128,48,1024
    jmp .done

.try_f32:
    ; Use Tensor Core HMMA.16816.F32.F16 when batch >= 16, M % 64 == 0, K % 32 == 0!
    cmp qword [batch],16
    jb .try_f32_gemv
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .try_f32_gemv
    test ecx,31
    jnz .try_f32_gemv
    mov [args+0x00],r13             ; Y_va
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_f32_hmma_sm86
    call launch_ex
    jmp .done

.try_f32_gemv:
    test ecx,31
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax
    mov [args+0x1c],ecx
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[rbx+tensor.n]
    OP_EX k_gemv_f32_4w,rsi,128,48,1024
    jmp .done

.try_bf16:
    cmp qword [batch],2
    jb .fallback
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .fallback
    test ecx,31
    jnz .fallback
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,15
    jnz .fallback
    mov [args+0x00],r13             ; Y_va
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_bf16_hmma_sm86
    call launch_ex
    jmp .done

.fallback:
    ; Legacy 32-thread fallback (handles F16/F32 with flags cleanly)
    mov r10,r13
    test r14d,r14d
    jz .fb_run
    mov r10,[sdn]                   ; temp output before scale/add
.fb_run:
    push r10
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    GEMV rbx,r12,r10
    pop r10
    test r14d,2
    jz .fb_add
    mov eax,[rbx+tensor.n]
    mov [temp],rax
    push r10
    VECTOR k_shared_gate,r10,r15,r10,[temp],1
    pop r10
.fb_add:
    test r14d,1
    jz .done
    mov ecx,[rbx+tensor.n]
    imul rcx,[batch]
    mov rdi,r13
    mov rsi,r10
    mov rdx,r13
    call emit_vec_add
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Compute RoPE cos/sin table in cached host RAM, then burst-stream to WC VRAM [rope_va].
compute_rope_angles:
    push rbx
    xor ebx,ebx
    mov rdi,rope_host
.angle_token:
    mov rax,[position]
    add rax,rbx
    cvtsi2ss xmm0,rax
    xor ecx,ecx
    mov rdx,[rope_dim]
    shr rdx,1
.angle_pair:
    movss xmm1,[rope_freq+rcx*4]
    mulss xmm1,xmm0
    movss [temp],xmm1
    fld dword [temp]
    fsincos
    fstp dword [rdi+rcx*4]
    lea r8,[rdi+rdx*4]
    fstp dword [r8+rcx*4]
    inc rcx
    cmp rcx,rdx
    jb .angle_pair
    lea rdi,[rdi+rdx*8]
    inc rbx
    cmp rbx,[batch]
    jb .angle_token
    mov rdx,rdi
    mov rsi,rope_host
    sub rdx,rsi
    mov rdi,[rope_va]
    call stream_to_gpu
    pop rbx
    ret

; Seq-mode rope angles: per-row absolute position from seqtab_cpu.
compute_rope_angles_seq:
    push rbx
    xor ebx,ebx
    mov rdi,rope_host
.anst_token:
    lea r8,[seqtab_cpu]
    mov eax,ebx
    shl rax,4
    add rax,r8
    mov eax,[rax+4]
    cvtsi2ss xmm0,rax
    xor ecx,ecx
    mov rdx,[rope_dim]
    shr rdx,1
.anst_pair:
    movss xmm1,[rope_freq+rcx*4]
    mulss xmm1,xmm0
    movss [temp],xmm1
    fld dword [temp]
    fsincos
    fstp dword [rdi+rcx*4]
    lea r8,[rdi+rdx*4]
    fstp dword [r8+rcx*4]
    inc rcx
    cmp rcx,rdx
    jb .anst_pair
    lea rdi,[rdi+rdx*8]
    inc rbx
    cmp rbx,[batch]
    jb .anst_token
    mov rdx,rdi
    mov rsi,rope_host
    sub rdx,rsi
    mov rdi,[rope_va]
    call stream_to_gpu
    pop rbx
    ret

; Emit token embedding lookup (RDI = ids_va, uses [batch], writes [sx]).
emit_embed:
    push r15
    mov r15,rdi
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rdx,[embed]
    cmp dword [rdx+tensor.type],8
    jne .emb_legacy
    test dword [dim],255
    jnz .emb_legacy
    mov rax,[rdx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov rax,[sx]
    mov [args+0x08],rax
    mov [args+0x10],r15
    mov eax,[dim]
    mov [args+0x18],eax
    mov rax,[rdx+tensor.row]
    mov [args+0x1c],eax
    mov rsi,[dim]
    shr rsi,8
    OP_EX k_embed_q8_fast,rsi,256,32,1024
    pop r15
    ret
.emb_legacy:
    mov rax,[rdx+tensor.offset]
    add rax,[weights]
    mov [args],rax
    ARG 2,[sx]
    ARG 3,r15
    ARG 4,[dim]
    ARG 5,[rdx+tensor.row]
    mov eax,[rdx+tensor.type]
    mov edi,[embed_types+rax*8]
    test edi,edi
    jz bad_shape
    mov esi,1
    call launch
    pop r15
    ret

; ============================================================================
; Emit the complete trunk forward pass QMDs for current [batch] and
; RDI = ids_va (state_va for persistent decode, token_ids_va for dynamic).
; ============================================================================
emit_forward_layers:
    push rbx
    push r12
    push r13
    push r14
    push r15
    cld
    push rdi
    lea rdi,[args]
    xor eax,eax
    mov ecx,32
    rep stosq
    pop rdi
    call emit_embed
    call .ef_dump_sx
    cmp byte [is_granite],0
    je .no_img
    cmp byte [g_img_inject],0
    je .no_img
    cmp qword [seq_mode],0
    jne .no_img
    ; round27: inject only overlap of [imgpos,imgpos+256) with this chunk
    ; (sx rows are chunk-local; absolute-pos writes corrupt chunks >=1)
    mov qword [img_inj_cnt],0
    mov rax,[g_img_pos]
    mov rcx,[position]
    cmp rax,rcx
    jae .inj_lo
    mov rax,rcx
.inj_lo:
    mov rdx,[g_img_pos]
    add rdx,256
    mov rcx,[position]
    add rcx,[batch]
    cmp rdx,rcx
    jbe .inj_hi
    mov rdx,rcx
.inj_hi:
    cmp rax,rdx
    jae .no_img
    mov [img_inj_lo],rax
    sub rdx,rax
    mov [img_inj_cnt],rdx
    mov rax,[img_inj_lo]
    sub rax,[position]
    shl rax,13
    add rax,[sx]
    mov [img_inj_dst],rax
    mov rax,[img_inj_lo]
    sub rax,[g_img_pos]
    shl rax,13
    mov [img_inj_srcoff],rax
    call flush_graph
    mov rdi,[img_inj_dst]
    mov rax,[img_inj_srcoff]
    add rax,[vis_imgfeat]
    mov rsi,rax
    mov rdx,[img_inj_cnt]
    shl rdx,13
    call gpu_dma_copy
    sfence
.no_img:
    cmp byte [is_qwen4],0
    je .emb_q35
    ARG64_AT 0x00,[sx]
    ARG64_AT 0x08,[sR]
    ARG32_AT 0x10,[dim]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,255
    shr rsi,8
    OP_EX k_hc_broadcast,rsi,256,32,1024
.emb_q35:

    ; 2. Layer loop
    mov dword [cur_gdn_idx],0
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.layer:
    call emit_one_layer
    cmp r12d,3
    jae .no_ds
    cmp byte [is_granite],0
    je .no_ds
    cmp byte [g_img_inject],0
    je .no_ds
    cmp qword [img_inj_cnt],0
    je .no_ds
    mov rax,[img_inj_dst]
    mov [args+0x00],rax
    mov [args+0x10],rax
    lea rcx,[vis_dsout0]
    mov rax,[rcx+r12*8]
    add rax,[img_inj_srcoff]
    mov [args+0x08],rax
    mov dword [args+0x18],2048
    mov dword [args+0x1c],2048
    mov dword [args+0x20],2048
    mov dword [args+0x24],2048
    mov dword [args+0x28],2048
    mov dword [args+0x2c],2048
    mov dword [args+0x30],2048
    mov rax,[img_inj_cnt]
    mov [grid_y],eax
    mov dword [grid_z],1
    OP_EX k_vit_add,1,32,48,1024
.no_ds:
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .layer

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.ef_dump_sx:
    cmp qword [ctx_active],99
    jne .ef_ret
    cmp qword [batch],2
    jb .ef_ret
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    call flush_graph
    mov rdi,[stage]
    mov rsi,[sx]
    mov rdx,64
    call gpu_dma_copy
    sfence
    lea rdi,[k_gh_hd]
    call sys_write_str
    mov rsi,[stage]
    mov eax,[rsi]
    call eng_hex32
    mov eax,[rsi+4]
    call eng_hex32
    mov eax,[rsi+8]
    call eng_hex32
    mov eax,[rsi+12]
    call eng_hex32
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.ef_ret:
    ret


; Emit one transformer/GDN layer (R12=layer_idx, R13=&layers[l], R14=&state_ptrs[l*2]).
emit_one_layer:
    push rbx
    push r12
    push r13
    push r14
    push r15
    cmp byte [is_qwen4],0
    je .q35_attn_norm
    cmp r12,1
    jne .q4_no_ple
    call emit_ple_block
.q4_no_ple:
    mov rdi,[sR]
    mov rsi,[r13+HC_AN]
    mov rdx,[r13+HC_AD]
    mov rcx,[r13+HC_AU]
    mov r8,[r13+HC_AI]
    mov r9,[sx_norm]
    call emit_hc_read
    jmp .attn_norm_done
.q35_attn_norm:
    ; Attention RMSNorm: sx -> sx_norm
    mov rdi,[sx]
    mov rsi,[r13+AN]
    mov rdx,[sx_norm]
    mov rcx,[batch]
    call emit_rmsnorm
    cmp r12d,0
    jne .an_no_dump
    cmp qword [ctx_active],99
    jne .an_no_dump
    cmp qword [batch],2
    jb .an_no_dump
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    call flush_graph
    mov rdi,[stage]
    mov rsi,[sx_norm]
    mov rdx,64
    call gpu_dma_copy
    sfence
    lea rdi,[k_gh_hd]
    call sys_write_str
    mov rsi,[stage]
    mov eax,[rsi]
    call eng_hex32
    mov eax,[rsi+4]
    call eng_hex32
    mov eax,[rsi+8]
    call eng_hex32
    mov eax,[rsi+12]
    call eng_hex32
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.an_no_dump:
    cmp r12d,2
    jne .sda_skip
    cmp qword [ctx_active],99
    jne .sda_skip
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    call flush_graph
    mov rdi,[stage]
    mov rsi,[sx_norm]
    mov rdx,16
    call gpu_dma_copy
    sfence
    mov al,'a'
    call bm_emit_ser
    mov rax,[stage]
    mov eax,[rax]
    call eng_hex32
    mov al,44
    call bm_emit_ser
    mov rax,[stage]
    mov eax,[rax+4]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.sda_skip:
.attn_norm_done:

    cmp qword [r13+QKV],0
    je .attention

    ; --- Gated DeltaNet Layer ---
    ; Try 4-projection fused Q8_0 multi-GEMV when batch == 1!
    cmp qword [batch],1
    jne .dn_sep_proj
    test dword [dim],255
    jnz .dn_sep_proj
    mov rax,[r13+QKV]
    cmp dword [rax+tensor.type],8
    jne .dn_sep_proj
    mov rbx,[r13+Z]
    cmp dword [rbx+tensor.type],8
    jne .dn_sep_proj
    mov rcx,[r13+ALPHA]
    cmp dword [rcx+tensor.type],8
    jne .dn_sep_proj
    mov rdx,[r13+BETA]
    cmp dword [rdx+tensor.type],8
    jne .dn_sep_proj

    call quant_multi_input
    ; Fused QKV + Z + ALPHA + BETA in ONE QMD!
    Q8_DECODE_WEIGHT r9,rax
    mov [args+0x00],r9              ; w0 = QKV
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sqkv]
    mov [args+0x10],r9              ; y0 = sqkv
    mov r9d,[convwidth]
    mov [args+0x18],r9d             ; M0
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov dword [args+0x24],4         ; flags = multi_proj!
    mov qword [args+0x28],0
    Q8_DECODE_WEIGHT r10,rbx
    mov [args+0x30],r10             ; w1 = Z
    mov r10,[sz]
    mov [args+0x38],r10             ; y1 = sz
    add r9d,[valuewidth]
    mov [args+0x40],r9d             ; M01
    Q8_DECODE_WEIGHT r10,rcx
    mov [args+0x48],r10             ; w2 = ALPHA
    mov r10,[sa]
    mov [args+0x50],r10             ; y2 = sa
    add r9d,[hvalue]
    mov [args+0x58],r9d             ; M012
    Q8_DECODE_WEIGHT r10,rdx
    mov [args+0x60],r10             ; w3 = BETA
    mov r10,[sb]
    mov [args+0x68],r10             ; y3 = sb
    add r9d,[hvalue]
    mov [args+0x44],r9d             ; total_M
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea esi,[r9d+3]
    shr esi,2
    mov edi,k_gemv_q8_1w
    mov eax,k_gemv_q8_planar
    mov edx,k_gemv_q8_dp4a
    test dword [dim],1023
    cmovz eax,edx
    cmp byte [use_imma],0
    cmovne edi,eax
    OP_EX edi,rsi,128,64,1024
    jmp .dn_conv

.dn_sep_proj:
    mov rdi,[r13+QKV]
    mov rsi,[sx_norm]
    mov rdx,[sqkv]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+Z]
    mov rsi,[sx_norm]
    mov rdx,[sz]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+ALPHA]
    mov rsi,[sx_norm]
    mov rdx,[sa]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+BETA]
    mov rsi,[sx_norm]
    mov rdx,[sb]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

.dn_conv:
    cmp byte [mtp_verify_snap],0
    je .dn_conv_normal
    call qwen4_emit_gdn_snap
    jmp .dn_after_delta
.dn_conv_normal:
    ; Fused Conv4 + SiLU + Q/K head L2-norm -> sq, sk, sv!
    ARG64_AT 0x00,[sqkv]
    WEIGHT_VA 0x08,[r13+CONV]
    ARG64_AT 0x10,[r14]             ; conv_state
    ARG64_AT 0x18,[sq]
    ARG64_AT 0x20,[sk]
    ARG64_AT 0x28,[sv]
    ARG32_AT 0x30,[convwidth]
    ARG32_AT 0x34,[keywidth]
    ARG32_AT 0x38,[valuewidth]
    ARG32_AT 0x3c,[hkey]
    ARG32_AT 0x40,[batch]
    ARG32_AT 0x44,[epsilon]
    mov eax,[batch]
    add eax,15
    shr eax,4
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[convwidth]
    shr rsi,7
    OP_EX k_conv4_l2_fused,rsi,128,48,1024

    ; Turbo DeltaNet recurrence:
    ; For prefill (batch >= 16, valuewidth % 16 == 0, hvalue pow2):
    ;   precompute the gates once and update eight state columns per warp.
    cmp qword [batch],16
    jb .dn_delta_fast
    test dword [valuewidth],31
    jnz .dn_delta_fast
    mov rax,[hvalue]
    lea rcx,[rax-1]
    test rax,rcx
    jnz .dn_delta_fast

    ARG64_AT 0x00,[sa]
    ARG64_AT 0x08,[sb]
    WEIGHT_VA 0x10,[r13+ACOEF]
    WEIGHT_VA 0x18,[r13+DT]
    mov rax,[batch]
    imul rax,[hvalue]
    mov [args+0x20],eax             ; total_elems = batch * hvalue
    mov rcx,[hvalue]
    dec rcx
    mov [args+0x24],ecx             ; hv_mask = hvalue - 1
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea rsi,[rax+127]
    shr rsi,7
    OP_EX k_delta_gates_precompute,rsi,128,32,1024

    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[sa]
    ARG64_AT 0x20,[sb]
    ARG64_AT 0x28,[r14+8]           ; ssm_state
    ARG64_AT 0x30,[sout]
    ARG32_AT 0x38,[hkey]
    ARG32_AT 0x3c,[hvalue]
    ARG32_AT 0x40,[valuewidth]
    ARG32_AT 0x44,[batch]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[valuewidth]
    shr rsi,5
    OP_EX k_delta128_prefill,rsi,128,128,1024
    jmp .dn_after_delta

.dn_delta_fast:
    ; Turbo 4-warp/CTA LDG.E.128 DeltaNet recurrence (decode & fallback!)
    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[sa]
    ARG64_AT 0x20,[sb]
    WEIGHT_VA 0x28,[r13+ACOEF]
    WEIGHT_VA 0x30,[r13+DT]
    ARG64_AT 0x38,[r14+8]           ; ssm_state
    ARG64_AT 0x40,[sout]
    ARG32_AT 0x48,[hkey]
    ARG32_AT 0x4c,[hvalue]
    ARG32_AT 0x50,[valuewidth]      ; contiguous sv stride!
    ARG32_AT 0x54,[batch]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[valuewidth]
    shr rsi,2
    OP_EX k_delta128_fast,rsi,128,48,1024

    cmp r12d,2
    jne .sdb_skip
    cmp qword [ctx_active],99
    jne .sdb_skip
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    call flush_graph
    mov rdi,[stage]
    mov rsi,[sout]
    mov rdx,16
    call gpu_dma_copy
    sfence
    mov al,'b'
    call bm_emit_ser
    mov rax,[stage]
    mov eax,[rax]
    call eng_hex32
    mov al,44
    call bm_emit_ser
    mov rax,[stage]
    mov eax,[rax+4]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.sdb_skip:
.dn_after_delta:

    ; Fused ssm_norm + SiLU(sz) gate -> snorm
    ARG64_AT 0x00,[sout]
    WEIGHT_VA 0x08,[r13+SN]
    ARG64_AT 0x10,[sz]
    ARG64_AT 0x18,[snorm]
    ARG32_AT 0x20,[valuewidth]
    ARG32_AT 0x24,[epsilon]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov edi,k_rmsnorm_swiglu_heads
    mov eax,k_rmsnorm_sigmoid_heads
    cmp byte [is_qwen4],0
    cmovne edi,eax
    OP_EX edi,[hvalue],128,32,1024

    ; ssm_out + fused residual add directly into sx (or HC write for Qwen4)!
    mov rdi,[r13+SO]
    mov rsi,[snorm]
    mov rdx,[sx]
    mov ecx,1                       ; flags = add_res
    cmp byte [is_qwen4],0
    je .dn_so_go
    xor ecx,ecx                     ; Qwen4: write clean block_out to sx
.dn_so_go:
    xor r8d,r8d
    xor r9d,r9d                     ; 1-warp/row (zero BAR.SYNC, 512 CTAs)
    call emit_fast_gemv
    cmp byte [is_qwen4],0
    je .ffn
    mov rdi,[sR]
    mov rsi,[sx]
    mov rdx,[s_hc_inj]
    call emit_hc_write
    jmp .ffn

.attention:
    ; --- Full Gated Attention Layer ---
    ; Try 3-projection fused Q8_0 multi-GEMV when batch == 1!
    cmp qword [batch],1
    jne .fa_sep_proj
    test dword [dim],255
    jnz .fa_sep_proj
    mov rax,[r13+WQ]
    cmp dword [rax+tensor.type],8
    jne .fa_sep_proj
    mov rbx,[r13+WK]
    cmp dword [rbx+tensor.type],8
    jne .fa_sep_proj
    mov rcx,[r13+WV]
    cmp dword [rcx+tensor.type],8
    jne .fa_sep_proj

    call quant_multi_input
    Q8_DECODE_WEIGHT r9,rax
    mov [args+0x00],r9              ; w0 = WQ
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sqkv]
    mov [args+0x10],r9              ; y0 = sqkv
    mov r9d,[qwidth]
    add r9d,r9d                     ; 2 * qwidth
    mov [args+0x18],r9d             ; M0
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov dword [args+0x24],4         ; flags = multi_proj!
    mov qword [args+0x28],0
    Q8_DECODE_WEIGHT r10,rbx
    mov [args+0x30],r10             ; w1 = WK
    mov r10,[sk]
    mov [args+0x38],r10             ; y1 = sk
    add r9d,[kvwidth]
    mov [args+0x40],r9d             ; M01
    Q8_DECODE_WEIGHT r10,rcx
    mov [args+0x48],r10             ; w2 = WV
    mov r10,[sv]
    mov [args+0x50],r10             ; y2 = sv
    add r9d,[kvwidth]
    mov [args+0x58],r9d             ; M012
    mov [args+0x44],r9d             ; total_M == M012 (3 matrices!)
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea esi,[r9d+3]
    shr esi,2
    mov edi,k_gemv_q8_1w
    mov eax,k_gemv_q8_planar
    mov edx,k_gemv_q8_dp4a
    test dword [dim],1023
    cmovz eax,edx
    cmp byte [use_imma],0
    cmovne edi,eax
    OP_EX edi,rsi,128,64,1024
    jmp .fa_qk_rope

.fa_sep_proj:
    mov rdi,[r13+WQ]
    mov rsi,[sx_norm]
    mov rdx,[sqkv]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+WK]
    mov rsi,[sx_norm]
    mov rdx,[sk]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+WV]
    mov rsi,[sx_norm]
    mov rdx,[sv]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

.fa_qk_rope:
    ARG64_AT 0x00,[sqkv]
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[sq]
    ARG64_AT 0x20,[r14]             ; k_cache
    ARG64_AT 0x28,[r14+8]           ; v_cache
    cmp qword [r13+QN],0
    je .fa_qk_noqn
    WEIGHT_VA 0x30,[r13+QN]
    WEIGHT_VA 0x38,[r13+KN]
.fa_qk_noqn:
    ARG64_AT 0x40,[rope_va]
    ARG64_AT 0x48,[state_va]
    ARG32_AT 0x50,[nhead]
    ARG32_AT 0x54,[nkv]
    ARG32_AT 0x58,[hdim]
    ARG32_AT 0x5c,[rope_dim]
    ARG32_AT 0x60,[epsilon]
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [hdim]
    divss xmm0,xmm1
    movss [args+0x64],xmm0
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[nkv]
    add rsi,rsi
    add rsi,[nhead]
    mov edi,k_qk_norm_rope_kv
    mov eax,k_qk_norm_rope_kv_half
    cmp qword [r13+QN],0
    jne .fa_qk_norm_sel
    mov edi,k_qk_rope_kv
    mov eax,k_qk_rope_kv_half
.fa_qk_norm_sel:
    cmp byte [kv_half],0
    cmovne edi,eax
    cmp qword [seq_mode],0
    je .fa_qk_seqskip
    ARG64_AT 0x68,[seqtab_va]
    cmp qword [r13+QN],0
    jne .fa_qk_normseq
    mov edi,k_qk_rope_kv_seq
    mov eax,k_qk_rope_kv_half_seq
    jmp .fa_qk_seqsel
.fa_qk_normseq:
    mov edi,k_qk_norm_rope_kv_seq
    mov eax,k_qk_norm_rope_kv_half_seq
.fa_qk_seqsel:
    cmp byte [kv_half],0
    cmovne edi,eax
.fa_qk_seqskip:
    OP_EX edi,rsi,128,40,1024

    ; 4-Warp FlashDecoding (decode) OR 4-Query Shared-KV Prefill (batch >= 16, hdim == 256)
    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[r14]             ; k_cache
    ARG64_AT 0x10,[r14+8]           ; v_cache
    ARG64_AT 0x18,[sqkv]            ; interleaved gate
    ARG64_AT 0x20,[snorm]
    ARG64_AT 0x28,[state_va]
    ARG32_AT 0x30,[nhead]
    ARG32_AT 0x34,[nkv]
    ARG32_AT 0x38,[gqa_shift]
    cvtsi2ss xmm0,qword [hdim]
    sqrtss xmm0,xmm0
    movss xmm1,[one]
    divss xmm1,xmm0
    movss [args+0x3c],xmm1
    cmp qword [hdim],256
    jne .fa_attn_dec
    cmp qword [batch],16
    jb .fa_attn_dec
    ARG32_AT 0x40,[batch]
    mov eax,[batch]
    add eax,15
    shr eax,4
    mov [grid_y],eax                ; ceil(B / 16)
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],12288
    mov rsi,[nhead]
    cmp byte [kv_half],0
    je .fa_simt
    mov eax,[position]
    or eax,[batch]
    test eax,15
    jnz .fa_simt
    ARG32_AT 0x44,[qwidth]
    ARG32_AT 0x48,[kvwidth]
    ARG32_AT 0x4c,[position]
    mov dword [grid_z],4
    mov dword [k_block_x],32
    mov dword [k_regs],224
    mov dword [k_shmem],2048
    mov edi,k_flash256_half
    call launch_ex
    jmp .fa_wo
.fa_simt:
    mov edi,k_attn_gate_256_prefill
    mov eax,k_attn_gate_256_prefill_half
    cmp byte [kv_half],0
    cmovne edi,eax
    call launch_ex
    jmp .fa_wo

.fa_attn_dec:
    cmp qword [batch],4
    ja .fa_vector
    cmp qword [position],512
    jb .fa_vector
    cmp qword [hdim],256
    jne .fa_vector
    cmp byte [kv_half],0
    je .fa_vector
    ; The V projection is already cached. Reuse its CHUNK-row arena for stripes.
    ; For batch=1..4: 4 * 16 * 32 * 1056 = 2.16 MiB <= sv (8 MiB at CHUNK=512).
    ARG64_AT 0x40,[sv]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],8
    OP_EX k_attn_gate_256_stripes,[nhead],128,56,1024
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    OP_EX k_attn_merge_stripes,[nhead],256,40,1024
    jmp .fa_wo
.fa_vector:
    cmp byte [is_granite],0
    je .fa_vector_gated
    ; Plain attention (no gate tensor): k_attn128/256 args = q,k,v,y,Hq,Hkv,shift,start_pos,scale
    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[r14]
    ARG64_AT 0x10,[r14+8]
    ARG64_AT 0x18,[snorm]
    ARG64_AT 0x20,[state_va]
    ARG32_AT 0x28,[nhead]
    ARG32_AT 0x30,[nkv]
    mov eax,[nhead]
    xor edx,edx
    div dword [nkv]
    mov [temp],rax
    ARG32_AT 0x38,[temp]
    cvtsi2ss xmm0,qword [hdim]
    sqrtss xmm0,xmm0
    movss xmm1,[one]
    divss xmm1,xmm0
    movss [args+0x40],xmm1
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov edi,k_attn128
    cmp qword [hdim],128
    je .fa_plain_launch
    mov edi,k_attn256
    jmp .fa_plain_maybe_seq
.fa_plain_launch:
    cmp qword [seq_mode],0
    je .fa_plain_go
    ; seq mode: launch prod k_attn128 once per seq row (grid_y=1,
    ; per-seq K/V bases + off, per-seq state block with start_pos)
    mov qword [db2_iter],0
.fa_seq_loop:
    mov rcx,[db2_iter]
    mov rax,[sq]
    mov rdx,[qwidth]
    imul rdx,rcx
    shl rdx,2
    add rax,rdx
    mov [args+0x00],rax
    mov rdx,[max_seq]
    imul rdx,[nkv]
    imul rdx,[hdim]
    shl rdx,2
    imul rdx,rcx
    mov rax,[r14]
    add rax,rdx
    mov [args+0x08],rax
    mov rax,[r14+8]
    add rax,rdx
    mov [args+0x10],rax
    mov rax,[snorm]
    mov rdx,[qwidth]
    imul rdx,rcx
    shl rdx,2
    add rax,rdx
    mov [args+0x18],rax
    mov rax,[seq_state_va]
    mov rdx,rcx
    shl rdx,5
    add rax,rdx
    mov [args+0x20],rax
    mov edi,k_attn128
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],64
    mov dword [k_shmem],0x1400
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov rsi,[nhead]
    call launch_ex
    inc qword [db2_iter]
    cmp qword [db2_iter],2
    jb .fa_seq_loop
    jmp .fa_wo
.fa_plain_maybe_seq:
    cmp qword [seq_mode],0
    je .fa_plain_go
    mov edi,k_attn256_seq
    ARG64_AT 0x48,[seqtab_va]
.fa_plain_go:
    mov dword [k_block_x],128
    mov dword [k_regs],64
    mov dword [k_shmem],0x1400
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov rsi,[nhead]
    call launch_ex
    jmp .fa_wo
.fa_vector_gated:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov edi,k_attn_gate_128
    mov eax,k_attn_gate_128_half
    cmp qword [hdim],128
    je .fa_launch_attn
    mov edi,k_attn_gate_256
    mov eax,k_attn_gate_256_half
.fa_launch_attn:
    cmp byte [kv_half],0
    cmovne edi,eax
    mov dword [k_block_x],128
    mov dword [k_regs],64
    mov dword [k_shmem],0x1400
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov rsi,[nhead]
    call launch_ex

.fa_wo:
    ; WO + fused residual add directly into sx (or HC write for Qwen4)!
    mov rdi,[r13+WO]
    mov rsi,[snorm]
    mov rdx,[sx]
    mov ecx,1                       ; flags = add_res
    cmp byte [is_qwen4],0
    je .fa_wo_go
    xor ecx,ecx
.fa_wo_go:
    xor r8d,r8d
    xor r9d,r9d                     ; 1-warp/row (zero BAR.SYNC)
    call emit_fast_gemv
    cmp byte [is_qwen4],0
    je .ffn
    mov rdi,[sR]
    mov rsi,[sx]
    mov rdx,[s_hc_inj]
    call emit_hc_write

    cmp r12d,2
    jne .sdc_skip
    cmp qword [ctx_active],99
    jne .sdc_skip
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    call flush_graph
    mov rdi,[stage]
    mov rsi,[sx]
    mov rdx,16
    call gpu_dma_copy
    sfence
    mov al,'c'
    call bm_emit_ser
    mov rax,[stage]
    mov eax,[rax]
    call eng_hex32
    mov al,44
    call bm_emit_ser
    mov rax,[stage]
    mov eax,[rax+4]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.sdc_skip:
.ffn:
    cmp byte [is_qwen4],0
    je .q35_ffn_norm
    mov rdi,[sR]
    mov rsi,[r13+HC_FN]
    mov rdx,[r13+HC_FD]
    mov rcx,[r13+HC_FU]
    mov r8,[r13+HC_FI]
    mov r9,[sx_norm]
    call emit_hc_read
    jmp .ffn_norm_done
.q35_ffn_norm:
    ; Post-attention RMSNorm: sx -> sx_norm
    mov rdi,[sx]
    mov rsi,[r13+PN]
    mov rdx,[sx_norm]
    mov rcx,[batch]
    call emit_rmsnorm
.ffn_norm_done:

    cmp qword [experts],0
    jne .moe

    ; --- Dense FFN (e.g. Qwen3.5-0.8B-Q8_0) ---
    cmp qword [batch],16
    jae .dense_sep                  ; Use HMMA Tensor Core GEMM for prefill!
    mov rax,[r13+DG]
    mov rbx,[r13+DU]
    cmp dword [rax+tensor.type],8
    jne .dense_sep
    cmp dword [rbx+tensor.type],8
    jne .dense_sep
    test dword [dim],255
    jnz .dense_sep
    ; Fused Q8_0 Gate+Up+SwiGLU reading sx_norm ONCE!
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_gate
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sup]
    mov [args+0x10],r9              ; y
    mov r9d,[ffwidth]
    mov [args+0x18],r9d             ; M
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov r10,[rbx+tensor.offset]
    add r10,r8
    mov [args+0x28],r10             ; w_up
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[ffwidth]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q8_swiglu_1w,rsi,128,64,1024
    jmp .dense_down

.dense_sep:
    mov rdi,[r13+DG]
    mov rsi,[sx_norm]
    mov rdx,[sgate]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+DU]
    mov rsi,[sx_norm]
    mov rdx,[sup]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rax,[ffwidth]
    mov [temp],rax
    mov eax,[batch]
    mov [grid_y],eax
    VECTOR k_swiglu,[sup],[sgate],[sup],[temp],[temp]

.dense_down:
    ; Down + fused residual add directly into sx!
    mov rdi,[r13+DDW]
    mov rsi,[sup]
    mov rdx,[sx]
    mov ecx,1                       ; flags = add_res
    xor r8d,r8d
    xor r9d,r9d                     ; 1-warp/row (zero BAR.SYNC)
    call emit_fast_gemv
    jmp .next_layer

.moe:
    ; --- Sparse MoE FFN (e.g. Qwen3.5-35B-A3B & test_model.py) ---
    ; 1. Fused Router (256 rows) + Shared-Expert Gate (1 row) in ONE QMD for decode;
    ;    for prefill (batch >= 16), dispatch HMMA F32 GEMM for ROUTER!
    cmp qword [batch],16
    jae .moe_sep_router
    mov rax,[r13+ROUTER]
    mov rbx,[r13+SROUTER]
    cmp dword [rax+tensor.type],0
    jne .moe_sep_router
    cmp dword [rbx+tensor.type],0
    jne .moe_sep_router
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w0 = ROUTER
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sroute]
    mov [args+0x10],r9              ; y0 = sroute
    mov r9d,[experts]
    mov [args+0x18],r9d             ; M0
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov r10,[rbx+tensor.offset]
    add r10,r8
    mov [args+0x28],r10             ; w1 = SROUTER
    mov r10,[ssroute]
    mov [args+0x30],r10             ; y1 = ssroute
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[experts]
    inc rsi
    cmp qword [dim],2048
    jne .router_gemv
    cmp qword [batch],1
    jne .router_gemv
    OP_EX k_router_gemv2048,rsi,256,40,1024
    jmp .moe_topk
.router_gemv:
    OP_EX k_gemv_f32_4w,rsi,128,48,1024
    jmp .moe_topk

.moe_sep_router:
    mov rdi,[r13+ROUTER]
    mov rsi,[sx_norm]
    mov rdx,[sroute]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+SROUTER]
    mov rsi,[sx_norm]
    mov rdx,[ssroute]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

.moe_topk:
    mov dword [route_deferred],0
    cmp qword [experts],256
    ja .moe_topk_legacy
    cmp qword [topk],32
    ja .moe_topk_legacy
    ARG64_AT 0x00,[sroute]
    ARG64_AT 0x08,[sids]
    ARG64_AT 0x10,[sprob]
    ARG32_AT 0x18,[experts]
    ARG32_AT 0x1c,[topk]
    ARG32_AT 0x20,[expert_scale]
    mov dword [grid_y],1
    mov dword [grid_z],1
    cmp qword [batch],1
    jne .router_general
    cmp qword [experts],256
    jne .router_general
    cmp qword [topk],8
    jne .router_general
    cmp byte [use_imma],0
    je .router_general
    cmp dword [dim],1024
    jb .router_general
    test dword [dim],255
    jnz .router_general
    mov rax,[r13+EG]
    cmp dword [rax+tensor.type],12
    jne .router_general
    mov rax,[r13+EU]
    cmp dword [rax+tensor.type],12
    jne .router_general
    mov dword [route_deferred],1
    OP_EX k_router_rank256,32,256,40,1024
    jmp .moe_gu
.router_general:
    OP_EX k_moe_router_topk_256,[batch],256,32,1024
    jmp .moe_gu
.moe_topk_legacy:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    ARG 0,[sroute]
    ARG 1,[sids]
    ARG 2,[sprob]
    ARG 3,[experts]
    ARG 4,[topk]
    ARG 5,[expert_scale]
    OP k_moe_router_topk_sm86,1
.moe_gu:
    ; Check if Grouped MoE Tensor Core HMMA Prefill applies!
    ; Conditions: batch >= 16, experts <= 256, topk in [1..32],
    ;             EG & EU are Q4_K (12) or IQ4_XS (23), ED is Q5_K (13) or Q4_K (12),
    ;             ffwidth % 256 == 0, dim % 256 == 0.
    cmp qword [batch],16
    jb .moe_decode_gu
    cmp qword [experts],256
    ja .moe_decode_gu
    cmp qword [topk],1
    jb .moe_decode_gu
    cmp qword [topk],32
    ja .moe_decode_gu
    test dword [ffwidth],255
    jnz .moe_decode_gu
    test dword [dim],255
    jnz .moe_decode_gu
    mov rax,[r13+EG]
    mov rbx,[r13+EU]
    mov rcx,[r13+ED]
    mov edx,[rax+tensor.type]
    cmp edx,[rbx+tensor.type]
    jne .moe_decode_gu
    cmp edx,12
    je .moe_hmma_gu_ok
    cmp edx,13
    je .moe_hmma_gu_ok
    cmp edx,23
    jne .moe_decode_gu
.moe_hmma_gu_ok:
    cmp dword [rcx+tensor.type],13
    je .moe_hmma_down_ok
    cmp dword [rcx+tensor.type],12
    jne .moe_decode_gu
.moe_hmma_down_ok:

    ; === MILESTONE B2: Parallel 64-CTA VOTE+POPC Bucketing + Grouped MoE HMMA Prefill ===
    ; 2a-1. Parallel 1-warp/expert histogram -> s_exp_cnt
    mov rbx,[batch]
    imul rbx,[topk]                 ; rbx = total_slots (preserved across OP_EX!)
    ARG64_AT 0x00,[sids]
    ARG64_AT 0x08,[s_exp_cnt]
    mov [args+0x10],ebx             ; total_slots
    ARG32_AT 0x14,[experts]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[experts]
    add rsi,3
    shr rsi,2                       ; ceil(experts / 4) CTAs (64 on 35B!)
    OP_EX k_moe_bucket_p1_cnt,rsi,128,32,1024

    ; 2a-2. 256-thread ping-pong Kogge-Stone exclusive prefix sum -> s_exp_off
    ARG64_AT 0x00,[s_exp_cnt]
    ARG64_AT 0x08,[s_exp_off]
    ARG32_AT 0x10,[experts]
    OP_EX k_moe_bucket_p2_scan,1,256,32,2048

    ; 2a-3. Parallel 1-warp/expert deterministic VOTE+POPC scatter
    ARG64_AT 0x00,[sids]
    ARG64_AT 0x08,[sprob]
    ARG64_AT 0x10,[s_exp_cnt]
    ARG64_AT 0x18,[s_exp_off]
    ARG64_AT 0x20,[s_sorted_tok]
    ARG64_AT 0x28,[s_sorted_slot]
    ARG64_AT 0x30,[s_sorted_prob]
    mov [args+0x38],ebx             ; total_slots
    ARG32_AT 0x3c,[experts]
    ARG32_AT 0x40,[topk]
    mov rcx,[topk]
    xor eax,eax
    cmp rcx,2
    jb .bk_magic_ok
    mov rax,0x100000000
    lea rax,[rax+rcx-1]
    xor edx,edx
    div rcx
.bk_magic_ok:
    mov [args+0x44],eax             ; topk_magic
    mov rsi,[experts]
    add rsi,3
    shr rsi,2
    OP_EX k_moe_bucket_p3_scatter,rsi,128,48,1024

    ; Grouped Gate and Up share one CTA and a 16 KiB FP32 gate tile.
    mov r8,[weights]
    mov rbx,[r13+EG]
    ARG64_AT 0x00,[sup]
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x08],r9
    ARG64_AT 0x10,[sx_norm]
    WEIGHT_VA 0x18,[r13+EU]
    ARG64_AT 0x20,[s_exp_cnt]
    ARG64_AT 0x28,[s_exp_off]
    ARG64_AT 0x30,[s_sorted_tok]
    ARG32_AT 0x38,[ffwidth]
    ARG32_AT 0x3c,[dim]
    mov r9,[rbx+tensor.row]
    mov [args+0x40],r9d
    mov eax,[batch]
    imul eax,[topk]
    shr eax,6
    add eax,[experts]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],256
    mov dword [k_regs],128
    mov dword [k_shmem],0x8000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],12288
    mov rsi,[ffwidth]
    shr rsi,6
    mov edi,k_moe_grouped_q4k_hmma
    mov eax,k_moe_grouped_q5k_gu_hmma
    cmp dword [rbx+tensor.type],13
    cmove edi,eax
    mov eax,k_moe_grouped_iq4xs_hmma
    cmp dword [rbx+tensor.type],23
    cmove edi,eax
.moe_gu_hmma_go:
    call launch_ex

    ; 2d. Grouped Down Q5_K HMMA + Prob + Scatter -> s_moe_out
    mov r8,[weights]
    mov rcx,[r13+ED]
    ARG64_AT 0x00,[s_moe_out]
    mov r9,[rcx+tensor.offset]
    add r9,r8
    mov [args+0x08],r9
    ARG64_AT 0x10,[sup]
    ARG64_AT 0x18,[s_sorted_slot]
    ARG64_AT 0x20,[s_exp_cnt]
    ARG64_AT 0x28,[s_exp_off]
    ARG64_AT 0x30,[s_sorted_prob]
    ARG32_AT 0x38,[dim]
    ARG32_AT 0x3c,[ffwidth]
    mov r9,[rcx+tensor.row]
    mov [args+0x40],r9d
    mov eax,[batch]
    imul eax,[topk]
    shr eax,6
    add eax,[experts]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],12288
    mov rsi,[dim]
    shr rsi,6
    mov edi,k_moe_grouped_q5k_hmma
    mov eax,k_moe_grouped_q4k_down_hmma
    cmp dword [rcx+tensor.type],12
    cmove edi,eax
    call launch_ex

    ; 2e. Deterministic 128-bit Vectorized Scatter-Add: sx += (or = for Qwen4) sum_r s_moe_out[b*topk+r]
    ARG64_AT 0x00,[sx]
    ARG64_AT 0x08,[s_moe_out]
    ARG32_AT 0x10,[dim]
    ARG32_AT 0x14,[topk]
    movzx eax,byte [is_qwen4]
    mov [args+0x18],eax
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,511
    shr rsi,9
    OP_EX k_moe_scatter_add,rsi,128,32,0x400
    jmp .moe_shared

.moe_decode_gu:
    ; 2. Routed Experts Gate + Up + SwiGLU (parallel grid_y = topk!)
    mov rax,[r13+EG]
    mov rbx,[r13+EU]
    cmp dword [rax+tensor.type],23
    jne .moe_chk_q4k
    cmp dword [rbx+tensor.type],23
    jne .moe_chk_q4k
%ifdef Q4_MOE_WALK
    ; One 8-byte descriptor per route in the idle 4 KiB histogram.
    ; Four routes per CTA. Recover the token index with a logical shift.
    mov rcx,[batch]
    sub rcx,3                      ; leave two-row MTP verification on the scalar path
    cmp rcx,12
    ja .iq4_scalar
    mov rcx,[topk]
    cmp rcx,4
    jb .iq4_scalar
    cmp rcx,16
    ja .iq4_scalar
    lea rdx,[rcx-1]
    test rcx,rdx
    jnz .iq4_scalar
    cmp rcx,[experts]
    ja .iq4_scalar
    cmp qword [experts],256
    ja .iq4_scalar
    mov r8,[dim]
    test r8,r8
    jz .iq4_scalar
    test r8d,255
    jnz .iq4_scalar
    mov r9,[ffwidth]
    test r9,r9
    jz .iq4_scalar
    mov r10,[experts]
    mov r11,r8
    shr r11,8
    imul r11,136
%macro IQ4_SHAPE 1
    cmp [%1+tensor.k],r8d
    jne .iq4_scalar
    cmp [%1+tensor.n],r9d
    jne .iq4_scalar
    cmp [%1+tensor.experts],r10d
    jne .iq4_scalar
    cmp [%1+tensor.row],r11
    jne .iq4_scalar
%endmacro
    IQ4_SHAPE rax
    IQ4_SHAPE rbx
%unmacro IQ4_SHAPE 1

    extern k_q4_moe_group, k_q4_moe_iq4xs_walk
    mov rbx,[batch]
    imul ebx,[topk]
    mov dword [grid_y],1
    mov dword [grid_z],1
    ARG64_AT 0x00,[sids]
    ARG64_AT 0x08,[s_exp_cnt]
    mov [args+0x10],ebx
    mov esi,ebx
    shr esi,2
    OP_EX k_q4_moe_group,rsi,128,32,1024
    ARG64_AT 0x00,[s_exp_cnt]
    mov [args+0x08],ebx
    ARG32_AT 0x0c,[ffwidth]
    WEIGHT_VA 0x10,[r13+EG]
    WEIGHT_VA 0x18,[r13+EU]
    ARG64_AT 0x20,[sx_norm]
    ARG64_AT 0x28,[sup]
    shr ebx,2
    mov [grid_y],ebx
    bsf eax,[topk]
    mov [args+0x30],eax
    ARG32_AT 0x34,[dim]
    mov rax,[r13+EG]
    mov eax,[rax+tensor.row]
    mov [args+0x38],eax
    mov rsi,[ffwidth]
    add rsi,3
    shr rsi,2
    OP_EX k_q4_moe_iq4xs_walk,rsi,128,96,1024
    mov eax,[batch]
    mov [grid_y],eax
    jmp .moe_down
.iq4_scalar:
%endif
    ; Fast 4-warp/CTA IQ4_XS Gate+Up+SwiGLU (reads sx_norm ONCE!)
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_gate
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x08],r9              ; w_up
    mov r9,[rax+tensor.row]
    mov [args+0x30],r9d
    ARG64_AT 0x10,[sx_norm]
    ARG64_AT 0x18,[sup]
    ARG64_AT 0x20,[sids]
    ARG32_AT 0x28,[ffwidth]
    ARG32_AT 0x2c,[dim]
    ARG32_AT 0x34,[topk]
    mov eax,[topk]
    mov [grid_y],eax
    mov eax,[batch]
    mov [grid_z],eax
    mov rsi,[ffwidth]
    add rsi,3
    shr rsi,2
    OP_EX k_moe_gate_up_swiglu_iq4xs,rsi,128,64,1024
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    jmp .moe_down
.moe_chk_q4k:
    cmp dword [rax+tensor.type],12
    jne .moe_legacy_gu
    cmp dword [rbx+tensor.type],12
    jne .moe_legacy_gu
    cmp byte [use_imma],0
    je .gu_float
    cmp qword [batch],1
    jne .gu_float
    cmp dword [dim],1024
    jb .gu_float
    test dword [dim],255
    jnz .gu_float
    mov rdi,[sx_norm]
    mov ecx,[dim]
    call emit_decode_quant
    ARG64_AT 0x00,[sup]
    WEIGHT_VA 0x08,[r13+EG]
    ARG64_AT 0x10,[imma_q]
    ARG32_AT 0x18,[ffwidth]
    ARG32_AT 0x1c,[dim]
    mov rax,[r13+EG]
    ARG32_AT 0x20,[rax+tensor.row]
    WEIGHT_VA 0x28,[r13+EU]
    ARG64_AT 0x30,[imma_sc]
    ARG64_AT 0x38,[sids]
    mov eax,[topk]
    mov [grid_y],eax
    mov rsi,[ffwidth]
    add rsi,3
    shr rsi,2
    mov edi,k_moe_gate_up_dp4a
    cmp dword [route_deferred],0
    je .emit_quant_gu
    ARG64_AT 0x40,[sprob]
    ARG32_AT 0x48,[expert_scale]
    mov edi,k_moe_gate_up_dp4a_softmax
.emit_quant_gu:
    OP_EX edi,rsi,128,56,1024
    mov dword [grid_y],1
    jmp .moe_down
.gu_float:
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_gate
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x08],r9              ; w_up
    mov r9,[rax+tensor.row]
    mov [args+0x30],r9d
    ARG64_AT 0x10,[sx_norm]
    ARG64_AT 0x18,[sup]
    ARG64_AT 0x20,[sids]
    ARG32_AT 0x28,[ffwidth]
    ARG32_AT 0x2c,[dim]
    ARG32_AT 0x34,[topk]
    mov eax,[topk]
    mov [grid_y],eax
    mov eax,[batch]
    mov [grid_z],eax
    mov rsi,[ffwidth]
    add rsi,3
    shr rsi,2
    OP_EX k_moe_gate_up_swiglu_q4k,rsi,128,64,1024
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    jmp .moe_down

.moe_legacy_gu:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rdx,[r13+EU]
    mov rcx,[r13+EG]
    mov eax,[rdx+tensor.type]
    cmp eax,[rcx+tensor.type]
    jne .mixed_gate_up
    mov rax,[rdx+tensor.offset]
    add rax,[weights]
    mov [args+80],rax
    GEMV [r13+EG],[sx_norm],[sup],[topk],1,1,expert_gate_up_types
    jmp .moe_down
.mixed_gate_up:
    GEMV [r13+EG],[sx_norm],[sgate],[topk],1,1
    GEMV [r13+EU],[sx_norm],[sup],[topk],1,1
    mov rax,[ffwidth]
    imul rax,[topk]
    mov [temp],rax
    VECTOR k_swiglu,[sup],[sgate],[sup],[temp],[temp]

.moe_down:
    ; 3. Routed Experts Down + Weighted Accumulate directly into sx!
    mov rax,[r13+ED]
    cmp dword [rax+tensor.type],13
    je .moe_down_fast
    cmp dword [rax+tensor.type],12
    jne .moe_legacy_down
.moe_down_fast:
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_down (Q5_K or Q4_K)
    mov r9,[rax+tensor.row]
    mov [args+0x30],r9d
    ARG64_AT 0x08,[sup]
    ARG64_AT 0x10,[sx]              ; add_res=1 directly into sx!
    ARG64_AT 0x18,[sids]
    ARG64_AT 0x20,[sprob]
    ARG32_AT 0x28,[dim]
    ARG32_AT 0x2c,[ffwidth]
    ARG32_AT 0x34,[topk]
    mov dword [args+0x38],1         ; add_res = 1!
    cmp byte [is_qwen4],0
    je .moe_down_res_ok
    mov dword [args+0x38],0         ; Qwen4: write routed output cleanly to sx
%ifdef Q4_DOWN_WINDOWS
    ; At B13 the second window has only one token on its second pass.
    mov rax,[batch]
    sub rax,9
    cmp rax,6
    ja .down_no_window
    cmp eax,13-9
    je .down_no_window
    cmp qword [dim],2048
    jne .down_no_window
    cmp qword [ffwidth],512
    jne .down_no_window
    cmp qword [experts],256
    jne .down_no_window
    cmp qword [topk],8
    jne .down_no_window
    mov rcx,[r13+ED]
    cmp dword [rcx+tensor.type],12
    jne .down_no_window
    cmp dword [rcx+tensor.k],512
    jne .down_no_window
    cmp dword [rcx+tensor.n],2048
    jne .down_no_window
    cmp dword [rcx+tensor.experts],256
    jne .down_no_window
    cmp qword [rcx+tensor.row],288
    jne .down_no_window
    test byte [args],15
    jnz .down_no_window
    test byte [args+8],15
    jnz .down_no_window
    test byte [args+16],7
    jnz .down_no_window
    extern k_q4_down_window
    ARG32_AT 0x3c,[batch]
    mov dword [grid_y],2
    mov dword [grid_z],1
    OP_EX k_q4_down_window,512,256,64,1024
    mov eax,[batch]
    mov [grid_y],eax
    jmp .moe_shared
.down_no_window:
%endif
.moe_down_res_ok:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,3
    shr rsi,2
    mov rcx,[r13+ED]
    mov edi,k_moe_down_q5k_accum
    mov eax,k_moe_down_q4k_accum
    cmp dword [rcx+tensor.type],12
    cmove edi,eax
    OP_EX edi,rsi,128,64,1024
    jmp .moe_shared

.moe_legacy_down:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    ARG 10,[sprob]
    cmp byte [is_qwen4],0
    je .moe_leg_add
    GEMV [r13+ED],[sup],[sx],[topk],[topk],1,expert_down_types
    jmp .moe_shared
.moe_leg_add:
    GEMV [r13+ED],[sup],[srouted],[topk],[topk],1,expert_down_types
    mov rcx,[dim]
    imul rcx,[batch]
    mov rdi,[sx]
    mov rsi,[srouted]
    mov rdx,[sx]
    call emit_vec_add

.moe_shared:
%ifdef PROFILE_QMD
    mov dword [profile_group],0x80000000
%endif
    ; 4. Shared Expert Gate + Up + SwiGLU -> sgate
    cmp qword [batch],16
    jae .sh_legacy_gu               ; Use HMMA Tensor Core GEMM for prefill!
    mov rax,[r13+SG]
    mov rbx,[r13+SU]
    cmp dword [rax+tensor.type],8
    jne .sh_legacy_gu
    cmp dword [rbx+tensor.type],8
    jne .sh_legacy_gu
    test dword [dim],255
    jnz .sh_legacy_gu
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9
    mov r9,[rax+tensor.row]
    mov [args+0x20],r9d
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x28],r9
    ARG64_AT 0x08,[sx_norm]
    ARG64_AT 0x10,[sgate]
    ARG32_AT 0x18,[sharedwidth]
    ARG32_AT 0x1c,[dim]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    cmp qword [batch],1
    jne .sh_float
    cmp dword [dim],2048
    jne .sh_float
    mov rax,[sx_norm]
    cmp rax,[decode_q_input]
    jne .sh_float
    mov rax,[r13+SG]
    mov rax,[rax+tensor.imma]
    test rax,rax
    jz .sh_float
    mov [args+0x00],rax
    ARG64_AT 0x28,[rbx+tensor.imma]
    ARG64_AT 0x70,[imma_q]
    ARG64_AT 0x78,[imma_sc]
    OP_EX k_shared_gu_q8_dp4a,[sharedwidth],128,48,1024
    jmp .sh_down
.sh_float:
    ; 4-warp/row for sharedwidth=512 (2048 warps = 25 warps/SM) when dim>=1024!
    cmp qword [dim],1024
    jb .sh_gu_1w
    OP_EX k_gemv_q8_swiglu_4w,[sharedwidth],128,64,1024
    jmp .sh_down
.sh_gu_1w:
    mov rsi,[sharedwidth]
    add rsi,3
    shr rsi,2
    OP_EX k_gemv_q8_swiglu_1w,rsi,128,64,1024
    jmp .sh_down

.sh_legacy_gu:
    mov rdi,[r13+SG]
    mov rsi,[sx_norm]
    mov rdx,[sgate]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+SU]
    mov rsi,[sx_norm]
    mov rdx,[sup]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rax,[sharedwidth]
    mov [temp],rax
    mov eax,[batch]
    mov [grid_y],eax
    VECTOR k_swiglu,[sup],[sgate],[sgate],[temp],[temp]

.sh_down:
    ; 5. Shared Expert Down * sigmoid(ssroute) + fused residual add directly into sx!
    mov rdi,[r13+SD]
    mov rsi,[sgate]
    mov rdx,[sx]
    mov ecx,3                       ; flags = add_res | mul_sigmoid(ssroute)!
    mov r8,[ssroute]
    xor r9d,r9d                     ; K=512 -> 1-warp/row 2-stage pipelined!
    call emit_fast_gemv
    cmp byte [is_qwen4],0
    je .next_layer
    mov rdi,[sR]
    mov rsi,[sx]
    mov rdx,[s_hc_inj]
    call emit_hc_write

.next_layer:
%ifdef PROFILE_QMD
    mov dword [profile_group],0
%endif
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Emit final RMSNorm + LM head + fast 2-stage Argmax (reads RDI = head_in VA).
emit_project_head:
    mov qword [batch],1
    mov dword [grid_y],1
    mov dword [grid_z],1
    cmp byte [is_qwen4],0
    je .ph_q35
    mov rsi,[out_hc_norm]
    mov rdx,[out_hc_down]
    mov rcx,[out_hc_up]
    xor r8d,r8d
    mov r9,[snorm]
    call emit_hc_read
    jmp .ph_lm
.ph_q35:
    mov rsi,[final_norm]
    mov rdx,[snorm]
    mov ecx,1
    call emit_rmsnorm
.ph_lm:
    mov rdi,[lm_head]
    mov rsi,[snorm]
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    jmp emit_fast_gemv

emit_argmax:
    mov rdi,[state_va]
    add rdi,12
emit_argmax_at:
    mov rsi,[logits]
emit_argmax_from:
    push rdi
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov [args+0x00],rsi
    ARG64_AT 0x08,[sgate]
    ARG32_AT 0x10,[vocab]
    OP_EX k_argmax_fast_p1,128,256,32,1024
    ARG64_AT 0x00,[sgate]
    pop rax
    mov [args+0x08],rax
    mov dword [args+0x10],128
    OP_EX k_argmax_fast_p2,1,128,32,1024
    ret

; round21: batched head for the baked chain: keeps [batch]=2 (no forced
; single-row geometry). emit_rmsnorm gets rcx=[batch] -> float path with
; grid_x=[batch], exactly what the per-layer norms already do at batch=2;
; the lm_head GEMV sets grid_y=[batch] (row = CTAID_Y) inside itself.
emit_project_head_b:
    ; round23: dump leftover rdi (bake path) vs [sx], gated
    push rdi
    cmp byte [db2_dbg],0
    je .phb_nodbg
    lea rdi,[k_db2_hrd]
    call sys_write_str
    mov rax,[rsp]
    call eng_hex32
    lea rdi,[k_db2_sp]
    call sys_write_str
    mov rax,[sx]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.phb_nodbg:
    pop rdi
    cmp byte [is_qwen4],0
    je .phb_q35
    mov rsi,[out_hc_norm]
    mov rdx,[out_hc_down]
    mov rcx,[out_hc_up]
    xor r8d,r8d
    mov r9,[snorm]
    call emit_hc_read
    jmp .phb_lm
.phb_q35:
    mov rsi,[final_norm]
    mov rdx,[snorm]
    mov rcx,[batch]
    mov rdi,[sx]  ; round23: explicit input (per-layer norms do;
                  ; bake path leaves a different leftover)
    call emit_rmsnorm
.phb_lm:
    mov rdi,[lm_head]
    mov rsi,[snorm]
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    jmp emit_fast_gemv

; round21: one argmax pair for both rows: A -> [state+12] from logits,
; B -> [state+16] from logits+vocab*4 (single-row kernels, one launch
; each; the 4-byte out slots live in row 0's 32-byte state block).
emit_argmax2:
    mov rdi,[state_va]
    add rdi,12
    mov rsi,[logits]
    call emit_argmax_from
    mov rdi,[state_va]
    add rdi,16
    mov rax,[vocab]
    shl rax,2
    add rax,[logits]
    mov rsi,rax
    call emit_argmax_from
    ret

; Build a reusable single-submit graph for the current attention geometry.
build_decode_graph:
    cmp qword [position],1024
    setae byte [dec_long]
    mov rax,[dec_pool]
    mov [target_pool],rax
    mov qword [pending],0
    mov qword [batch],1
    mov rdi,[state_va]              ; token_id lives at [state_va + 0]!
    call emit_forward_layers
    mov rax,[pending]
    mov [dec_fwd_cnt],rax
    mov rdi,[sx]                    ; single-token hidden state at [sx]
    cmp byte [is_qwen4],0
    je .bdg_hi
    mov rdi,[sR]                    ; Qwen4: 4-stream residual at [sR]
.bdg_hi:
    call emit_project_head
    call emit_argmax
    call bake_decode_pool
    cmp byte [mtp_ready],0
    je .bdg_done
    call build_mtp_graphs
.bdg_done:
    call pool_begin
    ret

; Lazy 2-seq KV arena (granite plain-attention only for now): each
; layer gets [2][slice] K and V in one allocation so the seqtab
; kv_off_elems can address seq 1 inside the same buffers the emitter
; already passes ([state_ptrs+layer*16] bases after the swap below).
; NOTE slice bytes = kvwidth*max_seq*4 (f32 kernel stride), NOT
; [kv_bytes] which bm main computes at FP16 size (x2) - using
; kv_bytes<<1 under-allocates by 2x and slice 1 lands in the V window.
bm_seq_kv_alloc:
    cmp byte [seq_kv_done],1
    je .done
    cmp byte [is_granite],0
    je .done
    mov edi,32
    mov esi,2|8|16
    call alloc_checked
    mov [seqtab_va],rax
    mov edi,64
    mov esi,2|8|16
    call alloc_checked
    mov [seq_state_va],rax
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[seq_kv_ptrs]
.ska_layer:
    mov rdi,[kvwidth]
    imul rdi,[max_seq]
    shl rdi,3                        ; 2 slices * kvwidth*max_seq*4B
    xor esi,esi
    call alloc_checked
    mov [r14],rax
    mov rdi,[kvwidth]
    imul rdi,[max_seq]
    shl rdi,3
    xor esi,esi
    call alloc_checked
    mov [r14+8],rax
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .ska_layer
    mov byte [seq_kv_done],1
.done:
    ret

; One batched decode step for 2 sequences (same weights/context):
; bm_decode_batch2(rdi=ids[2] u32, rsi=out[2] u32, rdx=posA, rcx=posB)
; Returns 0 on success (out filled), -1 if seq mode unavailable.
bm_decode_batch2:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [db2_idsp],rdi
    mov [db2_outp],rsi
    mov [db2_posA],rdx
    mov [db2_posB],rcx
    mov rax,[bm_env_ptr]
    cmp qword [rax+384],0
    je .db2_dbgskip
    mov byte [db2_dbg],1
.db2_dbgskip:
    cmp byte [is_granite],0
    jne .db2_go
    mov eax,-1
    jmp .db2_ret
.db2_go:
    call bm_seq_kv_alloc
    cmp byte [seq_kv_done],1
    je .db2_ok
    mov eax,-1
    jmp .db2_ret
.db2_ok:
    ; swap seq arena INTO state_ptrs (this routine owns swap in/out;
    ; callers must NOT pre-swap)
    xor ecx,ecx
.db2_swapin:
    mov rax,[state_ptrs+rcx*8]
    mov rdx,[seq_kv_ptrs+rcx*8]
    mov [state_ptrs+rcx*8],rdx
    mov [seq_kv_ptrs+rcx*8],rax
    inc rcx
    cmp rcx,128
    jb .db2_swapin
    ; seqtab {u64 kv_off_elems, u32 start_pos, u32 pad} x2 (16B stride)
    mov rax,[max_seq]
    imul rax,[nkv]
    imul rax,[hdim]
    mov qword [seqtab_cpu],0
    mov rax,[db2_posA]
    mov [seqtab_cpu+4],eax
    mov rax,[max_seq]
    imul rax,[nkv]
    imul rax,[hdim]
    mov [seqtab_cpu+16],rax
    mov rax,[db2_posB]
    mov [seqtab_cpu+20],eax
    mov rdi,[seqtab_va]
    lea rsi,[seqtab_cpu]
    mov ecx,32
    cld
    rep movsb
    ; seq_state blocks (32B each): +0 tok_id, +4 start_pos, +8 = 1
    mov rdi,[seq_state_va]
    mov rax,[db2_idsp]
    mov eax,[rax]
    mov [rdi],eax
    mov rax,[db2_posA]
    mov [rdi+4],eax
    mov dword [rdi+8],1
    mov rax,[db2_idsp]
    mov eax,[rax+4]
    mov [rdi+32],eax
    mov rax,[db2_posB]
    mov [rdi+36],eax
    mov dword [rdi+40],1
    ; ids -> token_ids_va (forward() dynamic path layout)
    mov rdi,[token_ids_va]
    mov rsi,[db2_idsp]
    mov ecx,8
    cld
    rep movsb
    mov qword [batch],2
    mov qword [seq_mode],1
    ; round26: baked-DEC batched steps go stale in HTTP context even
    ; with resubmit (fresh-stream fetch) -> legacy dynamic step via
    ; flush_graph+greedy_head (fix20-proven pair completion).
    jmp .db2_legacy
.db2_baked:
    mov rax,[bm_env_ptr]
    cmp qword [rax+384],0
    je .stp_nodbg
    lea rdi,[k_db2_stp]
    call sys_write_str
    mov rax,[db2_posA]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.stp_nodbg:
    ; Per step: patch the fixed arg buffers in place (VAs never move),
    ; stream rope, drain a stale flush, bump sequence, patch the tail
    ; release, ONE doorbell submit through the DEC path.
    mov rdi,[token_ids_va]
    mov rsi,[db2_idsp]
    mov ecx,8
    cld
    rep movsb
    lea rdi,[seqtab_cpu]
    mov eax,[db2_posA]
    mov [rdi+4],eax
    mov eax,[db2_posB]
    mov [rdi+20],eax
    mov rdi,[seq_state_va]
    mov rax,[db2_idsp]
    mov eax,[rax]
    mov [rdi],eax
    mov eax,[db2_posA]
    mov [rdi+4],eax
    mov rax,[db2_idsp]
    mov eax,[rax+4]
    mov [rdi+32],eax
    mov eax,[db2_posB]
    mov [rdi+36],eax
    call compute_rope_angles_seq
    sfence
    cmp byte [fls_stale],0
    je .db2_nodrain
    mov rdi,[ctrl]
    add rdi,[fls_stale_off]
    mov rsi,[fls_stale_seq]
    call drain_bounded
    mov byte [fls_stale],0
.db2_nodrain:
    inc qword [sequence]
    mov rbx,[batch_tot_cnt]
    dec rbx
    shl rbx,10
    add rbx,[dec_pool]
    mov rax,[sequence]
    mov [rbx+104],rax
    mov [dec_tail_ptr],rbx
    mov byte [sub_resub],1
    sfence
    mov rdi,[dec_pool]
    call submit_decode_and_wait
    test eax,eax
    jz .db2_stale
    cmp byte [bake_variant],1
    je .db2_win_legacy          ; A: winners via the legacy per-row head
    cmp byte [bake_variant],2
    je .db2_win_cpu             ; B: CPU argmax over the baked logits
    mov rax,[state_va]
    mov rdx,[db2_outp]
    mov eax,[rax+12]
    mov [rdx],eax
    mov eax,[rax+16]
    mov [rdx+4],eax
    jmp .db2_win_dbg
.db2_win_legacy:
    mov qword [seq_mode],0
    mov qword [batch],1
    mov qword [db2_row],0
    jmp .db2_hrow
.db2_win_cpu:
    ; round23-fix: logits live in VRAM (CPU read #PFs). CE-copy both rows
    ; into the sysmem stage scratch, then CPU argmax over the copy; winner
    ; stores reload db2_outp from memory (edx is the loop counter here).
    mov rdi,[stage]
    mov rsi,[logits]
    mov rdx,[vocab]
    shl rdx,3
    call gpu_dma_copy
    mov rsi,[stage]
    mov ecx,[vocab]
    xor eax,eax
    movss xmm0,[rsi]
    mov edx,1
.db2_ca1:
    cmp edx,ecx
    jae .db2_ca1d
    movss xmm1,[rsi+rdx*4]
    ucomiss xmm1,xmm0
    jbe .db2_ca1n
    movsd xmm0,xmm1
    mov eax,edx
.db2_ca1n:
    inc edx
    jmp .db2_ca1
.db2_ca1d:
    mov rdx,[db2_outp]
    mov [rdx],eax
    mov rax,[vocab]
    shl rax,2
    mov rsi,[stage]
    add rsi,rax
    mov ecx,[vocab]
    xor eax,eax
    movss xmm0,[rsi]
    mov edx,1
.db2_ca2:
    cmp edx,ecx
    jae .db2_ca2d
    movss xmm1,[rsi+rdx*4]
    ucomiss xmm1,xmm0
    jbe .db2_ca2n
    movsd xmm0,xmm1
    mov eax,edx
.db2_ca2n:
    inc edx
    jmp .db2_ca2
.db2_ca2d:
    mov rdx,[db2_outp]
    mov [rdx+4],eax
.db2_win_dbg:
    cmp byte [db2_dbg],0
    je .db2_nodbg
    lea rdi,[k_db2_bat]
    call sys_write_str
    mov rdx,[db2_outp]
    mov eax,[rdx]
    call eng_hex32
    mov rdx,[db2_outp]
    mov eax,[rdx+4]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    jmp .db2_nodbg
.db2_stale:
    cmp byte [db2_dbg],0
    je .db2_stlnodbg
    lea rdi,[k_db2_stl]
    call sys_write_str
    mov eax,[sequence]
    call eng_hex32
    mov al,0x20
    call bm_emit_ser
    mov eax,[batch_tot_cnt]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.db2_stlnodbg:
    ; round22: a stale submit must not wedge the solo path forever: bounded
    ; drain of the DEC slot gives an in-flight baked chain a chance to
    ; complete before the next (solo) submit takes the channel.
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    call drain_bounded
    mov qword [seq_mode],0
    mov qword [batch],1
    xor ecx,ecx
.db2_swout_s:
    mov rax,[state_ptrs+rcx*8]
    mov rdx,[seq_kv_ptrs+rcx*8]
    mov [state_ptrs+rcx*8],rdx
    mov [seq_kv_ptrs+rcx*8],rax
    inc rcx
    cmp rcx,128
    jb .db2_swout_s
    mov eax,-1
    jmp .db2_ret
.db2_legacy:
    call pool_begin
    mov rdi,[token_ids_va]
    call emit_forward_layers
    call flush_graph
    ; heads per row; row counter in MEMORY (greedy_head/flush may
    ; clobber r12 and other caller-saved regs)
    mov qword [db2_row],0
.db2_hrow:
    mov rax,[db2_row]
    imul rax,[dim]
    shl rax,2
    add rax,[sx]
    mov [head_in],rax
    call greedy_head
    mov rcx,[db2_row]
    mov rdx,[db2_outp]
    mov [rdx+rcx*4],eax
    inc qword [db2_row]
    cmp qword [db2_row],2
    jb .db2_hrow
    cmp byte [db2_dbg],0
    je .db2_legdbg
    lea rdi,[k_db2_bat]
    call sys_write_str
    mov rdx,[db2_outp]
    mov eax,[rdx]
    call eng_hex32
    mov rdx,[db2_outp]
    mov eax,[rdx+4]
    call eng_hex32
    mov al,10
    call bm_emit_ser
.db2_legdbg:
    jmp .db2_nodbg
.db2_nodbg:
    mov qword [seq_mode],0
    mov qword [batch],1
    xor ecx,ecx
.db2_swapout:
    mov rax,[state_ptrs+rcx*8]
    mov rdx,[seq_kv_ptrs+rcx*8]
    mov [state_ptrs+rcx*8],rdx
    mov [seq_kv_ptrs+rcx*8],rax
    inc rcx
    cmp rcx,128
    jb .db2_swapout
    xor eax,eax
.db2_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Slice byte size of one seq KV slice (kvwidth * max_seq * 4).
seq_slice_bytes_calc:
    mov rax,[kvwidth]
    imul rax,[max_seq]
    shl rax,2
    ret

; CE-copy len*pos of K/V between two state-pointer arrays.
; Memory counter seq_mig_i (CE calls may clobber regs). Args (memory):
; seq_mig_dst = dst array base label, seq_mig_src = src array base label,
; seq_mig_srcoff = byte offset added to src entries (0 or slice_bytes),
; seq_pos_tmp = valid positions to copy.
seq_copy_compute:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push r8
    mov [seq_cp_dst],rdi
    mov [seq_cp_src],rsi
    mov [seq_cp_left],rdx
    test rdx,rdx
    jz .scc_ret
    cmp qword [seq_zero_va],0
    jne .scc_setup
    mov edi,8192
    mov esi,2|8|16
    call alloc_checked
    mov [seq_zero_va],rax
    mov rdi,rax
    xor eax,eax
    mov ecx,1024
    cld
    rep stosq
.scc_setup:
    mov r12,[seq_cp_dst]
    mov r13,[seq_cp_src]
    mov r14,[seq_cp_left]
.scc_lp:
    test r14,r14
    jz .scc_ret
    mov rax,r14
    add rax,2047
    shr rax,11
    cmp rax,4096
    jbe .scc_rows_ok
    mov eax,4096
.scc_rows_ok:
    mov r15,rax
    lea rdi,[args]
    xor eax,eax
    mov ecx,32
    cld
    rep stosq
    mov [args+0x00],r13
    mov rax,[seq_zero_va]
    mov [args+0x08],rax
    mov [args+0x10],r12
    mov dword [args+0x18],2048
    mov dword [args+0x1c],2048
    mov dword [args+0x20],0
    mov dword [args+0x24],2048
    mov dword [args+0x28],2048
    mov dword [args+0x2c],2048
    mov dword [args+0x30],2048
    call pool_begin
    mov [grid_y],r15d
    mov dword [grid_z],1
    push r12
    push r13
    push r14
    push r15
    OP_EX k_vit_add,1,32,48,1024
    cmp byte [seq_noflush],0
    jne .scc_noflush
    call flush_graph
.scc_noflush:
    pop r15
    pop r14
    pop r13
    pop r12
    mov rax,r15
    shl rax,11
    mov rcx,rax
    cmp rcx,r14
    jbe .scc_sub_ok
    mov rcx,r14
.scc_sub_ok:
    sub r14,rcx
    shl rax,2
    add r12,rax
    add r13,rax
    jmp .scc_lp
.scc_ret:
    pop r8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

seq_migrate_kv:
    mov byte [seq_noflush],1
    mov qword [seq_mig_i],0
.smig_lp:
    mov rcx,[seq_mig_i]
    cmp rcx,[nlayer]
    jae .smig_done
    mov rax,[kvwidth]
    imul rax,[seq_pos_tmp]
    mov rdx,rax
    mov rax,[seq_mig_dst]
    mov r8,rcx
    shl r8,4
    mov rdi,[rax+r8]
    mov rax,[seq_mig_src]
    mov rsi,[rax+r8]
    add rsi,[seq_mig_srcoff]
    call seq_copy_compute
    mov rax,[kvwidth]
    imul rax,[seq_pos_tmp]
    mov rdx,rax
    mov rax,[seq_mig_dst]
    mov rdi,[rax+r8+8]
    mov rax,[seq_mig_src]
    mov rsi,[rax+r8+8]
    add rsi,[seq_mig_srcoff]
    call seq_copy_compute
    inc qword [seq_mig_i]
    jmp .smig_lp
.smig_done:
    mov byte [seq_noflush],0
    call flush_graph
    ret

; bm_seq_prep_impl(rdi=B_ids, rsi=B_count, rdx=&first_tok_B, rcx=&posB)
; -> rax = posA (current [position]) or -1 if seq mode unavailable.
; Migrates the ACTIVE context KV (state_ptrs, valid len = [position])
; into seq slice0, prefills B into seq slice1 (offset trick + forward),
; samples B's first token. Restores state_ptrs/[position] on exit.
bm_seq_prep_impl:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [seq_pf_ptr],rdi
    mov [seq_pf_rem],rsi
    mov [seq_out_first],rdx
    mov [seq_out_posb],rcx
    cmp byte [is_granite],0
    je .prep_fail
    cmp byte [g_img_inject],0
    jne .prep_fail
    call bm_seq_kv_alloc
    cmp byte [seq_kv_done],1
    jne .prep_fail
    mov rax,[position]
    mov [seq_pos_tmp],rax
    call seq_slice_bytes_calc
    mov [seq_slice_bytes],rax
    ; migrate active ctx KV -> seq slice0
    lea rax,[state_ptrs]
    mov [seq_mig_src],rax
    lea rax,[seq_kv_ptrs]
    mov [seq_mig_dst],rax
    mov qword [seq_mig_srcoff],0
    call seq_migrate_kv
    ; swap seq arena in + offset all entries to slice1
    xor ecx,ecx
.prep_swap:
    mov rax,[state_ptrs+rcx*8]
    mov rdx,[seq_kv_ptrs+rcx*8]
    mov [state_ptrs+rcx*8],rdx
    mov [seq_kv_ptrs+rcx*8],rax
    inc rcx
    cmp rcx,128
    jb .prep_swap
    mov rax,[seq_slice_bytes]
    xor ecx,ecx
.prep_off:
    add [state_ptrs+rcx*8],rax
    inc rcx
    cmp rcx,128
    jb .prep_off
    mov qword [position],0
    mov qword [batch],1
.prep_pf:
    mov rax,[seq_pf_rem]
    test rax,rax
    jz .prep_pf_done
    mov ecx,128
    cmp rax,rcx
    cmovae rax,rcx
    mov [seq_pf_chunk],rax
    mov rsi,[seq_pf_ptr]
    mov edx,eax
    call forward
    mov rax,[seq_pf_chunk]
    sub [seq_pf_rem],rax
    shl rax,2
    add [seq_pf_ptr],rax
    jmp .prep_pf
.prep_pf_done:
    call greedy_head
    mov [seq_first_tmp],rax
    mov rax,[seq_first_tmp]
    mov rcx,[seq_out_first]
    mov [rcx],rax
    mov rax,[position]
    mov rcx,[seq_out_posb]
    mov [rcx],rax
    mov rax,[seq_slice_bytes]
    xor ecx,ecx
.prep_unoff:
    sub [state_ptrs+rcx*8],rax
    inc rcx
    cmp rcx,128
    jb .prep_unoff
    xor ecx,ecx
.prep_swapback:
    mov rax,[state_ptrs+rcx*8]
    mov rdx,[seq_kv_ptrs+rcx*8]
    mov [state_ptrs+rcx*8],rdx
    mov [seq_kv_ptrs+rcx*8],rax
    inc rcx
    cmp rcx,128
    jb .prep_swapback
    mov rax,[seq_pos_tmp]
    mov [position],rax
    mov qword [seq_mode],0
    mov qword [batch],1
    mov rax,[seq_pos_tmp]
    jmp .prep_ret
.prep_fail:
    mov rax,-1
.prep_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; bm_seq_out_a_impl(rdi=posA): copy seq slice0 back into the ACTIVE
; context KV (state_ptrs) and restore [position]=posA. Used when the
; batched partner (B) finished first; A resumes single-seq decode.
bm_seq_out_a_impl:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [seq_pos_tmp],rdi
    call bm_seq_kv_alloc
    cmp byte [seq_kv_done],1
    jne .soa_ret
    lea rax,[seq_kv_ptrs]
    mov [seq_mig_src],rax
    lea rax,[state_ptrs]
    mov [seq_mig_dst],rax
    mov qword [seq_mig_srcoff],0
    call seq_migrate_kv
    mov rax,[seq_pos_tmp]
    mov [position],rax
.soa_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; bm_seq_out_b_impl(rdi=posB): copy seq slice1 into ctx1 KV buffers
; (via bm_ctx_switch(1) so ctx_ptrs2 is allocated + active), set
; [position]=posB, switch back to ctx0 (position saved to ctx_pos2).
; Caller then drives B on ctx1 via the existing segmented path.
bm_seq_out_b_impl:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [seq_pos_tmp],rdi
    call bm_seq_kv_alloc
    cmp byte [seq_kv_done],1
    jne .sob_ret
    call seq_slice_bytes_calc
    mov [seq_slice_bytes],rax
    mov edi,1
    call bm_ctx_switch
    lea rax,[seq_kv_ptrs]
    mov [seq_mig_src],rax
    lea rax,[state_ptrs]
    mov [seq_mig_dst],rax
    mov rax,[seq_slice_bytes]
    mov [seq_mig_srcoff],rax
    call seq_migrate_kv
    mov rax,[seq_pos_tmp]
    mov [position],rax
    xor edi,edi
    call bm_ctx_switch
.sob_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Boot check for bm_decode_batch2 (granite only): prefill two
; identical prompts into slice0/slice1 of the seq KV arena, then run
; 4 batched decode rounds. Each round prints one DB2BAT line with
; both tokens (they must match). Restores normal arena + position=0.
k_db2_prA: db "The capital of France is",0
k_db2_prB: db "The capital of Germany is",0

bm_seq_smoke:
    cmp byte [is_granite],0
    je .smk_ret
    mov rax,[bm_env_ptr]
    cmp qword [rax+384],0
    je .smk_ret
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    call bm_seq_kv_alloc
    cmp byte [seq_kv_done],1
    je .smk_go
    jmp .smk_pop
.smk_go:
    xor ecx,ecx
.smk_swap:
    mov rax,[state_ptrs+rcx*8]
    mov rdx,[seq_kv_ptrs+rcx*8]
    mov [state_ptrs+rcx*8],rdx
    mov [seq_kv_ptrs+rcx*8],rax
    inc rcx
    cmp rcx,128
    jb .smk_swap
    mov qword [position],0
    lea rsi,[k_db2_prA]
    mov edx,24
    lea rdi,[db2_ids]
    call encode_text
    mov rax,rdi
    lea rcx,[db2_ids]
    sub rax,rcx
    shr rax,2
    mov [db2_nA],rax
    mov edx,eax
    lea rsi,[db2_ids]
    call forward
    call greedy_head
    mov [seq_tokA],rax
    mov rax,[max_seq]
    imul rax,[nkv]
    imul rax,[hdim]
    shl rax,2
    mov r12,rax
    mov [seq_slice_bytes],rax
    xor ecx,ecx
.smk_off:
    add [state_ptrs+rcx*8],r12
    inc rcx
    cmp rcx,128
    jb .smk_off
    mov qword [position],0
    lea rsi,[k_db2_prB]
    mov edx,25
    lea rdi,[db2_idsB]
    call encode_text
    mov rax,rdi
    lea rcx,[db2_idsB]
    sub rax,rcx
    shr rax,2
    mov [db2_nB],rax
    mov edx,eax
    lea rsi,[db2_idsB]
    call forward
    call greedy_head
    mov [seq_tokB],rax
    mov r12,[seq_slice_bytes]
    xor ecx,ecx
.smk_unoff:
    sub [state_ptrs+rcx*8],r12
    inc rcx
    cmp rcx,128
    jb .smk_unoff
    xor ecx,ecx
.smk_swapmid:
    mov rax,[state_ptrs+rcx*8]
    mov rdx,[seq_kv_ptrs+rcx*8]
    mov [state_ptrs+rcx*8],rdx
    mov [seq_kv_ptrs+rcx*8],rax
    inc rcx
    cmp rcx,128
    jb .smk_swapmid
    ; ---- single-seq refs per slice via dynamic forward(batch=2 dup) ----
    ; slice0 ref: swap arena in (offset 0), forward({tokA,tokA},2) at nA,
    ; head_in=sx row0 -> greedy = refA. Extra KV write at nA+1 harmless.
    xor ecx,ecx
.smk_sw1:
    mov rax,[state_ptrs+rcx*8]
    mov rdx,[seq_kv_ptrs+rcx*8]
    mov [state_ptrs+rcx*8],rdx
    mov [seq_kv_ptrs+rcx*8],rax
    inc rcx
    cmp rcx,128
    jb .smk_sw1
    mov rax,[seq_tokA]
    mov [db2_refids],eax
    mov [db2_refids+4],eax
    mov rax,[db2_nA]
    mov [position],rax
    lea rsi,[db2_refids]
    mov edx,2
    call forward
    mov rax,[sx]
    mov [head_in],rax
    call greedy_head
    mov [seq_refA],rax
    ; slice1 ref: offset +slice, forward({tokB,tokB},2) at nB
    mov r12,[seq_slice_bytes]
    xor ecx,ecx
.smk_off1:
    add [state_ptrs+rcx*8],r12
    inc rcx
    cmp rcx,128
    jb .smk_off1
    mov rax,[seq_tokB]
    mov [db2_refids],eax
    mov [db2_refids+4],eax
    mov rax,[db2_nB]
    mov [position],rax
    lea rsi,[db2_refids]
    mov edx,2
    call forward
    mov rax,[sx]
    mov [head_in],rax
    call greedy_head
    mov [seq_refB],rax
    mov r12,[seq_slice_bytes]
    xor ecx,ecx
.smk_unoff1:
    sub [state_ptrs+rcx*8],r12
    inc rcx
    cmp rcx,128
    jb .smk_unoff1
    xor ecx,ecx
.smk_sw2:
    mov rax,[state_ptrs+rcx*8]
    mov rdx,[seq_kv_ptrs+rcx*8]
    mov [state_ptrs+rcx*8],rdx
    mov [seq_kv_ptrs+rcx*8],rax
    inc rcx
    cmp rcx,128
    jb .smk_sw2
    lea rdi,[k_db2_chk]
    call sys_write_str
    mov eax,[seq_refA]
    call eng_hex32
    mov eax,[seq_refB]
    call eng_hex32
    mov al,10
    call bm_emit_ser
    mov eax,[seq_tokA]
    mov [seq_ids],eax
    mov eax,[seq_tokB]
    mov [seq_ids+4],eax
    mov r13,[db2_nA]
    mov r14,[db2_nB]
    mov r15,4
    mov byte [db2_dbg],1
.smk_round:
    lea rdi,[seq_ids]
    lea rsi,[seq_out]
    mov rdx,r13
    mov rcx,r14
    call bm_decode_batch2
    mov eax,[seq_out]
    mov [seq_ids],eax
    mov eax,[seq_out+4]
    mov [seq_ids+4],eax
    inc r13
    inc r14
    dec r15
    jnz .smk_round
    mov byte [db2_dbg],0
    mov qword [position],0
    mov qword [seq_mode],0
.smk_pop:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.smk_ret:
    ret

; Fast single-token decode + argmax in ONE BAR0 doorbell ring!
; EDI = input token ID -> returns EAX = next greedy token ID.
decode_step_and_head:
    mov eax,edi
    cmp rax,[vocab]
    jae bad_vocab
    cmp byte [mtp_ready],0
    je .single
    cmp dword [temperature],0
    jne .single
    jmp mtp_decode_step_and_head
.single:
    mov eax,edi
    mov rcx,[position]
    inc rcx
    cmp rcx,[max_seq]
    ja .capacity
    mov rdx,[state_va]
    mov [rdx],eax                   ; state[0] = token_id
    mov ecx,[position]
    mov [rdx+4],ecx                 ; state[4] = start_pos
    mov dword [rdx+8],1             ; state[8] = batch = 1
    mov qword [batch],1
    cmp byte [is_qwen4],0
    je .dec_no_ple
    sub rsp,16
    mov [rsp],eax
    mov rsi,rsp
    mov edx,1
    call qwen4_ple_stage
    add rsp,16
.dec_no_ple:
    call compute_rope_angles
    sfence
    mov edi,1                       ; run full forward + head + argmax!
    call run_decode_pool
    inc qword [position]
    mov rax,[sx]
    cmp byte [is_qwen4],0
    je .dec_hi
    mov rax,[sR]
.dec_hi:
    mov [head_in],rax
    mov rdx,[state_va]
    mov eax,[rdx+12]                ; winning token ID from GPU!
    ret
.capacity:
    lea rdi,[seq_err]
    jmp fatal

; Process a chunk at the current absolute position. RSI = host token IDs,
; EDX = token count. Uses persistent dec_pool when EDX == 1!
forward:
    test edx,edx
    jz bad_shape
    cmp edx,CHUNK
    ja bad_shape
    xor ecx,ecx
.ids:
    mov eax,[rsi+rcx*4]
    cmp rax,[vocab]
    jae bad_vocab
    inc ecx
    cmp ecx,edx
    jb .ids
    mov [batch],rdx
    mov [mtp_fwd_ids],rsi
    mov [mtp_fwd_n],edx
    cmp byte [mtp_ready],0
    je .fwd_no_mtp_sync
    push rsi
    push rdx
    call mtp_sync_before_forward
    pop rdx
    pop rsi
    mov [batch],rdx
.fwd_no_mtp_sync:
    mov rax,[position]
    add rax,rdx
    cmp rax,[max_seq]
    ja .capacity

    cmp byte [is_qwen4],0
    je .fwd_no_ple
    push rsi
    push rdx
    call qwen4_ple_stage
    pop rdx
    pop rsi
.fwd_no_ple:
%ifdef PROFILE_SINGLE
    jmp .dynamic_batch              ; include one-token layer times in the trace
%else
    cmp edx,1
    jne .dynamic_batch
%endif
    ; Fast path: single-token forward via pre-baked persistent dec_pool!
    mov eax,[rsi]
    mov rdx,[state_va]
    mov [rdx],eax                   ; state[0] = token_id
    mov ecx,[position]
    mov [rdx+4],ecx                 ; state[4] = start_pos
    mov dword [rdx+8],1
    call compute_rope_angles
    sfence
    xor edi,edi                     ; forward only (head_in = sx)
    call run_decode_pool
    inc qword [position]
    mov rax,[sx]
    cmp byte [is_qwen4],0
    je .fwd1_hi
    mov rax,[sR]
.fwd1_hi:
    mov [head_in],rax
    cmp byte [mtp_ready],0
    je .fwd1_ret
    jmp mtp_after_forward
.fwd1_ret:
    ret

.dynamic_batch:
    mov rdi,[token_ids_va]
    mov rcx,rdx
    rep movsd
    mov rdx,[state_va]
    mov ecx,[position]
    mov [rdx+4],ecx                 ; state[4] = start_pos
    mov eax,[batch]
    mov [rdx+8],eax                 ; state[8] = batch
    call compute_rope_angles
    sfence
    call pool_begin
%ifdef PROFILE_QMD
    mov edi,k_profile_marker
    mov esi,1
    call launch
%endif
    mov rdi,[token_ids_va]
    call emit_forward_layers
    mov rax,[batch]
    add [position],rax
    dec rax
    cmp byte [is_qwen4],0
    je .fwdb_q35
    imul rax,[hc_dim]
    shl rax,2
    add rax,[sR]
    jmp .fwdb_hi
.fwdb_q35:
    imul rax,[dim]
    shl rax,2
    add rax,[sx]
.fwdb_hi:
    mov [head_in],rax
    call flush_graph
    cmp byte [mtp_ready],0
    je .fwdb_ret
    jmp mtp_after_forward
.fwdb_ret:
    ret
.capacity:
    lea rdi,[seq_err]
    jmp fatal

project_head:
    call pool_begin
    mov rdi,[head_in]
    jmp emit_project_head

greedy_head:
    call project_head
    call emit_argmax
    call flush_graph
    cmp qword [ctx_active],99
    jne .gh_norm
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    mov rdi,[stage]
    mov rsi,[logits]
    mov rdx,512
    call gpu_dma_copy
    sfence
    lea rdi,[k_gh_lg]
    call sys_write_str
    mov rsi,[stage]
    mov eax,[rsi]
    call eng_hex32
    mov eax,[rsi+4]
    call eng_hex32
    mov eax,[rsi+8]
    call eng_hex32
    mov eax,[rsi+12]
    call eng_hex32
    mov rdi,[stage]
    mov rsi,[head_in]
    mov rdx,16
    call gpu_dma_copy
    sfence
    lea rdi,[k_gh_hd]
    call sys_write_str
    mov rsi,[stage]
    mov eax,[rsi]
    call eng_hex32
    mov eax,[rsi+4]
    call eng_hex32
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
.gh_norm:
    mov rdx,[state_va]
    mov eax,[rdx+12]
    ret

; eng_hex32(eax) - 8 hex digits via serial port IO, preserves all regs+flags
eng_hex32:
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
.eh_lp:
    rol r8d,4
    mov eax,r8d
    and eax,15
    cmp eax,10
    jb .eh_dig
    add eax,87
    jmp .eh_st
.eh_dig:
    add eax,48
.eh_st:
    push rax
    push rcx
    push rdx
    mov dx,0x3fd
.eh_wait:
    in al,dx
    test al,32
    jz .eh_wait
    pop rdx
    pop rcx
    pop rax
    push rdx
    mov dx,0x3f8
    out dx,al
    pop rdx
    dec ecx
    jnz .eh_lp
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

; Preserve the tensor pointers across the quantizer for multi-projection decode.
quant_multi_input:
    cmp byte [use_imma],0
    je .done
    test dword [dim],1023
    jnz .done
    push rax
    push rcx
    push rdx
    mov rdi,[sx_norm]
    mov ecx,[dim]
    call emit_decode_quant
    ARG64_AT 0x70,[imma_q]
    ARG64_AT 0x78,[imma_sc]
    pop rdx
    pop rcx
    pop rax
.done:
    ret

emit_decode_quant:
    ; RDI is the FP32 input and ECX is the number of elements.
    cmp rdi,[decode_q_input]
    je .done
    mov [decode_q_input],rdi
    ARG64_AT 0x00,[imma_q]
    ARG64_AT 0x08,[imma_sc]
    mov [args+0x10],rdi
    mov [args+0x18],ecx
    mov esi,ecx
    shr esi,8
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_quant_q8_1_vec,rsi,256,32,1024
.done:
    ret

; Each IMMA row holds K signed bytes followed by K/32 FP16 scales.
prepare_imma_weights:
    xor r12d,r12d
    xor r15d,r15d
    mov r13,tensor_index
.size:
    cmp dword [r13+tensor.type],8
    jne .next
    cmp dword [r13+tensor.experts],1
    jne .next
    cmp dword [r13+tensor.k],4096
    ja .next
    test dword [r13+tensor.k],255
    jnz .next
    mov rax,[r13+tensor.name]
    cmp qword [rax],4
    jb .next
    cmp dword [rax+8],'blk.'
    jne .next
    inc r15
    mov [r13+tensor.imma],r15       ; offset plus one distinguishes first tensor
    dec r15
    add r15,[r13+tensor.bytes]
.next:
    add r13,tensor_size
    inc r12
    cmp r12,[tensor_count]
    jb .size
    test r15,r15
    jz .done
    cmp [imma_buf_sz],r15
    jb .imma_alloc
    mov r14,[imma_buf]
    jmp .imma_havebuf
.imma_alloc:
    mov [imma_buf_sz],r15
    mov rdi,r15
    xor esi,esi
    call alloc_checked
    mov [imma_buf],rax
    mov r14,rax
.imma_havebuf:
    call pool_begin
    xor r12d,r12d
    mov r13,tensor_index
.pack:
    mov rax,[r13+tensor.imma]
    test rax,rax
    jz .advance
    lea rax,[r14+rax-1]
    mov [r13+tensor.imma],rax
    mov [args+0x00],rax
    mov rax,[r13+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    ARG32_AT 0x10,[r13+tensor.k]
    ARG32_AT 0x14,[r13+tensor.row]
    mov eax,[r13+tensor.n]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[r13+tensor.k]
    shr esi,8
    OP_EX k_q8_planar,rsi,256,32,1024
.advance:
    add r13,tensor_size
    inc r12
    cmp r12,[tensor_count]
    jb .pack
    call flush_graph
.done:
    ret
%include "host_qwen4.asm"
