; net/net_state.inc - BSS for the bare-metal network stack.
;
; Included by bmnet.asm, load/load_bss.inc (bmload) and tests/native_arp.asm /
; tests/native_tcp.asm. Sizes mirror the proven layout of state.inc (loader):
; the net code moves frames up to 2 KiB, owns a 32 x 2 KiB TX ring, 32 TCP
; connections with 96 KiB RX / 16 KiB TX buffers and 128 KiB HTTP response
; buffers. The former uniform 64-byte stubs made every oversized buffer write
; spill into the next variables: the first DHCP TX frame (342 bytes at
; net_tx_bufs) landed on net_up 320 bytes later, so the stack announced
; itself OFFLINE with a live NIC. The stub-labelled entries
; (agent_http_generate, agent_run_steps, chat_fam_*, http_tools_allowed,
; k_agent_sys_prompt, K_AGENT_SYS_PROMPT_LEN) are call targets / scratch the
; bmnet mock engine never executes; the native tests that use them redefine
; them. hal/net_layout.inc is self-guarded; TCP sizes are literal so the
; file stays dependency-free for every consumer.

%include "hal/net_layout.inc"

; --- Net / DHCP scalars (state.inc net block) ---
reserve_align 64
net_name_ptr:           resq 1
net_pci_id:             resd 1
net_rx_cur_len:         resd 1
net_tx_cur:             resd 1
net_up:                 resb 1
net_dhcp_ok:            resb 1
net_in_infer:           resb 1
dhcp_state:             resb 1
dhcp_bcast:             resb 1
reserve_align 8
net_mac:                resb 8
net_ip:                 resd 1
net_mask:               resd 1
net_gw:                 resd 1
net_ip_id:              resw 1
resw 1
dhcp_xid:               resd 1
dhcp_offered_ip:        resd 1
dhcp_server_ip:         resd 1
dhcp_offered_mask:      resd 1
dhcp_offered_gw:        resd 1
resd 1
net_pm_ticks:           resq 1
net_tsc_base:           resq 1
net_tsc_per_ms:         resq 1
net_rx_pkts:            resq 1
net_tx_pkts:            resq 1
; --- HTTP scalars ---
http_req_count:         resq 1
http_gen_fn:            resq 1
http_req_max_tokens:    resq 1
http_req_msg_count:     resq 1
http_msg_text_cur:      resq 1
http_req_stream:        resb 1
resb 3
http_utf8_len:          resd 1
http_gen_len:           resd 1
resd 1
http_gen_req:           resq 8
http_gen_stats:         resq 4
http_req_model:         resb 128
http_model_name:        resq 1
http_cur_tcb:           resq 1
http_outer_tcb:         resq 1
http_active_slot:       resd 1
g_http_cur_slot:        resd 1
g_http_gen_active:      resb 1
resb 3
g_http_nested:          resb 1
g_http_image:           resb 1
g_http_imgpos:          resq 1
g_http_imgpos_valid:    resb 1
g_wts2_present:         resb 1
g_http_defer_close:     resb 1
resb 7
http_aud_bptr:          resq 1
http_aud_blen:          resq 1
http_x_endpoint_ptr:    resq 1
http_x_endpoint_len:    resd 1
http_x_sha_ptr:         resq 1
http_x_sha_len:         resd 1
http_x_reset:           resb 1

; --- Small buffers ---
net_fmt_buf:            resb 64
http_json_key:          resb 64
http_json_val:          resb 64
net_arp_table:          resb 16 * 16
net_tcp_conns:          resb 32 * 64
net_arp_tx_buf:         resb 64
net_dhcp_buf:           resb 512
http_utf8_carry:        resb 512
http_hdr_buf:           resb 1024
http_sse_buf:           resb 2048
; --- Frame / packet / HTTP buffers ---
net_rx_frame_buf:       resb 2048
net_tx_frame_buf:       resb 2048
net_ip_tx_buf:          resb 2048
net_udp_tx_buf:         resb 2048
net_icmp_buf:           resb 2048
net_tcp_seg_buf:        resb 2048
http_msgs:              resb 64 * 24
http_msg_text_buf:      resb 16384
http_gen_buf:           resb 32768
http_resp_buf:          resb 131072   ; D7: 1h audio text ~60-100 KB (+ JSON escapes)
http_token:             resb 33       ; 32 hex digits + NUL, empty on entropy failure

; --- DMA rings and per-slot buffers (4 KiB aligned for identity DMA) ---
reserve_align 4096
net_rx_ring:            resb NET_RX_DESC_CNT * 16
net_tx_ring:            resb NET_TX_DESC_CNT * 16
net_rx_bufs:            resb NET_RX_DESC_CNT * NET_PKT_BUF_STRIDE
net_tx_bufs:            resb NET_TX_DESC_CNT * NET_PKT_BUF_STRIDE
%ifdef TCP_RX_BUF_CAP
net_tcp_rx_bufs:        resb TCP_MAX_CONNS * TCP_RX_BUF_CAP
%else
net_tcp_rx_bufs:        resb 32 * 1114112 ; TCP_MAX_CONNS * TCP_RX_BUF_CAP
%endif
net_tcp_tx_bufs:        resb 32 * 16384   ; TCP_MAX_CONNS * TCP_TX_BUF_CAP
; --- Agent / LLM scalars ---
agent_fam_ptr:          resq 1
agent_need_im_end:      resb 1
agent_tc_len:           resd 1
ag_coding_shown:        resb 1
ag_in_think:            resb 1
ag_step_http:           resb 1
ag_step_tools:          resb 1
ag_tc_found:            resb 1
ag_tc_state:            resb 1
ag_seg_done:            resb 1
ag_seg_mode:            resb 1
ag_seg_resume:          resb 1
resb 1
ag_seg_token:           resd 1
ag_tag_len:             resd 1
ag_out_cb:              resq 1
ag_out_ctx:             resq 1
ag_tot_prompt_toks:     resq 1
ag_tot_comp_toks:       resq 1
ag_final_tps10:         resq 1
ag_finish_reason:       resq 1
ag_tag_buf:             resb 32
llm_info_cur:           resb 128
llm_ops_table:          resq 14
q35_syspool_pa:         resq 1
q35_hud_metrics:        resb 128
q35_env:                resq 50

; --- Agent buffers ---
reserve_align 4096
agent_tok_ids:          resd 16384
reserve_align 4096
agent_tc_buf:           resb 32768
; --- Admin / mux / slot scalars ---
reserve_align 8
adm_path_slot:          resd 1
adm_slot_id:            resd 1
adm_ctx_max:            resq 1
adm_quota_bytes:        resq 1
adm_found:              resd 8
adm_endpoint_id:        resb 64
adm_model:              resb 128
adm_family:             resb 32
adm_input:              resb 1024
vram_page_bitmap:       resq 512
vram_page_owner:        resb 32768
slot_vram_used_pg:      resd 8
slot_vram_quota_pg:     resd 8
slot_va_off:            resq 8
mux_total_pages:        resq 1
mux_sys_va_off:         resq 1
mux_map_fn:             resq 1
mux_gmmu_ctx:           resq 1
mux_assign_scratch:     resw 32768
endpoint_slots:         resb 2560
mux_route_published_slot: resd 1
; --- Batched-generation (seqb) scalars ---
seqb_valid:             resb 1
seqb_started:           resb 1
seqb_done:              resb 1
m2_tlb_dirty:           resb 1
resb 4
seqb_tcb:               resq 1
seqb_max_tokens:        resq 1
seqb_generated:         resq 1
seqb_prompt_total:      resq 1
seqb_msg_count:         resq 1
seqb_gen_len:           resd 1
seqb_utf8_len:          resd 1
seqb_last_token:        resd 1
resd 1
seqb_batched:           resb 1
seqb_defer:             resb 1
resb 7
seqb_posA:              resq 1
seqb_posB:              resq 1
seqb_cur_tok:           resq 1
seqb_bat_nextA:         resd 1
resd 3
seqb_bat_ids:           resd 2
seqb_bat_out:           resd 2

; --- round23 gated dispatch counter (net/http_admin.inc post_guard) ---
db2_disp:               resq 1

; --- Batched-generation buffers ---
reserve_align 4096
seqb_msgs:              resb 64 * 24
seqb_req:               resb 40
reserve_align 4096
seqb_ids:               resd 4096
seqb_gen_buf:           resb 32768
; --- Nested-generation save area + SHA scratch ---
nested_scalars:         resq 32
reserve_align 4096
nested_save_tokids:     resd 16384
reserve_align 8
nested_save_tcbuf:      resb 32768
nested_save_genbuf:     resb 32768
nested_save_msgs:       resb 64 * 24
reserve_align 8
sha_h:                  resd 8
sha_w:                  resd 64
sha_out:                resb 65
resb 7

; --- Call-target / scratch stubs (bmnet mock never executes them) ---
K_AGENT_SYS_PROMPT_LEN: resb 64
agent_http_generate:    resb 64
agent_run_steps:        resb 64
chat_fam_emit_asst_open: resb 64
chat_fam_emit_turn:     resb 64
http_tools_allowed:     resb 64
k_agent_sys_prompt:     resb 64
