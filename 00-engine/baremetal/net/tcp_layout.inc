%define TCP_LISTEN_PORT     8080
%define TCP_MAX_CONNS       32
%define TCP_TCB_SIZE        64
%define TCP_RX_BUF_CAP      1114112     ; 1.0625 MiB per connection (multi-turn JSON + <=2.5s WAV + 512x512 PPM image_url b64 ~1.05 MB)
; Cap rationale (host analysis, 2026-12-21): every size check is symbolic wrt this
; constant - RX_LEN <= CAP (http_openai.inc:3017), Content-Length <= CAP -
; hdr_end (:3192-3203, 413 on overflow), auth is length-based only (:3237-3260,
; Bearer + 32 hex vs http_token). Only size-coupled effect: per-connection BSS
; pool (state.inc:422 = TCP_MAX_CONNS * CAP; stride tcp.inc:33) = 34 MiB here,
; ~48 MiB at a 1.5 MiB cap. The all-401 run seen with 1.5 MiB is therefore a
; bss-growth side effect (image window), not a parse/auth break; 1114112 fits
; the 512x512 PPM b64 (~1.05 MB) with margin. Keep.
%define TCP_TX_BUF_CAP      16384       ; 16 KiB sliding TX retransmit window
%define TCP_MSS             1400        ; safe max payload per TX segment

; TCP states
%define TCP_CLOSED          0
%define TCP_SYN_RCVD        1
%define TCP_ESTABLISHED     2
%define TCP_CLOSE_WAIT      3
%define TCP_FIN_WAIT_1      4
%define TCP_FIN_WAIT_2      5
%define TCP_LAST_ACK        6

; TCP wire flag bits
%define TCP_FIN             0x01
%define TCP_SYN             0x02
%define TCP_RST             0x04
%define TCP_PSH             0x08
%define TCP_ACK             0x10

; TCB internal flags (offset +1)
%define TCB_F_HTTP_DONE     0x01
%define TCB_F_FIN_SENT      0x02
%define TCB_F_CONT_SENT     0x04

; TCB struct layout (64 bytes per slot):
%define TCB_STATE           0           ; db
%define TCB_FLAGS           1           ; db
%define TCB_RPORT           2           ; dw (HBO)
%define TCB_RIP             4           ; dd (NBO)
%define TCB_SND_UNA         8           ; dd (HBO)
%define TCB_SND_NXT         12          ; dd (HBO)
%define TCB_RCV_NXT         16          ; dd (HBO)
%define TCB_SND_WND         20          ; dd (HBO)
%define TCB_RX_LEN          24          ; dd
%define TCB_LAST_MS         28          ; dd
%define TCB_TX_UNACKED      32          ; dd
%define TCB_RTX_MS          36          ; dd
%define TCB_RTX_CNT         40          ; dd
%define TCB_FIN_MS          44          ; dd
%define TCB_RX_PTR          48          ; dq
%define TCB_TX_PTR          56          ; dq
