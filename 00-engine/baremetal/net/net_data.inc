; ============================================================================
; net/net_data.inc - Read-Only Strings & Protocol Constants for Bare-Metal Net
; ============================================================================

k_eth_bcast:     db 0xff,0xff,0xff,0xff,0xff,0xff
k_net_no_nic:    db `NET: no supported NIC initialized (offline mode)\r\n`,0
k_net_dhcp_start: db `NET: running DHCPv4...\r\n`,0
k_net_offline:   db `NET: OFFLINE (no NIC)\r\n`,0
k_net_st0:       db `NET: [`,0
k_net_st_mac:    db `] MAC=`,0
k_net_st_link:   db ` link=`,0
k_net_up:        db `UP`,0
k_net_down:      db `DOWN`,0
k_net_st_ip:     db `NET: http://`,0
k_net_st_port:   db `:8080/  GW=`,0
k_net_st_gw:     db ``,0
k_net_dhcp_tag:  db ` (DHCP)`,0
k_net_stat_tag:  db ` (STATIC)`,0
k_net_st_rx:     db `NET: rx_pkts=`,0
k_net_st_tx:     db ` tx_pkts=`,0
k_net_st_http:   db ` http_reqs=`,0
c_net:           db `net`,0

; HUD Card 5 Network Line strings
k_hud_net_lbl:   db `NET  : `,0
k_hud_net_off:   db `OFFLINE (no NIC)`,0
k_hud_net_p8080: db `:8080 [`,0
k_hud_net_rb:    db `]`,0

; Left chat pane LAN activity log strings
k_lan_log0:      db `[LAN `,0
k_lan_log1:      db `] POST /v1/chat/completions -> `,0
k_lan_log2:      db ` tok @ `,0
k_lan_log3:      db ` tok/s`,0
k_db2_disp:      db `DB2DISP `,0
k_db2_ent:       db `DB2ENT `,0
k_db2_reg:       db `DB2REG `,0
k_db2_prp:       db `DB2PRP `,0

; HTTP routing & header tokens
k_hdr_separators: dq 0xfc00930400000000, 0x2800000038000001 ; ()<>@,;: backslash quote /[]?={}
k_hdr_host:      db "host:"
k_hdr_host_len equ $ - k_hdr_host
k_hdr_auth:      db "authorization:"
k_hdr_auth_len equ $ - k_hdr_auth
k_hdr_transfer:  db "transfer-encoding:"
k_hdr_transfer_len equ $ - k_hdr_transfer
k_bearer:        db "Bearer ",0
k_expect_100:    db "100-continue",0
k_hex_digits:    db "0123456789abcdef"
k_net_token:     db "NET: Bearer ",0
k_net_no_token:  db "NET: Hardware entropy unavailable; protected routes disabled",0
k_p_preview:     db "/preview",0
k_hdr_cl:        db `content-length:`
k_hdr_cl_len equ $ - k_hdr_cl
k_hdr_ct:        db `content-type:`
k_hdr_ct_len equ $ - k_hdr_ct
k_hdr_expect:    db `expect:`
k_hdr_expect_len equ $ - k_hdr_expect
k_m_get:         db `GET`,0
k_m_post:        db `POST`,0
k_m_options:     db `OPTIONS`,0
k_p_root:        db `/`,0
k_p_index:       db `/index.html`,0
k_p_health:      db `/health`,0
k_p_models:      db `/v1/models`,0
k_image_url: db 'image_url'
k_img_b64mark: db 'base64,'
k_p_chat:        db `/v1/chat/completions`,0
k_hndbgG:        db "GEN len=",0
k_hndbgT:        db " tok=",0
k_hndbgW:        db " w8=",0
k_hdW:           db " W=",0
k_hdX:           db " W1=",0
k_hdP:           db " P1=",0
k_hdD:           db " DP=",0
k_hdE:           db " EMB=",0
k_hdQ:           db " Q2=",0
k_hdR:           db " Q3=",0
k_hdS:           db " SP=",0
k_hdT:           db " Q3B=",0
k_hdF:           db " Q4=",0
k_hdN:           db " NW=",0
k_hdM:           db " SNV=",0
k_hdD2:          db " D2=",0
k_hndbgH:        db "HEAD tok=",0
k_hndbgD:        db "EOSDBG tok=",0
k_hndbgS: db 'STEP_EOS ',0
k_hndbgS2: db 'FINALL ',0
k_hndbgS3: db 'GENRET fin=',0
k_hndbgS4: db 'JSONB ',0
k_hndbgS5: db 'SEND ',0
k_hndbgE:        db " eos=",0
k_hndbgF:        db " imend=",0
k_hd1:           db "PRE b2t=",0
k_hd2:           db " ht=",0
k_hd3:           db " mk=",0
k_hd4:           db "POST b2t=",0
k_p_apps_pre:    db `/apps/`,0

; JSON keys
k_jk_stream:     db `stream`,0
k_jk_max_tokens: db `max_tokens`,0
k_jk_max_comp:   db `max_completion_tokens`,0
k_jk_messages:   db `messages`,0
k_jk_role:       db `role`,0
k_jk_content:    db `content`,0
k_jk_text:       db `text`,0
k_jr_system:     db `system`,0
k_jr_assistant:  db `assistant`,0

; HTTP headers & status lines
k_http_100:      db `HTTP/1.1 100 Continue\r\n\r\n`
K_HTTP_100_LEN   equ ($ - k_http_100)
k_http_200:      db `HTTP/1.1 200 OK\r\n`,0
k_http_400:      db `HTTP/1.1 400 Bad Request\r\n`,0
k_http_401:      db `HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Bearer\r\n`,0
k_http_404:      db `HTTP/1.1 404 Not Found\r\n`,0
k_http_413:      db `HTTP/1.1 413 Payload Too Large\r\n`,0
k_http_415:      db `HTTP/1.1 415 Unsupported Media Type\r\n`,0
k_http_503:      db `HTTP/1.1 503 Service Unavailable\r\n`,0
k_http_ct_hdr:   db `Content-Type: `,0
k_ct_json:       db `application/json`,0
k_ct_sandbox:    db `text/html; charset=utf-8\r\nContent-Security-Policy: sandbox; default-src 'none'; style-src 'unsafe-inline'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'`,0
k_ct_html:       db `text/html; charset=utf-8`,0
k_http_crlf:     db `\r\n`,0
%ifdef CORS_ALLOW_ANY
k_http_close_cl: db `Access-Control-Allow-Origin: *\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nConnection: close\r\nContent-Length: `,0
%else
k_http_close_cl: db `Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nConnection: close\r\nContent-Length: `,0
%endif
k_http_hdr_end:  db `\r\n\r\n`,0

%ifdef CORS_ALLOW_ANY
k_http_204_opts: db `HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nContent-Length: 0\r\nConnection: close\r\n\r\n`
%else
k_http_204_opts: db `HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\n\r\n`
%endif
K_HTTP_204_OPTS_LEN equ ($ - k_http_204_opts)

%ifdef CORS_ALLOW_ANY
k_http_sse_hdr:  db `HTTP/1.1 200 OK\r\nAccess-Control-Allow-Origin: *\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n`
%else
k_http_sse_hdr:  db `HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n`
%endif
K_HTTP_SSE_HDR_LEN equ ($ - k_http_sse_hdr)

; Static & dynamic JSON responses & fragments
k_models_0:      db `{"object":"list","data":[{"id":"`,0
k_models_1:      db `","object":"model","created":1735689600,"owned_by":"llm.asm"}]}`,0
k_models_def:    db `qwen3.5-35b-a3b`,0
k_models_json:   db `{"object":"list","data":[{"id":"qwen3.5-35b-a3b","object":"model","created":1735689600,"owned_by":"llm.asm"}]}`
K_MODELS_JSON_LEN equ ($ - k_models_json)

k_err_badreq:    db `{"error":{"message":"Bad HTTP request","type":"invalid_request_error"}}`
K_ERR_BADREQ_LEN equ ($ - k_err_badreq)
k_err_badjson:   db `{"error":{"message":"Invalid JSON or empty messages array","type":"invalid_request_error"}}`
K_ERR_BADJSON_LEN equ ($ - k_err_badjson)
k_err_notfound:  db `{"error":{"message":"Not found","type":"not_found"}}`
K_ERR_NOTFOUND_LEN equ ($ - k_err_notfound)
k_err_large:     db `{"error":{"message":"Request exceeds 24 KiB receive buffer","type":"invalid_request_error"}}`
K_ERR_LARGE_LEN  equ ($ - k_err_large)
k_err_ct:        db `{"error":{"message":"Content-Type must be application/json","type":"invalid_request_error"}}`
K_ERR_CT_LEN     equ ($ - k_err_ct)
k_err_noeng:     db `{"error":{"message":"Inference engine not loaded","type":"server_error"}}`
K_ERR_NOENG_LEN  equ ($ - k_err_noeng)

k_health:        db '{"status":"ok"}'
K_HEALTH_LEN equ $ - k_health
k_err_auth:      db '{"error":"Bearer token required"}'
K_ERR_AUTH_LEN equ $ - k_err_auth

; SSE chunks (dynamic model name injected between _a and _b)
k_sse_pre_a:     db `data: {"id":"chatcmpl-asm","object":"chat.completion.chunk","model":"`,0
k_sse_pre_b:     db `","choices":[{"index":0,"delta":{"content":"`,0
k_sse_post:      db `"},"finish_reason":null}]}\n\n`,0

k_sse_done_a:    db `data: {"id":"chatcmpl-asm","object":"chat.completion.chunk","model":"`,0
k_sse_done_stop_b: db `","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n`,0
k_sse_done_len_b:  db `","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n`,0

; Non-streaming OpenAI chat.completion JSON fragments
k_db2_out:       db "DB2OUT ",0
k_cmpl_0a:       db `{"id":"chatcmpl-asm","object":"chat.completion","created":1735689600,"model":"`,0
k_cmpl_0b:       db `","choices":[{"index":0,"message":{"role":"assistant","content":"`,0
k_cmpl_1:        db `"},"finish_reason":"`,0
k_fin_stop:      db `stop`,0
k_fin_length:    db `length`,0
k_cmpl_2:        db `"}],"usage":{"prompt_tokens":`,0
k_cmpl_3:        db `,"completion_tokens":`,0
k_cmpl_4:        db `,"total_tokens":`,0
k_cmpl_5:        db `}}`,0

; --- gpu-mux M1: admin + multimodal routes, headers, status lines, JSON ---
k_m_put:         db `PUT`,0
k_m_delete:      db `DELETE`,0
k_p_admin_status: db `/admin/status`,0
k_p_admin_endpoints: db `/admin/endpoints`,0
k_p_admin_slots_pre: db `/admin/slots/`,0
k_p_admin_eps_pre: db `/admin/endpoints/`,0
k_p_weights:     db `/weights`,0
k_p_embeddings:  db `/v1/embeddings`,0
k_p_asr:         db `/v1/audio/transcriptions`,0
; --- P4 audio endpoint (Agent C): multipart parse tokens + serial dump tags ---
k_boundary:      db "boundary=",0
k_boundary_len   equ 9
k_filename:      db "filename=",0
k_filename_len   equ 9
k_mp_model:      db 'name="model"',0
k_mp_model_len   equ 12
k_aud_m_coh:     db "CohereLabs/cohere-transcribe-2.0",0
k_aud_m_alias:   db "cohere-asr",0
k_aud_m_ep:      db "ep-cohere",0
k_hdAU:          db "AU ",0
k_dbgW1:      db "W1 ",0
k_dbgW2:      db "W2 ",0
k_dbgLP:      db "LP ",0
k_dbgBM:      db "BM ",0
k_hdAUsp:        db " ",0
k_p_tts:         db `/v1/audio/speech`,0
k_p_images:      db `/v1/images/generations`,0
k_p_ocr:         db `/v1/ocr`,0
k_hdr_x_ep:      db "x-endpoint-id:"
k_hdr_x_ep_len   equ $ - k_hdr_x_ep
k_hdr_x_sha:     db "x-expected-sha256:"
k_hdr_x_sha_len  equ $ - k_hdr_x_sha
k_hdr_x_reset:   db "x-audio-reset:"
k_hdr_x_reset_len equ $ - k_hdr_x_reset
k_http_201:      db `HTTP/1.1 201 Created\r\n`,0
k_http_409:      db `HTTP/1.1 409 Conflict\r\n`,0
k_http_422:      db `HTTP/1.1 422 Unprocessable Entity\r\n`,0
k_http_507:      db `HTTP/1.1 507 Insufficient Storage\r\n`,0
k_err_dup:       db `{"error":{"message":"Duplicate endpoint_id","type":"conflict"}}`
K_ERR_DUP_LEN    equ ($ - k_err_dup)
k_err_noslot:    db `{"error":{"message":"No free endpoint slot","type":"conflict"}}`
K_ERR_NOSLOT_LEN equ ($ - k_err_noslot)
k_err_state409:  db `{"error":{"message":"Slot state conflict","type":"conflict"}}`
K_ERR_STATE409_LEN equ ($ - k_err_state409)
k_err_insufficient: db `{"error":{"message":"Insufficient free 2 MiB VRAM pages","type":"insufficient_storage"}}`
K_ERR_INSUFFICIENT_LEN equ ($ - k_err_insufficient)
k_err_badquota:  db `{"error":{"message":"Invalid vram_quota_bytes or weights (magic, size, sha256)","type":"invalid_request_error"}}`
K_ERR_BADQUOTA_LEN equ ($ - k_err_badquota)
k_err_nomodel:   db `{"error":{"message":"model_not_found","type":"model_not_found"}}`
K_ERR_NOMODEL_LEN equ ($ - k_err_nomodel)
k_err_loading:   db `{"error":{"message":"slot_loading","type":"server_error"}}`
k_err_aud:       db `{"error":{"message":"Audio request must be multipart WAV, PCM16 mono 16 kHz","type":"invalid_request_error"}}`
K_ERR_AUD_LEN    equ ($ - k_err_aud)
k_err_audy:      db `{"error":{"message":"audio engine not ready","type":"server_error"}}`
K_ERR_AUDY_LEN   equ ($ - k_err_audy)
k_aud_json0:     db `{"text":"`,0
k_aud_json1:     db `"}`,0
K_ERR_LOADING_LEN equ ($ - k_err_loading)
k_err_modality:  db `{"error":{"message":"modality_not_bound","type":"server_error"}}`
K_ERR_MODALITY_LEN equ ($ - k_err_modality)
k_jk_endpoint_id: db `endpoint_id`,0
k_jk_model:      db `model`,0
k_jk_family:     db `family`,0
k_jk_quota:      db `vram_quota_bytes`,0
k_jk_ctxmax:     db `ctx_max`,0
k_jk_slotid:     db `slot_id`,0
k_jk_input:      db `input`,0
k_st_free:       db `FREE`,0
k_st_allocated:  db `ALLOCATED`,0
k_st_loading:    db `LOADING`,0
k_st_ready:      db `READY`,0
k_st_error:      db `ERROR`,0
k_st_unknown:    db `UNKNOWN`,0
k_comma:         db `,`,0
k_adm_s0:        db `{"lease_id":"gpumux-ring0","engine_id":"gpu-mux-ring0","gpu_model":"GA102","page_size_bytes":2097152,"total_pages_2mb":`,0
k_adm_s1:        db `,"system_pages_2mb":`,0
k_adm_s2:        db `,"free_pages_2mb":`,0
k_adm_s3:        db `,"max_slots":8,"slots":[`,0
k_adm_s4:        db `]}`,0
k_slot_0:        db `{"slot_id":`,0
k_slot_1:        db `,"state":"`,0
k_slot_2:        db `","endpoint_id":"`,0
k_slot_3:        db `","model":"`,0
k_slot_4:        db `","vram_quota_bytes":`,0
k_slot_5:        db `,"vram_used_bytes":`,0
k_slot_6:        db `,"ctx_pos":`,0
k_slot_7:        db `,"ctx_max":`,0
k_slot_8:        db `,"active_requests":0}`,0
k_del_0:         db `{"slot_id":`,0
k_del_1:         db `,"state":"FREE","freed_pages":`,0
k_del_2:         db `}`,0
k_models_dyn_0:  db `{"object":"list","data":[`,0
k_models_dyn_1:  db `{"id":"`,0
k_models_dyn_2:  db `","object":"model","created":1735689600,"owned_by":"gpu-mux"}`,0
k_models_dyn_3:  db `]}`,0
k_emb_0:         db `{"object":"list","data":[{"object":"embedding","embedding":[`,0
k_emb_mid:       db `],"index":0}],"model":"`,0
k_emb_1:         db `","usage":{"prompt_tokens":`,0
k_emb_2:         db `,"total_tokens":`,0
k_emb_3:         db `}}`,0
