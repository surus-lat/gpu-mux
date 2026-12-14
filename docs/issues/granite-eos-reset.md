# Granite text endpoint never terminates: chat resets after ~39 s (eos not detected)

Status: RESOLVED 2026-12-14 (commits ed5ad9d, c007211, 0db57f5) — kept for history.

Root causes found (three stacked bugs):
1. Decode stop never compared granite eos 100257 (only im_end 100260) —
   fixed via LLM_INFO_TOK_EOS (gg_eos_id -> tok_eos -> llm_info 104).
2. imgpos write used `mov rax,[q35_env]` (deref of inline struct = GGUF_BASE),
   corrupting the primary GGUF header at +0x118 on every image request —
   fixed to `lea rax,[q35_env]`.
3. ep-a-after-ep-b: bm_ctx_switch did not save/restore dec_tot_cnt/dec_fwd_cnt
   per context (qwen 223 vs granite 197), so the decode release semaphore was
   patched into a zeroed slot after switch-back; plus TCP idle eviction closed
   the connection mid-generation. Fixed per-ctx counters + http_cur_tcb pinning
   in net_tcp_tick/tier3 + bounded wait in submit_decode_and_wait.

Verified on hardware (clean build): ep-a image-first 200, ep-a plain 200,
ep-b 42, ep-a-after-ep-b 200 dt=0.2-0.7s, alternating all 200. Dual template
sha256 681cc8a4... re-verified.

## Síntoma
Un chat no-streaming contra el endpoint granite (ep-a) nunca cierra la
respuesta: la conexión se resetea a los ~39 s (ConnectionResetError en
el probe). El guest queda vivo y el otro endpoint (qwen, ep-b) responde
perfecto después.

## Evidencia
- probe_b_run.log: CHAT_FAIL ep-a-alone ConnectionResetError(104) dt=39.2s
- Idéntico antes y después de los hooks de inyección de imagen (P3-2b):
  pre-existente, descarta la inyección como causa.
- Mismo patrón en template dual sin slot de visión (inyección inactiva).
- Boot ~46 s a HEALTH y ep-b '42' dt=0.1 s funcionan siempre.

## Impacto
- Bloquea la verificación end-to-end a nivel salida de la inyección de
  imagen en granite (no se puede leer la respuesta final).
- ep-a no es usable vía API no-streaming estándar.

## Hipótesis / fix probable
El loop de generación no reconoce el eos de granite (id 100257) como
condición de parada, o el handler no emite finish_reason/cierre para
este arch. Revisar la condición de stop en el decode loop y el mapeo
de eos por arquitectura (qwen funciona).
