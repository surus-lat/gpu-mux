# R22 bisect — veredictos HW (2026-12-24)

Rama `feat/batched-stall-fix22` @ c1a2b38, EFIs GATES V1/V2/V3, <test-vm>, ISO batched (Granite Docling Q8), `probe_batch2.py` BMAX=250.

Criterio de paso: DB2BAT>0 en smoke + SINGLE_A ~5s con texto real + pair ambos 200. **Ninguna variante pasa.**

## A — V1 forward-only bakeado (sha ac6612ac)
- Smoke limpio: DB2BAT x4 correctos (289/c6, 289/187a1); demo 101 tok/s.
- HTTP SINGLE_A: ConnectionReset, DB2STL x2, 2 logs POST -> 2 tok, net muerta (ARP fail).

## B — V2 +head_b + argmax CPU (sha 2b6ed5fe)
- DB2BAT=0, DB2STL=4: cero winners en toda la corrida.
- SINGLE_A 200/230.3s todo newlines; PAIR: A 200/0.5s compl=1 `\n`, B 200/110.7s newlines; SINGLE_C 200/85.9s newlines.
- Serial: `HEAD tok=c6` (el head_b emite el winner newline 198).
- Por la regla del bisect (DB2STL>0): **head_b envenena la cadena bakeada**.

## C — V3 +argmax2 GPU (sha 44fa1e58)
- Bake sano: `DB2CHK 00000289000000c6` (winners de smoke correctos) + `DB2BAK 0000010f` (271 steps).
- DB2STL x4 en seqs 0xd-0x10 consecutivos (los primeros steps HTTP).
- SINGLE_A ConnectionReset, 1 log POST -> 2 tok @ 1.0 tok/s. Sin pair (probe murió antes).

## Lectura
1. **head_b descartado como culpable del reset HTTP**: B nunca produce un winner (bake roto) pero tampoco resettea la net; A y C, con bake correcto, resettean igual. El reset HTTP es independiente de la variante de argmax.
2. **El wedge aparece en el primer step HTTP-driveado con bake sano**: el grafo bakeado funciona en smoke standalone pero va stale en la primera pasada por el path HTTP.
3. **Hipótesis top (no root-causeada): doble dispatch / seqb espurio.** El log `POST /v1/chat/completions` sale de `http_log_chat_done` con 4 call sites: la ruta non-stream normal (http_openai.inc L1627) y dos colas de `http_seqb_body` (L2538/L2812) que cierran `seqb_tcb`. Un SINGLE_A sin partner no debería disparar ninguna cola seqb; los 2 logs de A implican que el mismo request completó dos veces. Mecanismo candidato: el TCB se re-oferta tras el RST, la segunda pasada ve `g_http_gen_active=1` y toma la nested admission (L3384-3398) -> registro seqb contra sí mismo -> completion espuria. El pin de `http_outer_tcb` en `http_seqb_batched_register` ("TCP idle eviction RSTs A mid-generation (seen on HW)") apunta al mismo problema de pinning.

## Siguiente paso sugerido
Root-causear el primer step HTTP stale (poner db2_dbg en el path HTTP, no solo alrededor de smoke) y el doble dispatch (contador de dispatches por TCB antes/después del RST).