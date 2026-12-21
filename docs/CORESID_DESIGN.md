# CORESID — texto + audio co-residentes en un ISO ≤ 3 GB (FASE 1)

Estado: FASE 1 (evidencia numérica + diseño de dispatch; sin loader code).
Rama: `feat/coresid-2026-12-20`. Host: sandbox `~/gpu-mux-coresid`.

## 1. Pregunta

¿Cabe en un ISO ≤ 3 GB — Granite-text + Cohere ASR + Qwen3.5-0.8B en quants
chicos — con degradación aceptable contra Q8?

Respuesta: **SÍ** — entra todo en 2.68 GiB (§2) con degradación medida y
aceptable (§3: relrms 0.071/0.072 vs Q8, acuerdo greedy 9/12 + tokens
idénticos en Cohere). Fase 2: dispatch §5, archivos §6.

## 2. Blobs y presupuesto

| Blob | Bytes | GiB | Quant | Origen |
|---|---|---|---|---|
| Granite-Docling-text q4_k | 1,036,428,576 | 0.965 | Q4_K (type 12), BF16→Q4_K directo | `tests/convert_granite_docling.py q4k` |
| CohereTranscribe2 q4_k | 1,203,814,400 | 1.121 | Q4_K, BF16→Q4_K directo | `tests/convert_cohere_asr.py … q4k` |
| Qwen3.5-0.8B Q4_K_M unfused | 532,517,120 | 0.496 | mixto Q4_K/Q5_K/Q6_K (public, imatrix) | `unsloth/Qwen3.5-0.8B-GGUF` + `unfuse_gguf.py` |
| base/system (kernels, boot, ISO overhead) | 109,051,696 (104 MiB) | 0.102 | — | ISO template |
| **Total ISO** | **2,881,811,792** | **2.684** | | **≤ 3.0 GB ✓ — entran los tres, sin variantes** |

Convención: Q8_0 = 34 B / 32 pesos (8.5 bpw); Q4_K = 144 B / 256 pesos (4.5 bpw) → ratio ~0.53.
Variante de contingencia (si un blob degradara demasiado): caer Qwen a Q4_K_M
fused-sin-unfuse no cambia bytes; la palanca real es Granite-text en Q4_K
(0.965 GiB) ya medida — no hay segunda opción más chica sin perder modelo.

## 3. Degradación vs Q8

- relerr (Q4_K vs Q8_0, `tests/relerr_q4_vs_q8.py`, 512 blobs/tensor muestreados):
  **Granite relrms 0.0712**, **Cohere relrms 0.0723** (por tensor ~0.07; métrica
  compuesta final-file-vs-Q8-file, incluye el error propio del Q8).
- Acuerdo greedy (numpy refs, mismo prompt):
  - Granite (12 pasos): Q8 `[262, 23501, 374, 264, 5780, 430, 649, 2804, 9256, 323, 29217, 13]`
    vs Q4_K `[262, 23501, 374, 264, 5780, 430, 649, 2804, 9256, 430, 1397, 264]`
    → **9/12 tokens iguales** ("…tasks and calculations." vs "…tasks that require a");
    divergencia en el paso 10, continuación coherente en ambos.
  - Cohere (early-stop EOS): `GENIDS [13764, 3]` idénticos en Q8 y Q4_K (señal
    sintética 1 s, test débil pero argmax estable: márgenes 11.0→10.3 y 13.2→12.3).
- Comparación con la línea preserve (`feat/coresid-b067-preserve` @5521530,
  requant Q8→Q4_K): Granite 1,173,439,776 B / Cohere 1,212,203,008 B /
  Qwen 574,856,192 B, relrms ~0.21 vs Q8, ISO 2.86 GiB (sha512 d595d029…).
  Nuestra ruta BF16→Q4_K (un solo paso de quant): 1,036,428,576 /
  1,203,814,400 / 532,517,120 B → blobs ~0.18 GiB más chicos, ISO 2.68 GiB
  y relrms ~3× menores (bases distintas: la suya mide el error de requant,
  la nuestra el compuesto file-vs-file; en ambas métricas gana un solo paso).

## 4. Soporte de engine por rol (VERIFICADO en código)

- Q4_K type 12 admitido por el loader (`gg_matrix_formats`), dispatch por
  `quant_class` en prompt+decode (commits 51e32b4, 0ae7da1); embeddings con
  kernel dedicado `k_embed_q4_k`.
- Cohere: gemv retargeted a Q4_K (5521530: `coh_gq4` flag, stride `(K/256)*144`,
  splitk slices 576 B, `k_gemv_q4k_1w` 48 regs).
- Qwen: `unfuse_gguf.py` parte `attn_qkv_gate` / `ssm_beta_alpha` (320→320, splits=0:
  los nombres ya casan con el engine); quant mixto por tensor lo absorbe el
  dispatch por tipo.
- `general.file_type`: 7 = Q8_0, 14 = Q4_K(M), 15 = Q4_K_M (qwen public).

## 5. Diseño de dispatch (sin loader code)

**Endpoints y slots.** Slot 0 = text base (qwen35, boot actual). Granite-text
en un slot de text; Cohere en slot 5 (regiones de env +400/+408 de 81394ce /
5521530: +384 wcache gate, +392 batched gate, flags gq4). Router:
`/v1/audio/transcriptions` (multipart, path nueva) → slot audio;
`/v1/chat/completions` & cía → slots de text; resolución por
`X-Endpoint-Id` y fallback por campo `model` (BAREMETAL_APPLIANCE_SPEC E.2).

**Superblock / VRAM.** Pesos residentes por slot (patrón P2c de
MULTI_MODEL_BATCHING: headers-only ~15 MB, pointer swap ≈ 0 ms, staging CE
ISO→VRAM ~1–3 s al boot). `slot_ctx_t` por slot (SPEC C.2), ventana VA
`SLOT_VA_BASE(slot)` (64 GiB por slot) — la colisión de VA fija `0x400000`
se resuelve con bridges PIC (SPEC C.1).

**Colisiones de estado global.** `gpu_ops_table`/`llm_ops_table` singletons y
`http_gen_fn` único → vtables con `slot_ctx_ptr` como primer argumento
(SPEC C.2) + router único que despacha por endpoint; KV/scheduler arenas por
slot (`sb_*` Fase 2). Estado de audio vive en las env slots de Cohere, no en
las de text: sin sharing de mutables.

**VRAM (referencia RTX 3090 24 GB).** Pesos Q4_K ≈ 2.7 GB total + KV
(Granite 0.79 MB/tok; Cohere dec 16 KB/tok + cross-KV por utterance, encoder
KV-free; Qwen paged arena) + activaciones + reserve 768 MB → entra con
margen. Q4_K reduce a la mitad los pesos vs Q8 → más headroom de KV por quota.

**Switching text↔audio.** Ambos residentes: pointer swap, sin recarga.
Conciencia de honestidad: ejecución serializada/interleaved ≠ decode
concurrente (MULTI_MODEL_BATCHING).

## 6. Archivos de Fase 2

- `net/http_openai.inc`: path audio + multipart + router por slot.
- Bridge de endpoint Cohere (ops enc + ops dec, PIC) y wiring de env slots.
- Script de pack ISO (sizes + sha, superblock slots).
- Regresión de acuerdo: los `ref_*` numpy como checks (umbral relerr + match de tokens).
- Vision tower de Granite: blob aparte (patrón P2b/P2c), fuera de FASE 1.

## 7. Riesgos

- Disco sandbox 94%: housekeeping de blobs tmp post-armado; conservar refs Q8 para comparación.
- Veredicto de degradación: **SÍ viable, degradación aceptable** — relrms 0.0712/0.0723 vs Q8 (contra ~0.21 de la línea requant-preserve), acuerdo greedy 9/12 en Granite y tokens idénticos en Cohere (§3).
- Qwen Q4_K_M es imatrix-calibrated (unsloth): se consume tal cual; su degradación vs Q8-unfused se mide en su propia línea, no se rehace acá.