# Runbook: agregar una arquitectura nueva (rapido y seguro)

Checklist operativa para sumar un modelo/arquitectura a gpu-mux y servirla
desde Ring-0. Las lecciones duras (por que) viven en
`skills/baremetal-arch-adaptation/SKILL.md` (secciones citadas como [skill]).
Este doc es el orden de trabajo: que archivo tocar, que comando correr,
que verificar antes de avanzar. Experiencia base: Granite-Docling texto +
vision y Cohere Transcribe 2.0.

## 0. Preflight (sandbox)

- Rama por slice: `feat/<arch>-<slice>` desde `main`. Commitea temprano.
- Disco: `df -h ~` debe tener >=8G libres (ISO cap 3G en juego). Nada de
  GGUFs intermedios acumulados; borra al regenerar.
- Venv host: `~/venv-g` (numpy/safetensors, sin torch: streaming siempre).
- Leé la seccion de la skill del arquetipo mas cercano (decoder denso,
  encoder-only, multimodal) antes de codear.

## 1. Decidi la forma de despliegue (budget primero)

| Forma | Cuando | Costo |
|---|---|---|
| `primary` (slot0) | unico modelo del ISO o modalidad principal | GGUF en superblock slot0 |
| `wts2` (slot3) | segundo modelo chat alternando con primary | reparse por switch (P2b) |
| `vision/blob` (slot4) | encoder/multimodal o blob generico (WAV test) | vis_pipeline / blob-read de engine |
| coresid (slot5) | 3 modelos residentes chico (Q4_K) | requiere lanes Q4_K + dispatch propio |

Presupuestos duros (medir antes de codear):
- ISO total <= 3 GiB (plantilla unica en Proxmox). Q8_0 ~1B/1B params;
  Q4_K ~0.55B/1B si no entra (ver paths coresid en build de `gpu-mux-coresid`).
- VRAM 24G (RTX 3090): pesos residentes o swap DMA por switch (P2c).
- Syspool coherente 64 MiB TOTAL: cada alloc nuevo (2|8|16) suma. Hace la
  tabla de allocs con dims MAXIMAS (cap de entrada), nunca con dims del
  primer request (overflow probado en subsampler Cohere: allocar al cap).

## 2. Converter offline (safetensors -> GGUF)

Patron: `tests/convert_granite_docling.py` / `tests/convert_cohere_asr.py`.

1. Streaming por tensor (safetensors lazy slices), nunca cargar el modelo.
2. Folds verificables contra la implementacion de referencia (HF):
   - BatchNorm -> conv (eps del checkpoint, bit-exact).
   - Escalas residuales/embedding/attention dentro de las matrices
     (ej. Granite: emb x12, residual x0.22, q x1/sqrt(d)); documenta cada
     fold en el header del converter con cita de fuente.
   - Frontend precomputado (mel_fb, ventana) se embebe como tensor F32:
     nada de construir filterbanks en ASM.
   - Twiddles FFT exactos f32 como tensor (`fft_tw`), no trig en Ring-0.
   - Tablas que el engine no puede derivar (pos2d sinusoidal, etc.) se
     computan en el converter y se bakean como tensor.
3. Quantizacion: Q8_0 por defecto. K de cada GEMM: pad a multiplo de 1024
   con bloques cero O split-K en engine (decidi por tamano ISO: pad infla;
   split-K slices de 1024 con row_stride del K original [skill GEMV ABI]).
4. Metadata GGUF completa: arquitectura, dims (hidden/layers/heads/kv/
   inter/vocab), rope theta, rms eps, ids especiales. El engine lee eos
   de `tokenizer.ggml.eos_token_id` (no hardcodear: Granite eos != im_end
   costo un bug). Tokenizer: tokens/types/merges embebidos (detok en ASM
   camina el GGUF; ojo: longitudes de clave exactas, byte tokens <0xXX>,
   `▁` -> espacio si aplica).
5. Nombres de tensor estables y documentados en el converter (el engine
   busca por nombre exacto: `enc.<i>.<suffix>`, `dec.<j>.<suffix>`).
   Dims GGUF = [padded_K, rows]; F32 2D van al reves.
6. Validator host: `tests/validate_<arch>_gguf.py` (dequant vs fuente:
   error relativo medio, folds bit-exact donde aplica, offsets contiguos,
   shapes contra config).

## 3. Referencia host numerica (antes de tocar ASM)

- `tests/ref_<arch>_<stage>.py`: forward numpy puro desde el GGUF (no
  desde safetensors: valida converter+engine a la vez), por etapas.
- Goldens por stage con tolerancia explicita: few f32 ULP para paths
  CPU/elementwise (reducciones paralelas GEMV dan rel ~1e-5, NO bit-exact;
  checksums exactos solo intra-engine).
- Audio/imagen sintetica deterministica (LCG senado en kernel) para que
  host y Ring-0 comparen la MISMA entrada (patron `ref_cohere_hw.py`).

## 4. Parser + gates en engine

Archivo: `00-engine/baremetal/qwen35/bm_qwen35_main.asm` (gg_parse_at).

1. Arch string nueva aceptada + flags `is_<arch>` (use_imma/kv_half segun
   corresponda). Discrimina kernels por flag, NUNCA por `[r13+Z]==0`
   (bug real: qwen35 sin attn_gate.weight caia en kernel plain).
2. Limites del parser [skill]: max 3 dims por tensor (convs 4D se declaran
   3D), offsets data_base-relativos, SPECIAL_ID tolerante.
3. Publica info en `bm_llm_get_info` (LLM_INFO_TOK_EOS etc.) y refresca el
   snapshot al cruzar de arquitectura (`llm_hal_refresh_info` tras switch).
4. Si el arquetipo es decoder denso nuevo: reusar path qwen/granite con
   flags; si es encoder-only o multimodal: entry propio (ver paso 6).

## 5. Frontend y kernels, por slice verificable

Orden que funciono (Cohere/Granite): frontend -> subsampler/patchify ->
bloque 0 completo -> loop de bloques -> salida/decoder. Cada slice:
host ref primero, dumps Ring-0 despues, valores a few ULP.

- CPU donde es barato y exacto (conv chicas, atencion T bajito, norms,
  softmax, log-mel): loops ASM simples, sin kernel nuevo.
- Kernel SM86 nuevo solo si el volumen lo exige. Verificar con sass_emu
  ANTES de HW: `00-engine/kernels/sm86/qwen35-moe/tests/test_<k>_emu.py`
  (patron test_attn_seq_emu.py; cargar kernels.o: ver PORT_STATUS.md).
- ABI GEMV y reglas de buffers: [skill GEMV ABI + Buffers GPU].
  Resumen: GPU escribe solo a allocs coherentes 2|8|16 (nunca BSS);
  X stride=K, Y stride=M; K multiplo de 1024 o split-K.
- Estado de loop SIEMPRE en memoria (contadores en globales, recargar
  tras cada launch/flush/CE): los helpers clobbean registros.
- Dumps de debug: `eng_hex32` (preserva todo) + `bm_emit_ser`; jamas
  `sys_write_str` entre un call y el store de su resultado; jamas print
  entre un cmp y su salto; saves de registros vivos alrededor de prints
  en handlers [skill]. Gatear dumps con env+384.
- Allocs de trabajo: tamano al CAP de entrada (samples/pixeles maximos),
  una sola vez en init (patron ss_start); dims por request se recalculan
  desde el count real (cadena de valid-lengths: ceil((L-1)/2)+1 por stage).

## 6. Entry point de la modalidad

Para modalidades no-chat (audio, vision):

1. Entry `*_entry` en el engine: despues del parser (`.gg_done` salta
   ahi si `is_<arch>`), corre el pipeline completo y:
   - path boot: tras producir, llama ENV_NET_INIT (+200) y ENV_OS_RUN
     (+216) — ESE es el contexto de red probado; despues restaura rsp
     desde `[bm_saved_rsp]` + pops del entry loader. NO volver al shell
     loader: su net_poll post-EBS muere (TX parado).
   - path handler: ret pelado (la request HTTP sigue en curso).
2. Publica el contrato en `q35_env` (slots fijos, ver state.inc):
   ptrs de buffers (audio/texto), caps, trigger, count, entry VA,
   flag de modalidad (+360 para cohere fast-path). El loader solo
   pushea parametros y dispara; el engine limpia triggers.
3. Fast-path en `os_main_run` (loader, solo si la modalidad ES el SO):
   si flag presente, registrar handler, anunciar ARP, loop net_poll
   pelado (saltear smoke test, WM, banner: rompen el contexto).

## 7. Exposicion HTTP

- Handler sincrono en el loader que llama al entry por env y responde
  JSON simple (`http_buf_puts` + escape + `http_send_simple`).
- Path OpenAI estandar primero (audio: `POST /v1/audio/transcriptions`
  multipart; imagen: `image_url` data-URL). `model` en JSON es el
  selector primario de slot; `X-Endpoint-Id` solo fallback legacy.
- OJO caps: `TCP_RX_BUF_CAP` (net/tcp_layout.inc) limita TODO body
  (audio 96KiB historico, imagen 512x512 b64 ~1.05MB): dimensionar al
  caso maximo y verificar auth con cap nuevo (401s viejos eran artefacto).
- Long-form (audio de horas): el engine rechaza por cap; el patron es
  windowing del lado cliente (ventana+overlap, `X-Audio-Reset`, joiner
  por prefijo/sufijo de palabras en engine, acumulador de sesion).

## 8. Multi-modelo (segundo modelo en el mismo ISO)

- Medio correcto probado: re-parse por switch (P2b) + blobs residentes
  en VRAM (P2c): el engine stagea RAM->VRAM en init (CE rapido en
  contexto engine; jamas en contexto loader, 0.84MB/s medido).
- Checklist ctx switch [skill]: salvar/restaurar TODO global de grafo
  por contexto (dec_tot_cnt/dec_fwd_cnt/stat_ptrs/position/dec_long/
  dec_linked/pools). RAM live de pesos = 0 en steady state (P2c).
- Alternancia verificada: ep-a -> ep-b -> ep-a con respuestas distintas
  correctas (probe_b / probe_d por `model`).

## 9. Build, pack, transfer

Build (sandbox, `00-engine/baremetal`):
- `touch qwen35/bm_qwen35_main.asm` (make puede perder cambios en .inc)
- `make qwen35/build/qwen35_bm.bin`
- `nasm -Wall -Werror -DQWEN35_ENGINE -DGPU_TARGET_GA10X -f bin loader.asm -o build/BOOTX64_QWEN35.EFI`
- Requiere `build/manifest.inc` + `build/ga102_blobs.inc` (regenerar:
  extract_ga102_blobs.py; manifest: receta en memoria del proyecto,
  el MODEL .asmbin esta ausente en sandbox por diseno).
Gates temporales para HW (debug/batched): sed de knobs en
`drivers/nvidia_ga10x/ga10x_qwen35.inc` (+384 diag, +392 batched,
+400 variante) -> build -> REVERTIR (git checkout) siempre antes de commit.

Pack: `bash qwen35/pack_iso.sh <primary.gguf> <iso> <EFI> <gsp> <ple|""> <wts2|""> <vis/blob|"">`.
Transferencia minima: solo el EFI (~1MB) por ssh pipe + `/root/update_efi.sh`
en Proxmox (xorriso+mtools, preserva cola GGUF en 104MiB); verificar
sha256 en ambos lados. ISO completo solo si cambia layout/blob.
Templates Proxmox: nunca >3GiB total por ISO; dejar UN template final
gpumux-full.iso (dual) + los de prueba historicos.

## 10. Verificacion HW (<test-vm>, RTX 3090 GPU2)

Recrear EXACTO (si no, el bring-up GSP parece colgado):
1. `qm stop <vmid>` si corre; `qm set <vmid> --ide2 local:iso/<iso>,media=cdrom`
2. `rm -f /root/gpumux-m4-serial.log`
3. `qm start <vmid>`
4. Drain persistente ANTES del probe:
   `setsid python3 -u /root/serial_drain.py > /root/drain_run.log 2>&1 < /dev/null &`
   (muere al desconectar: RELANZAR tras cada stop/start; sin reader el
   guest se cuelga en polling de serial y la NET nunca sube)
5. Probe segun modalidad: `probe_b.py` (chats), `probe_batch2.py`
   (pair batched), audio/image probes en /root. `pkill -f <patron>`
   por ssh se mata a si mismo: patron con bracket o `pkill -x`.
Criterios en orden (no saltear): dumps por stage vs host ref ->
SINGLE correcto (~5s, texto real) -> recien entonces pair/multimodal.
Flakes conocidos de boot ~15-20% (DMA hang, BAR0 ffffffff tras
destroy+create, colision DHCP): reintentar mismo ISO antes de tocar codigo.
<prod-vm> NO se toca nunca (GPU reservada, corre con 3 GPU).

## 11. Cierre del slice

- Tests host del area verdes (refs del arquetipo + validate + emu si
  hubo kernel nuevo + `make gpumux-verify` si se toco loader/hal).
- Commit por slice con: que stage, contra que ref, numeros HW
  (dt chats, tok/s, tamano GGUF/ISO).
- Push verificado con `git ls-remote origin <rama>` (los clones locales
  pushean al repo local: no creer "pusheada" sin ls-remote).
- Actualiza esta skill (leccion nueva en 2-4 lineas) y el estado en
  `docs/MULTI_MODEL_BATCHING.md` / roadmap si aplica.

## 12. Indice de pitfalls caros (detalle en la skill)

- mov vs lea en seqtab structs (contenido usado como puntero -> #PF).
- `[simbolo+reg]` en loader relocalizado = disp32 absoluto: lea base primero.
- rdi leftover entre emits (head_b): setear inputs explicito en cada emit.
- VRAM VA leida por CPU = #PF: CE-copy a sysmem antes de argmax CPU.
- Loader `[q35_env]` deref de campo 0 corrompe el GGUF (lea, no mov).
- Fragilidad SKED primer fetch de contenido recien streameado: streams
  con verify+retry (bake_decode_pool) y resubmit de una pasada en
  submit_and_wait; submits DEC a pools re-streameados en contexto HTTP
  stalean pese a resubmit: usar path dinamico ahi.
- `g_http_gen_active` sticky y pins TCP: ver [skill] eviction/pinning.
- Sandbox disco 94-97%: limpiar artefactos build (ISO duplicados en
  Proxmox primero, verificar sha256) antes de construir.
