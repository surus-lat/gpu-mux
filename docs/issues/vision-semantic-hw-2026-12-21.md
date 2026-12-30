# Vision semantica — probe HW 2026-12-21 (<test-vm>, rama feat/vision-semantic-2026-12-20)

- ISO de prueba: `gpumux-vision.iso` 2827747328 B (sha256 abajo), empaquetada en el
  clon con pack_iso.sh: text granite (arg1), EFI de la rama, GSP R610, vision (arg7).
- GSP: el manifest del build exige 84277400 B (`data.inc:246` payload size check);
  `gsp_ga10x.bin` (590, 73209840 B) bootkea con "Payload file size mismatch";
  `gsp_ga10x_610.bin` (84277400 B) bootkea limpio ("Loaded R610 ELF GSP.DAT").
- Cap RX 1114112 verificado en HW: /v1/models 200 con Bearer del boot; 401 solo con
  token de boot anterior (token por boot). El cap no rompe auth ni parseo (analisis
  en net/tcp_layout.inc: every size check symbolic wrt TCP_RX_BUF_CAP).
- Imagen 512x512 (PPM b64 1048596 B < cap): POST /v1/chat/completions sin campo
  `model` (slots FREE -> legacy single-engine; con model exacto -> 404, resolve_slot
  en net/http_admin.inc) -> 200 en 6.25 s (HELLO sc16 y200) y 6.08 s (doc 2 lineas),
  prompt_tokens=272, content "\n```". El path completo (RX grande -> b64 -> pipeline
  -> respuesta) ejecuta en HW; el OCR semantico diverge del ground truth host
  (EXPECTED doclang) -> pendiente dump VP/IMGFEAT vs numpy (protocolo paso 5).
- Boot degradado: tras el primer probe grande el loop HTTP cede (admin=000);
  boot fresco restaura 200. Anecdotico, sin causa raiz (cf. flush stalls nested).
- Host: tests/ref_vision_e2e.py con goldens (IMGFEAT row0 exactos vs registro
  2026-12-20; texto esperado = trace doclang).
