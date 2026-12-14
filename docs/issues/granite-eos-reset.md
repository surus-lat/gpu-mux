# Granite text endpoint never terminates: chat resets after ~39 s (eos not detected)

Status: OPEN — tracked locally 2026-12-13. GitHub issue creation pending
token renewal (sandbox + host gh both 401); file this verbatim when auth works.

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
