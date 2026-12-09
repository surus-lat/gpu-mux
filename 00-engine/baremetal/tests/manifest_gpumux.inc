; tests/manifest_gpumux.inc - stub manifest for GPUMUX_OS diskless builds.
; Same entry shape as tests/fixtures.py output (dd magic+crc, dq len,
; UTF-16 name, align 8 x2) but zero-length: GPUMUX_OS never loads these
; payloads (no MODEL.DAT / ASMLGGUF scan at boot; weights arrive later via
; PUT /admin/slots/{id}/weights or virtio-blk).
    dd 0x4c4d5341, 0x00000000
    dq 0
    dw __utf16__(`MODEL.DAT`),0
    align 8, db 0
    dd 0x464c457f, 0x00000000
    dq 0
    dw __utf16__(`GSP.DAT`),0
    align 8, db 0
