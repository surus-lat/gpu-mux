; tests/ga102_blobs_gpumux.inc - stub R610 GA102 blobs for GPUMUX_OS builds.
; GPUMUX_OS boots diskless without the NVIDIA MIT bindata extraction step
; (tests/extract_ga102_blobs.py needs the open-gpu-kernel-modules tree).
; Symbols mirror the generated build/ga102_blobs.inc contract so
; drivers/nvidia_ga10x/ga10x_m1.inc assembles unchanged. All sizes are 0:
; M1/M2 GPU bring-up paths stay inert in GPUMUX_OS until M4 (real RTX 3090),
; at which point the full BOOTX64_QWEN35.EFI build with real blobs is used.
BOOTER_LOAD_SIZE equ 0
BOOTER_LOAD_CODE_OFF equ 0
BOOTER_LOAD_IMEM_SIZE equ 0
BOOTER_LOAD_DATA_OFF equ 0
BOOTER_LOAD_DMEM_SIZE equ 0
BOOTER_LOAD_PATCH_LOC equ 0
BOOTER_LOAD_SIG_DMEM equ 0
BOOTER_LOAD_ENG_MASK equ 0
BOOTER_LOAD_UCODE_ID equ 0
BOOTER_LOAD_NUM_SIGS equ 1
BOOTER_LOAD_SIG_SIZE equ 1
GSPRM_BOOT_SIZE equ 0
GSPRM_BOOT_APP_VER equ 0
GSPRM_BOOT_MANIFEST_OFF equ 0
GSPRM_BOOT_DATA_OFF equ 0
GSPRM_BOOT_CODE_OFF equ 0
align 4096, db 0
ga102_booter_load_img: db 0
align 16, db 0
ga102_booter_load_sigs: db 0
align 4096, db 0
ga102_gsp_rm_boot_img: db 0
