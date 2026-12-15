Ported verbatim from alesha-pro/llm.asm @354005e (2026-12-15, per steering:
sass_emu is independent of Bloque 2 ordering).

Status 2026-12-15: ADAPTED + smoke-verified on this tree.
`Kernels.from_object('00-engine/baremetal/qwen35/build/kernels.o', arch='SM86')`
loads 136 kernels (images.py read_image handles our NASM elf64 .rodata
sass_begin..sass_end layout directly). Golden test: k_silu in emulator vs
numpy silu max abs diff 5e-7 (8 samples incl. negatives/extremes).
Usage: sys.path += 00-engine/kernels/sm86/qwen35-moe/tests +
00-engine/tools/sass-toolchain; k.launch(name, grid=(gx,gy,gz), block=N,
params=struct.pack('<QQQQQ', ...) at PARAM_BASE 0x160, mem=Memory()).
Remaining adaptation: golden tests for Cohere kernels (k_gemv_*, attn
helpers) as they land; SM120 text path (test_sass_emu.py) needs nvdisasm
(absent on sandbox) and is not used here.
