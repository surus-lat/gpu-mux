Ported verbatim from alesha-pro/llm.asm @354005e (2026-12-15, per steering:
sass_emu is independent of Bloque 2 ordering).

Status: files vendored, NOT yet adapted/verified against this tree's
NASM-assembled SM86 kernels. sass_emu.Kernels.from_object expects an ELF
image readable by tools/sass-toolchain/images.py (NVCC-style cubin);
our kernels.o is NASM elf64 with raw SASS bytes in .text. Adaptation
task: write a loader shim mapping sass_begin..sass_end + kernel symbols
from build/kernels.o (or build/qwen35_bm.elf) into the emulator, then
golden-test k_silu / k_vit_* / GEMV kernels vs hardware dumps.
test_sass_emu.py upstream tests SM120 text path (needs nvdisasm, absent).
