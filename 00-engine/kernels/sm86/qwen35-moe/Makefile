BASE := ../dense
SHARED := ../../../../shared
BUILD := build
ASM := nasm $(ASMFLAGS) -Werror -f elf64 -I./ -I$(BUILD)/ -I../../../runtime/http-server/ -I$(BASE)/ -I$(SHARED)/
DISASM ?= nvdisasm
OBJS := $(addprefix $(BUILD)/,main.o kernels.o nvrm.o math.o syscalls.o tokenizer.o pretok.o)
.PHONY: all verify clean
all: $(BUILD)/qwen35
clean:
	rm -rf $(BUILD)
$(BUILD):
	mkdir -p $@
$(BUILD)/main.o: main.asm $(wildcard *.inc) gguf_qwen35.asm $(wildcard host_*.asm) | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/q8_imma.inc: base_kernels/kernels_prefill_sm86.asm Makefile | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "3:" || $$4 == "5:" || $$4 == "5A2:" || $$4 == "5B:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print }' $< > $@
$(BUILD)/decode_quant.inc: base_kernels/kernels_q4k_dp4a_sm86.asm Makefile | $(BUILD)
	awk '/^; KERNEL / { keep = ($$3 == "1:" || $$3 == "6:") } /^%macro EMIT_Q4K_DP4A_COMPUTE/ { macro = 1 } /^%macro EMIT_Q6K_DP4A_LD_A/ { keep = 1 } keep || macro { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print } /^%endmacro/ { macro = 0 }' $< > $@
$(BUILD)/kernels.o: kernels.asm $(BUILD)/decode_quant.inc kernels_dp4a.asm $(BUILD)/q8_imma.inc kernels_decode.asm kernels_prefill.asm kernels_attention.asm kernels_qwen4.asm sass_qwen35_ext.inc $(BASE)/sass_sm86.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/nvrm.o: $(BASE)/nvrm.asm $(BASE)/nvrm_consts.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	(cd $(SHARED) && nasm $(ASMFLAGS) -Werror -f elf64 -o $(CURDIR)/$@ pretok.asm)
$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/qwen35: $(OBJS)
	ld -static -nostdlib -z noexecstack -o $@ $^
# The engine linked against the tracing NVRM (../../../tools/trace), which
# records its launch stream without a GPU.
$(BUILD)/trace_nvrm.o: ../../../tools/trace/trace_nvrm.asm | $(BUILD)
	nasm -Werror -f elf64 -o $@ $<
$(BUILD)/qwen35-trace: $(BUILD)/trace_nvrm.o $(OBJS)
	ld -static -nostdlib -z noexecstack -z muldefs -o $@ $^
ifneq (,$(filter -DQ4_MIXED,$(SASS_DEFINES)))
ifneq (,$(filter -DPAGED_KV,$(SASS_DEFINES)))
ifeq (,$(wildcard kv_cover.inc))
$(error PAGED_KV needs the demand-backed KV implementation; omit it for eager allocation)
endif
endif
SCHED := ../../../runtime/scheduler
$(BUILD)/main.o: $(SCHED)/scheduler_abi.inc
$(BUILD)/qwen35 $(BUILD)/qwen35-trace: $(BUILD)/scheduler.o
$(BUILD)/scheduler.o: $(SCHED)/scheduler.asm $(wildcard $(SCHED)/*.inc) | $(BUILD)
	nasm -Werror -f elf64 -I$(SCHED)/ -o $@ $<
endif
ifneq (,$(filter -DQ4_BATCH_HEAD,$(SASS_DEFINES)))
ifeq (,$(shell grep -l 'k_gemm_q6_k_q8_1_b2' base_kernels/kernels_q4k_dp4a_sm86.asm))
$(error Q4_BATCH_HEAD needs the two-row Q6_K kernel; omit it for chained decode)
endif
endif
SLOT_OBJS := $(BUILD)/slot-scheduler.o $(BUILD)/syscalls.o
.PHONY: test-slot-prompt
test-slot-prompt:
	$(MAKE) BUILD=$(BUILD)/turn SASS_DEFINES="-DQ4_MIXED -DQ4_HTTP" $(BUILD)/turn/slot-prompt $(BUILD)/turn/qwen35-trace
	PYTHONPATH=tests python3 -B -c "from pathlib import Path; from test_model import fixture; fixture(Path('$(BUILD)/turn/slot.gguf'), (12,12,13))"
	$(BUILD)/turn/slot-prompt $(BUILD)/turn/slot.gguf

$(BUILD)/slot-prompt: tests/slot_prompt.asm $(BUILD)/qwen35
	$(ASM) -o $@.o $<
	ld -static -nostdlib -z noexecstack -e check_slot_prompt -o $@ $@.o $(filter-out $(BUILD)/main.o,$(OBJS)) $(BUILD)/scheduler.o

.PHONY: test-kv-blocks
test-kv-blocks: test-slots
	$(MAKE) BUILD=$(BUILD)/demand SASS_DEFINES="-DQ4_MIXED -DQ4_HTTP -DPAGED_KV -DSERVE_REPLAY" all
	nasm -Werror -f elf64 -o $(BUILD)/kv-blocks.o tests/test_kv_blocks.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/kv-blocks $(BUILD)/kv-blocks.o
	$(BUILD)/kv-blocks
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -o $(BUILD)/slot-oom.o tests/slot_oom.asm
	ld -static -nostdlib -z noexecstack -e oom_start -o $(BUILD)/slot-oom $(BUILD)/slot-oom.o $(SLOT_OBJS)
	python3 -B tests/test_slot_oom.py $(BUILD)/slot-oom

.PHONY: test-slot-radix
test-decode-checks: test-slot-radix
test-slot-radix: test-slots
	@if $(ASM) -DQ4_MIXED -DQ4_BLOCKS -DQ4_RADIX -DQ4_SLOT_ASYNC -o $(BUILD)/radix-async.o main.asm 2>$(BUILD)/radix-async.err; then \
	    echo "unexpectedly accepted Q4_RADIX with Q4_SLOT_ASYNC"; exit 1; \
	fi
	grep -q 'Q4_RADIX requires synchronous decode; omit Q4_SLOT_ASYNC' $(BUILD)/radix-async.err
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -o $(BUILD)/cold.o tests/slot_radix.asm
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -DQ4_RADIX -o $(BUILD)/warm.o tests/slot_radix.asm
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -DQ4_RADIX -DNO_SNAPSHOT -o $(BUILD)/none.o tests/slot_radix.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/cold $(BUILD)/cold.o $(SLOT_OBJS)
	ld -static -nostdlib -z noexecstack -o $(BUILD)/warm $(BUILD)/warm.o $(SLOT_OBJS)
	ld -static -nostdlib -z noexecstack -o $(BUILD)/none $(BUILD)/none.o $(SLOT_OBJS)
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -DQ4_RADIX -DFULL_CHUNK -DQ4_POOL_BLOCKS=3 -o $(BUILD)/tight.o tests/slot_radix.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/tight $(BUILD)/tight.o $(SLOT_OBJS)
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -DQ4_RADIX -DFULL_CHUNK -DQ4_POOL_BLOCKS=9 -o $(BUILD)/indexed.o tests/slot_radix.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/indexed $(BUILD)/indexed.o $(SLOT_OBJS)
	python3 -B tests/test_slot_radix.py $(BUILD)/cold $(BUILD)/warm $(BUILD)/none $(BUILD)/tight $(BUILD)/indexed
	$(MAKE) BUILD=$(BUILD)/hot-engine SASS_DEFINES="-DQ4_MIXED -DQ4_BLOCKS -DQ4_RADIX -DQ4_RADIX_HOT" $(BUILD)/hot-engine/main.o
	nasm -Werror -f elf64 -DQ4_RADIX -DQ4_RADIX_HOT -I../../../runtime/http-server/ -o $(BUILD)/hot.o tests/slot_radix.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/hot $(BUILD)/hot.o $(SLOT_OBJS)
	python3 -B tests/test_radix_hot.py $(BUILD)/warm $(BUILD)/hot

.PHONY: test-slot-replay
test-slot-replay: test-slots
	nasm -Werror -f elf64 -DTRACE_TURNS -I../../../runtime/http-server/ -o $(BUILD)/slot-base.o tests/slot_http.asm
	nasm -Werror -f elf64 -DTRACE_TURNS -DSERVE_REPLAY -I../../../runtime/http-server/ -o $(BUILD)/slot-replay.o tests/slot_http.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/slot-base $(BUILD)/slot-base.o $(SLOT_OBJS)
	ld -static -nostdlib -z noexecstack -o $(BUILD)/slot-replay $(BUILD)/slot-replay.o $(SLOT_OBJS)
	python3 -B tests/test_slot_replay.py $(BUILD)/slot-base $(BUILD)/slot-replay

.PHONY: test-slots
test-slots: $(BUILD)/syscalls.o | $(BUILD)
	cd ../../../runtime/scheduler && nasm -Werror -f elf64 -o $(abspath $(BUILD))/slot-scheduler.o scheduler.asm
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -o $(BUILD)/slot-fixture.o tests/slot_http.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/slot-fixture $(BUILD)/slot-fixture.o $(SLOT_OBJS)
	python3 -B tests/test_slot_stream.py $(BUILD)/slot-fixture
	python3 -B tests/test_slot_errors.py $(BUILD)/slot-fixture
	python3 -B tests/test_multi_slots.py $(BUILD)/slot-fixture
	nasm -Werror -f elf64 -DQ4_BUDGET -DTRACE_CHUNKS -I../../../runtime/http-server/ -o $(BUILD)/slot-budget.o tests/slot_http.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/slot-budget $(BUILD)/slot-budget.o $(SLOT_OBJS)
	python3 -B tests/test_slot_budget.py $(BUILD)/slot-budget
	nasm -Werror -f elf64 -DQ4_ADAPTIVE -DTRACE_CHUNKS -I../../../runtime/http-server/ -o $(BUILD)/slot-adaptive.o tests/slot_http.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/slot-adaptive $(BUILD)/slot-adaptive.o $(SLOT_OBJS)
	python3 -B tests/test_slot_adaptive.py $(BUILD)/slot-adaptive
ifneq (,$(wildcard kv_cover.inc))
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -o $(BUILD)/slot-kv.o tests/test_slot_kv.asm
	ld -static -nostdlib -z noexecstack -e check_slot_kv -o $(BUILD)/slot-kv $(BUILD)/slot-kv.o $(SLOT_OBJS)
	$(BUILD)/slot-kv
endif

.PHONY: test-slot-async
test-decode-checks: test-slot-async
test-slot-async: test-slots
	nasm -Werror -f elf64 -DQ4_SLOT_ASYNC -I../../../runtime/http-server/ -o $(BUILD)/slot-async.o tests/slot_http.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/slot-async $(BUILD)/slot-async.o $(SLOT_OBJS)
	python3 -B tests/test_slot_async.py $(BUILD)/slot-async
	python3 -B tests/test_multi_slots.py $(BUILD)/slot-async
	$(MAKE) BUILD=$(BUILD)/async SASS_DEFINES="-DQ4_MIXED -DQ4_HTTP -DQ4_SLOT_ASYNC" $(BUILD)/async/main.o

verify: $(BUILD)/qwen35
	objcopy -O binary -j .rodata $(BUILD)/kernels.o $(BUILD)/sm86.bin
	$(DISASM) -b SM86 $(BUILD)/sm86.bin >$(BUILD)/sm86.dis
	python3 tests/verify_sass.py $(BUILD)/sm86.bin $(BUILD)/sm86.dis
	! readelf -l $(BUILD)/qwen35 | grep INTERP
	wc -c $(BUILD)/sm86.bin $(BUILD)/qwen35
.PHONY: test-emu test-gguf-ple
test-emu:
	$(MAKE) -C ../dense build/kernels_sm86.o
	python3 -B -m unittest -v tests/test_sass_emu.py

$(BUILD)/kernels.o: iq4_walk.inc
ifeq ($(findstring -DSASS_SM120,$(SASS_DEFINES)),)
test-emu: test-iq4-walk
endif
.PHONY: test-iq4-walk
test-iq4-walk: test_dir = $(BUILD)/iq4-walk
test-iq4-walk:
	$(MAKE) BUILD=$(test_dir) SASS_DEFINES="-DQ4_MOE_WALK" $(test_dir)/qwen35
	python3 -B tests/test_iq4_walk.py $(test_dir)/kernels.o

.PHONY: test-gguf-ple
test-gguf-ple: tests/test_gguf_ple.asm gguf_qwen35.asm | $(BUILD)
	$(ASM) -o $(BUILD)/gguf-ple.o $<
	ld -z noexecstack $(BUILD)/gguf-ple.o -o $(BUILD)/gguf-ple
	timeout 10 $(BUILD)/gguf-ple
GPU ?= 0
.PHONY: test-max-seq-hint
test-max-seq-hint: $(BUILD)/qwen35
	python3 tests/test_max_seq_hint.py $(BUILD)/qwen35 "$(MODEL)" --gpu $(GPU) $(if $(PLE),--ple-gguf "$(PLE)")
