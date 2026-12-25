# 08-lfm2 — LFM2-24B-A2B inference engine (tandem.cpp-style MoE offload)
#
#   make            AVX2+FMA build  -> build/lfm2-asm
#   make AVX1=1     AVX (SSE4.1) build for Sandy/Ivy Bridge -> build-avx1/lfm2-asm
#   make test       build + smoke-run against $LFM2_GGUF

NASM ?= nasm
LD   ?= ld
AVX1 ?= 0

ifeq ($(AVX1),1)
  OUT := build-avx1
else
  OUT := build
endif

ASMFLAGS := -Werror -f elf64 -I../shared -DAVX1=$(AVX1) -DSSE2=0
SHARED   := ../shared

.PHONY: all test clean

all: $(OUT)/lfm2-asm

$(OUT):
	mkdir -p $(OUT)

$(OUT)/main.o: main.asm model.asm $(SHARED)/constants.inc $(SHARED)/isa.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -o $@ main.asm

$(OUT)/model.o: model.asm gguf.asm $(SHARED)/constants.inc $(SHARED)/isa.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -I. -o $@ model.asm

$(OUT)/gguf.o: gguf.asm $(SHARED)/constants.inc $(SHARED)/sse2_compat.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -o $@ gguf.asm

$(OUT)/pool.o: pool.asm model.asm $(SHARED)/constants.inc $(SHARED)/isa.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -I. -o $@ pool.asm

$(OUT)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc $(SHARED)/sse2_compat.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -o $@ $(SHARED)/syscalls.asm

$(OUT)/lfm2-asm: $(OUT)/main.o $(OUT)/model.o $(OUT)/gguf.o $(OUT)/syscalls.o 	$(OUT)/q4k.o $(OUT)/q6k.o $(OUT)/ops.o $(OUT)/quant.o $(OUT)/pool.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

test: all
	@test -n "$(LFM2_GGUF)" || { echo 'set LFM2_GGUF=/path/to.gguf'; exit 1; }
	./$(OUT)/lfm2-asm "$(LFM2_GGUF)"

clean:
	rm -rf build build-avx1

$(OUT)/test_q4k.o: test_q4k.asm kernels/q4k.asm $(SHARED)/constants.inc $(SHARED)/isa.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -I. -o $@ test_q4k.asm

$(OUT)/q4k.o: kernels/q4k.asm $(SHARED)/constants.inc $(SHARED)/isa.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -I. -o $@ kernels/q4k.asm

$(OUT)/test_q4k: $(OUT)/test_q4k.o $(OUT)/q4k.o $(OUT)/syscalls.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

test-q4k: $(OUT)/test_q4k
	./$(OUT)/test_q4k /tmp/test_q4k.bin

$(OUT)/q6k.o: kernels/q6k.asm $(SHARED)/constants.inc $(SHARED)/isa.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -I. -o $@ kernels/q6k.asm

$(OUT)/test_q6k.o: test_q6k.asm $(SHARED)/constants.inc $(SHARED)/isa.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -I. -o $@ test_q6k.asm

$(OUT)/test_q6k: $(OUT)/test_q6k.o $(OUT)/q6k.o $(OUT)/syscalls.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

test-q6k: $(OUT)/test_q6k
	./$(OUT)/test_q6k /tmp/test_q6k.bin

$(OUT)/ops.o: kernels/ops.asm $(SHARED)/constants.inc $(SHARED)/isa.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -I. -o $@ kernels/ops.asm

$(OUT)/test_ops.o: test_ops.asm test_ops_data.inc $(SHARED)/constants.inc $(SHARED)/isa.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -I. -o $@ test_ops.asm

$(OUT)/test_ops: $(OUT)/test_ops.o $(OUT)/ops.o $(OUT)/syscalls.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

test-ops: $(OUT)/test_ops
	./$(OUT)/test_ops

$(OUT)/quant.o: kernels/quant.asm $(SHARED)/constants.inc $(SHARED)/isa.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -I. -o $@ kernels/quant.asm

$(OUT)/test_quant.o: test_quant.asm $(SHARED)/constants.inc $(SHARED)/isa.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -I. -o $@ test_quant.asm

$(OUT)/test_quant: $(OUT)/test_quant.o $(OUT)/quant.o $(OUT)/syscalls.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

test-quant: $(OUT)/test_quant tools/gen_test_quant.py
	python3 tools/gen_test_quant.py /tmp/test_quant.bin
	./$(OUT)/test_quant /tmp/test_quant.bin

$(OUT)/gpu.o: kernels/gpu.asm $(SHARED)/constants.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -I. -o $@ kernels/gpu.asm

$(OUT)/test_gpu.o: test_gpu.asm $(SHARED)/constants.inc $(SHARED)/isa.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -I. -o $@ test_gpu.asm

$(OUT)/test_gpu: $(OUT)/test_gpu.o $(OUT)/gpu.o $(OUT)/syscalls.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

test-gpu: $(OUT)/test_gpu
	./$(OUT)/test_gpu

$(OUT)/gpu_cap.o: gpu_cap.asm | $(OUT)
	$(NASM) $(ASMFLAGS) -I. -o $@ gpu_cap.asm

$(OUT)/test_gpu2.o: test_gpu2.asm $(SHARED)/constants.inc $(SHARED)/isa.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -I. -o $@ test_gpu2.asm

$(OUT)/test_gpu2: $(OUT)/test_gpu2.o $(OUT)/gpu_cap.o $(OUT)/gpu.o $(OUT)/syscalls.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

$(OUT)/test_gpu3.o: test_gpu3.asm kernels/gpu3_data.inc $(SHARED)/constants.inc $(SHARED)/isa.inc | $(OUT)
	$(NASM) $(ASMFLAGS) -I. -o $@ test_gpu3.asm

$(OUT)/test_gpu3: $(OUT)/test_gpu3.o $(OUT)/gpu.o $(OUT)/syscalls.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

test-gpu2: $(OUT)/test_gpu2
	./$(OUT)/test_gpu2

test-gpu3: $(OUT)/test_gpu3
	./$(OUT)/test_gpu3
