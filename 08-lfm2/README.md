# 08-lfm2 — LFM2-24B-A2B engine (tandem.cpp parity target)

Pure x86-64 NASM inference engine for `LiquidAI/LFM2-24B-A2B` GGUF, translating
the tandem.cpp MoE-offload architecture (`/home/projects/Sheraton/donors/tandem.cpp`)
into llm.asm. Zero libc, zero dependencies; mmap'd GGUF weights, quantized
activations, hot/cold expert residency tiers.

## Status

| Phase | Scope | State |
|---|---|---|
| 0 | NumPy oracle (`tools/lfm2_oracle.py`) | DONE — token-exact vs llama.cpp |
| 1 | GGUF loader (`gguf.asm`, `main.asm`) | DONE — parses real 14.4 GB GGUF |
| 2 | CPU engine: kernels + `model.asm` orchestrator | DONE (numerics) — full 40-layer forward runs; see parity below |
| 3 | Tandem parity: thread pool + expert GEMV | DONE — 1.8x speedup, bit-identical vs oracle; prefetch assessed negligible |
| 4 | GPU offload | 4a submit DONE; 4b replay DONE (`test_gpu2`); 4c own kernels STARTED — `test_gpu3` own shader BIT-EXACT |
| 5 | Prefill, sampling, chat | TODO |
| 6 | Validation + benchmarks + docs | TODO |

## Parity (AVX1 build, sheraton i7-3770S)

- pos0 logits: corr 0.99993 vs oracle, top-5 exact
- pos1 layer traces: all 40 layers corr 0.98-0.9999
- pos1 logits: corr 0.985, identical top-5 token set (near-tie argmax flips
  possible — Q8 activation drift, same numerics class as llama.cpp CPU)
- Speed: ~0.34 s/token decode (greedy, AVX1, expert GEMV on thread pool —
  1.8x vs the ~0.7 s/token serial path; bit-identical output)

## Cross-host verification (2026-12-24/25, see ../VERIFICATION.md)

- **ostf-digit (Ryzen 5 3500U, AVX2)**: `lfm2-asm` pos0 logits vs NumPy oracle
  corr **0.99993**, argmax + top-10 identical; `test-q4k`/`test-q6k`/
  `test-quant` PASS with max_diff=0.00; `test-ops` all err=0 except
  `sincos err=1` (pre-existing, identical on AVX1).
- **APU GPU probe (Radeon Vega gfx902)**: `test_gpu` PM4 `DMA_DATA` PASS —
  the `kernels/gpu.asm` ioctl path is GCN-generation portable; `test_gpu2`
  gfx803 replay faults the ring as expected and recovers via gfx ring reset
  in ~2 s with no display loss.
- **NASM 3.x note**: `test_*.asm` harnesses use `[rel sym+reg*scale]`, which
  NASM ≥3 rejects (not encodable — RIP-relative has no index). Kernels and
  `lfm2-asm` are unaffected. Fix pattern: `lea rax,[rel sym]` +
  `[rax+reg*scale]` (21 sites across test_gpu3/test_ops/test_q4k/test_q6k/
  test_quant). NASM 2.15 (sheraton) accepts them.
- **Render node**: `test_gpu*.asm` hardcode `/dev/dri/renderD129` (sheraton's
  dGPU). On hosts where the amdgpu render node is `renderD128`, patch the
  path string.
- **Test-vector generators** (`tools/gen_test_*.py`) hardcode the sheraton
  GGUF path; `lfm2_oracle.py` honors `LFM2_GGUF` env var.

## Architecture

- `model.asm` — full forward pass: embed -> 40 layers -> final rmsnorm ->
  tied-embedding logits. Per layer: rmsnorm -> (shortconv | attention) ->
  residual -> rmsnorm -> (dense FFN | MoE top-4 sigmoid+bias) -> residual.
- Attention (10 layers, idx 2,6,...,38): GQA 32q/8kv, per-(q,k) **global**
  rmsnorm over the whole head tensor (oracle semantics — NOT per-head),
  NeoX half-split RoPE (n_rot=32 of head_dim=64), KV cache 4096 ctx,
  scores/sqrt(64), stable softmax, weighted-V sum.
- Shortconv (30 layers): in_proj -> b*xv gate -> depth-3 causal conv
  (w[c*3+k], state in conv_buf) -> out_proj.
- MoE (layers 2-39): gate_inp logits -> sigmoid+bias -> top-4 stable
  normalize (floor 6.1e-5) -> per-expert gate/up silu*mul -> down ->
  weighted sum. Layers 0-1 dense FFN (11776).
- Activations: `quantize_q8` into actH/actG scratch; `gemv_q` dispatches
  GGUF type 12->Q4_K, 14->Q6_K, F32->gemv_f32. Embedding gather uses
  `dequant_q6k_row`.

## Verified facts (from GGUF + llama.cpp source)

- Arch `lfm2moe`: 40 layers, n_embd=2048, vocab=65536, tied embeddings
  (`token_embd.weight` Q6_K doubles as lm_head; `token_embd_norm.weight` F32
  is the final RMSNorm).
- Layer types (from `lfm2moe.attention.head_count_kv` array, 0 = conv):
  - layers 0-1: dense FFN (11776) + shortconv
  - layers 2-39 MoE: 64 experts top-4, expert_ffn=1536, sigmoid gating + bias
  - attention layers at idx 2,6,...,38 (10 total, GQA 32q/8kv, RoPE base 1e6)
  - shortconv layers: depth-3 causal conv + input gate, no recurrent state
- Quants present: F32, Q4_K (195 tensors), Q6_K (26 tensors). No IQ formats.
- `*.scale` / `*.input_scale` tensors are tandem.cpp MoE-cache metadata
  (TENSOR_NOT_REQUIRED) — ignored by this engine.
- add_bos_token=true, bos=1 `<|startoftext|>`, eos=7.

## Layout

- `gguf.asm` — name-indexed GGUF v2/v3 reader (mmap, meta+tensor records).
  Record stride 72 B; meta stride 48 B. API: `gguf_load/find/meta/tensor/free`.
- `model.asm` — orchestrator: `lfm2_init(path)`, `lfm2_step(token,pos)->argmax`,
  `lfm2_reset()`. Globals: `logits` (65536 f32), `g_trace`.
- `main.asm` — `_start`: `lfm2-asm <model.gguf> [prompt-token-ids...] [--dump]
  [--trace]`. Each arg is a prompt token (one step each); then 8 greedy
  decode steps. `--dump` writes 65536 f32 logits/step to fd 2;
  `--trace` writes per-layer `cur` (8192 B/layer/step) + attn internals
  (layer 2, pos 1) to fd 2.
- `kernels/q4k.asm`, `q6k.asm` — GGUF-native dot/gemv vs Q8 activations
  (AVX1 primary, AVX2 paths behind `%if`).
- `kernels/ops.asm` — f32_exp/log, sincos_f64, sigmoid, rmsnorm, rope,
  softmax, silu_mul, vec ops, gemv_f32, conv3.
- `kernels/quant.asm` — quantize_q8 (bit-exact vs oracle), dequant_q6k_row
  (bit-exact), f16_to_f32.
- `tools/lfm2_oracle.py` — NumPy decode oracle + GGUF reader; subcommands
  `decode`, `logits`, `trace`, `manifest`.
- `tools/lfm_trace.bin`-style comparisons: `trace` dumps (80,2048) f32 layer
  states; compare scripts inline in session history.

## Debugging traps (learned)

- `gguf_find` clobbers `r13`; `str_eq` clobbers `rax`/`rsi`; `write_u64`
  takes value in `rsi` not `rax`; `imul` has no 3-reg form; scale-16
  addressing `[rbx+r13*16]` not encodable — use byte offsets.
- Oracle q/k "per-head" norm is actually GLOBAL over the (n_head,head_dim)
  tensor — `np.mean(x*x)` spans all heads. See `gnorm_heads_f32`.
- eps must be loaded into `xmm0` before every `rmsnorm_f32`/`gnorm_heads_f32`
  call — kernel args in xmm regs don't survive intervening calls.
- Attention score scale is 1/sqrt(head_dim)=0.125 (`0x3e000000`), not 0.25.

## Conventions

- Follows repo style: `bits 64`, `default rel`, `-Werror`, shared/
  `syscalls.asm` + `constants.inc`, `isa.inc` VFMADD macros for AVX1=1.
- Quantized activations Q8_0 (fp16 scale + 32×i8 per block) like shared/
  `matmul.asm`; weights stay in native GGUF block format (Q4_K 144 B/256,
  Q6_K 210 B/256) — no re-quantization, mmap-streamable like tandem.cpp.

## Build & test

```sh
make            # AVX2 build -> build/lfm2-asm
make AVX1=1     # AVX1 build -> build-avx1/lfm2-asm (runs on sheraton)
make test-q4k test-q6k test-ops test-quant   # kernel unit tests (+AVX1=1)
make test-gpu test-gpu2 test-gpu3           # RX 580 gfx803 hardware tests

./build-avx1/lfm2-asm /path/to/LFM2-24B-A2B-Q4_K_M.gguf 1 --dump
python3 tools/lfm2_oracle.py logits --prompt-ids 1
```

## Oracle parity command

```sh
python3 tools/lfm2_oracle.py decode --tokens 42120 --n 1
# top5=[42120, 9259, 45133, 17289, 63113]  == llama.cpp logits_dumper
```

## GPU submit path (Phase 4a — verified on RX 580 / gfx803)

`kernels/gpu.asm` implements the whole amdgpu userspace submit sequence with
raw syscalls only — no libdrm, no libc. Proven end-to-end by `test_gpu`
(`make test-gpu`): allocates two GTT BOs, maps them into the GPU VA space,
builds a PM4 `DMA_DATA` fill IB by hand, submits it on a fresh context,
polls the fence, and reads back `dst[0] == 0x5afe0001` — `PASS`.

API (all return 0/-errno or a handle; negative = -errno):

- `gpu_open(path)` — openat O_RDWR|O_CLOEXEC
- `gpu_gem_create(fd, size, domains=2 GTT, flags)` — GEM_CREATE
- `gpu_bo_map(fd, handle, size)` — GEM_MMAPOFFSET + mmap MAP_SHARED
- `gpu_va_map(fd, handle, va, size)` — GEM_VA, flags hardcoded `0xE`
- `gpu_ctx_create(fd)` / `gpu_ctx_free(fd, ctx)` — CTX op 1/2
- `gpu_submit_ib(fd, ctx, ib_va, ib_bytes)` — CS submit, returns fence
- `gpu_wait(fd, ctx, fence, timeout_ms)` — WAIT_CS poll; `0`=done, `1`=busy

Hard-won constraints (full writeup: vGPU `docs/p4_ib_injection.md` P8):

- **GEM_VA flags must be exactly `0xE`** (READABLE|WRITEABLE|EXECUTABLE).
  Setting bit0 (`0xF`) maps "successfully" but the CP IB fetch faults
  (`VM_CONTEXT1_PROTECTION_FAULT`, TC1 read) -> ring timeout -> GPU reset.
- **WAIT_CS status is inverted vs intuition**: `0` = completed,
  `1` = still busy. Poll until 0 against an absolute CLOCK_MONOTONIC
  deadline.
- Kernel is **5.15 without CONFIG_DRM_AMDKFD** — KFD compute is unavailable;
  this DRM/PM4 path is the only GPU compute route on this box.
- Safe VA bands observed: `0x200000` (data), `0x3e000000` (IB), and the
  captured RADV range `0x1000_00000000+` all work when mapped `0xE`.
- Do NOT `modprobe -r amdgpu` after a GPU reset — known one-way wedge.

Still TODO for offload: gfx803 shader binaries for the LFM2 ops (Q4_K/Q6_K
GEMV, RMSNorm, shortconv, attention, MoE combine) — the plumbing is ready,
kernels are the remaining work.

## GPU captured-dispatch replay (Phase 4b — verified)

`test_gpu2` (`make test-gpu2`) uploads the 10 captured RADV buffers at their
original GPU VAs and submits the captured 2KB chain IB — prolog
INDIRECT_BUFFER, SET_SH_REG context, PGM_LO/RSRC, NUM_THREAD, USER_DATA,
DISPATCH_DIRECT — all through `kernels/gpu.asm` raw ioctls. Verifies all 256
output dwords == 2*i: `gpu2: BIT-EXACT — captured gfx803 dispatch executed`.

Blobs live in `gpu_cap/` (incbin'd by `gpu_cap.asm`); `cap_tab` is the
{va, blob, size} table in manifest.txt order. Check buffer = va
0x100080000 (the "double" shader output).

This proves real GCN shader execution from a static NASM binary.

## Own gfx803 kernels (Phase 4c — first kernel verified)

`test_gpu3` (`make test-gpu3`) runs a HAND-WRITTEN GCN kernel end-to-end:
`dbl` doubles 256 dwords (out[i]=in[i]*2), assembled by
`llvm-mc -triple=amdgcn -mcpu=gfx803`, embedded via `kernels/gpu3_data.inc`
(regenerate: `tools/gen_gpu3_ib.py`). Prints `BIT-EXACT` on both builds.

### Minimal self-contained dispatch recipe (verified, no syncs/DMA needed)

One work BO holds everything; VAs are arbitrary low-band:

    data@+0x0000  V#-SRD@+0x1000  code@+0x2000  prolog@+0x3000  IB@+0x4000

IB packet sequence (all PKT3):

    INDIRECT_BUFFER -> prolog_va, 104 dw        ; buf3 register-init state
    NOP pad (optional)
    SET_SH_REG 0x242 = srd_va                   ; COMPUTE_USER_DATA_2 -> s2:s3
    SET_SH_REG 0x20c = code_va >> 8             ; COMPUTE_PGM_LO = addr[31:8]
    SET_SH_REG 0x20d = code_va >> 32            ; COMPUTE_PGM_HI (prolog sets 0;
                                              ;   needed only for VA >= 4GB)
    SET_SH_REG 0x212 = {0x2c0040, 0x86}         ; PGM_RSRC1/2 (wave64 defaults)
    SET_SH_REG 0x215 = 0                        ; RESOURCE_LIMITS
    SET_SH_REG 0x207 = {64, 1, 1}               ; NUM_THREAD x/y/z (wave64)
    DISPATCH_DIRECT {x, y, z, initiator=0x45}

Kernel entry state (from the working `dbl` shader):
- `v0` = work-item id within workgroup; `s3` = workgroup_id.x at entry
  (global lane = s3*64 + v0 for x-dim dispatches; NUM_THREAD={64,1,1}).
- `s[2:3]` = 64-bit pointer from COMPUTE_USER_DATA_2/3 — the captured
  shader `s_load_dwordx4`s a 16-byte V# buffer descriptor from it.
- V# descriptor (4 dwords): `{base_lo, base_hi|stride<<16, num_records,
  flags}` — flags `0x00027FAC` cloned from the capture works for dword
  buffer_load/store.

Debugging traps hit while deriving this (all cost GPU resets):
- `WAIT_CS` status `0`=done/`1`=busy — poll to 0 (already in gpu.asm).
- PM4 NOP fill is the dword `0xFFFF1000` (1 dw each), NOT a giant-count
  packet — real packets hide inside "fill" regions (the dispatch lives at
  ib.bin+0x400).
- PM4 count field = number of VALUE dwords after {reg_off} for SET_*_REG.
- GEM_VA flags must be `0xE` (READABLE|WRITEABLE|EXECUTABLE), never `0xF`.
- A wrong INDIRECT_BUFFER target or PGM VA hangs the gfx ring (~3s
  timeout + GPU reset each) — verify VAs before submitting.

## Backlog

Phase-level backlog for this engine (plus repo-wide items) lives in
[`../TODO.md`](../TODO.md) at the llm.asm root.
