# llm.asm — Code Backtrace

A part-by-part lineage map of the repository: where every component came from,
what it is built on, and which other parts consume it. Companion to the
per-module READMEs — this file traces *relationships*, not usage docs.

Verified against git history and `%include` / Makefile wiring as of
2026-12-24. `08-lfm2/` is currently untracked in git.

---

## 1. Chronology (git archaeology)

| Order | Module | First commit | Role |
|---:|---|---|---|
| 1 | `shared/` + `01` + `02` + `03` | `86cca09` initial release | CPU inference, bare-metal OS, trainer — one commit |
| 2 | `04-ring1-kernel-surgeon` | `e7d4883` | Ring -1 SVM hypervisor + MiniCPM5-2B patcher |
| 3 | `05-ebpf-jev` | `672375a` | INT8 RNN inside Linux 6.12 eBPF LSM |
| 4 | `07-spec-sass` | `124b646` | Self-optimizing SM86 SASS + speculative judge |
| 5 | `06-zero-app-os` | `02ac969` | Zero-app ephemeral CPU OS |
| 6 | `00-engine/` | `fb32c94` consolidation (earlier `8e51a33`, `9ed09ed`) | GPU engines + flagship bare-metal UEFI OS |
| 7 | `08-lfm2/` | **untracked** (working tree only) | LFM2-24B-A2B engine — successor to `01` |

The repo grew along three axes: **CPU assembly** (01→02→03→06→08), **GPU
machine code** (00-engine kernels + 07-spec-sass), and **privilege-boundary
experiments** (04 hypervisor, 05 eBPF).

---

## 2. `shared/` — the common ancestor

`shared/` is the root of the assembly family tree. Every x86-64 module either
links these objects directly or re-implements the same contracts.

| File(s) | Contents | Consumers |
|---|---|---|
| `constants.inc`, `isa.inc`, `sse2_compat.inc`, `f16_sse2.inc`, `unicode.inc` | ABI/layout constants, AVX1/SSE2 ISA macros, F16C helpers, Unicode tables | 01, 02, 06, 08, 00-engine (baremetal + m3 blob) |
| `syscalls.asm` | Raw Linux syscall wrappers | 01, 03, 08, 00-engine m3 blob |
| `math.asm` | fp32 ops: exp/log, sincos, sigmoid, softmax, rmsnorm | 01, 02, 03, 00-engine m3 blob |
| `matmul.asm` / `matmul_sse2.asm` | Q8_0 GEMV/GEMM (AVX2+FMA / SSE2 baseline), `FAST_Q8` INT8 path | 01, 02 (SSE2=1 selectable) |
| `tokenizer.asm` + `pretok.asm` | BPE tokenizer + pretokenizer | 01, 02, 00-engine baremetal + m3 blob |
| `transformer.asm` | Decoder-layer orchestration for `.asmbin` models | 01, 02 |
| `threads.asm` | Thread-pool primitives | 01 |
| `ctxshift.asm` | KV-cache context shifting | 02 |
| `net/` (`netstack`, `dhcp`, `tokxfer`, `nic`, `nicutil`, drivers/, `nettest/`, `fuzz/`) | Pure-asm TCP/IPv4/DHCP stack + fuzzers | 02 (`NET=1`), nettest image |
| `pci/pci.asm` | PCI enumeration | 02 net drivers |
| `usb/` (`xhci`, `usb2ps2`, `xhci_drivers_hid`, `xhci.inc`) | xHCI USB → PS/2 HID | 02, **06** |
| `tlog/` | Token-log ring buffer | 02 (`TLOG=1`) |
| `arm64/` | ARMv8-A math + Q8_0 kernels (Phase-1 port) | arm64 target of 01 |

Root `Makefile` wires Phases 1–3 (`inference`, `os`, `train` targets) against
`shared/`; `isa-check` scans binaries against AVX1/SSE2 profiles.

---

## 3. Module backtrace

### `01-qwen3-inference/` — Phase 1, the trunk

- **Parts**: `main.asm` (CLI/chat/serve glue), `test_math.asm`, `test_q4.asm`,
  `test_q8r.asm`, `arm64/` port + parity harness.
- **Built on**: `shared/` syscalls, math, matmul, threads, tokenizer, pretok,
  transformer — the fullest consumer of the shared core.
- **Lineage**: original commit `86cca09`; evolved `.asmbin` v1→v4 (Q8_0, Q4_0,
  Q4_K, FP16 scales, `FAST_Q8` INT8 kernel).
- **Succession**: `08-lfm2/` takes this module's place as the active
  inference-engine line (GGUF-native, own kernels; see §5).

### `02-baremetal-os/` — Phase 2, bare-metal offshoot

- **Parts**: `boot.asm`, `uefi_loader.asm`, `kernel.asm`, `runtime.asm`,
  `drivers.asm`, `fbcon.asm`, `smp.asm`, `cpupm.asm`, `net/netcmd.asm`,
  `tlog/*`, `font8x8.inc`, `linker.ld`.
- **Built on**: shared math/matmul/tokenizer/transformer/ctxshift + the entire
  `shared/net`, `shared/usb`, `shared/pci`, `shared/tlog` stacks. `MODEL_ARCH`
  switch (`qwen3` / `qwen35`) selects `.asmbin` v2 vs v3 model format.
- **Lineage**: same initial commit; gained UEFI high-memory loader, xHCI HID,
  token log over UDP, Qwen3.5-2B variant.
- **Descendants**: `00-engine/baremetal/` is this module's GPU-accelerated
  successor (same "boot straight to model" idea, UEFI-only, no Linux).

### `03-minigpt-train/` — Phase 3, training branch

- **Parts**: `main.asm`, `model.asm`, `kernels.asm`, `sgemm.asm`, `tui.asm`
  (80×24 Braille TUI), `train_constants.inc`.
- **Built on**: shared `syscalls.asm` + `math.asm` only — deliberately *not*
  `transformer.asm`; own sgemm/kernels for backprop.
- **Lineage**: initial commit; AVX2+FMA only (explicitly no AVX1/SSE2 build).

### `04-ring1-kernel-surgeon/` — privilege-boundary branch (C + ASM)

- **Parts**: `hv/` — `svm_asm.asm`, `ap_trampoline.asm`, `boot.asm` (ASM
  entry) + `main.c`, `surgeon.c`, `npt.c`, `smp.c`, `linux_boot.c`, `fb.c`,
  `serial.c`, `llm_engine.c`, `x86_decode.c`; `guest/` test modules;
  `dataset/` + `training/` (PyTorch GRPO/SFT for MiniCPM5-2B);
  `verifier/kvm_verifier.py`, `dashboard/server.py`.
- **Built on**: nothing from `shared/` — freestanding C + minimal ASM.
  `llm_engine.c` is its own inference path for MiniCPM5-2B across 24
  NPT-isolated cores.
- **Lineage**: `e7d4883`; independent island — shares only the repo's
  "pure asm / zero libc" philosophy.

### `05-ebpf-jev/` — eBPF branch (C only, no asm)

- **Parts**: `src/warden.c`, `latency.c`, `parity_check.c` (LSM hooks + INT8
  RNN); `ml/` training/eval/parity pipeline (`neural.py`, `fixed_point.py`,
  `trees.py`, `verify.c`); `testbed/` VM harness; `demo/` pi.dev swarm arenas.
- **Built on**: nothing from `shared/` — eBBPF C, verified by `verify.c`.
- **Lineage**: `672375a` + `677cd6c`; independent island (defensive LSM guard).

### `06-zero-app-os/` — ephemeral-OS branch

- **Parts** (18.8k lines asm): `boot.asm`, `kernel.asm`, `drivers.asm`,
  `frame160.asm` (160×128 framebuffer UI), `sandbox.asm` (Ring-3 W^X app
  sandbox + #PF/#UD self-heal), `zapp_llm.asm` (**5.6k-line own transformer
  engine**, MiniCPM5-2B, Q8_0/Q4_K/Q6_K/F32), `zapp_ai.asm` (agent harness),
  `zapp_smp.asm`, `avx_asm.asm`, `uasm.asm` (**on-chip assembler — the OS
  writes asm that it assembles**), `demos.asm`, `ap_trampoline.asm`.
- **Built on**: shared `constants.inc`, `font8x8.inc` pattern, and
  `shared/usb/` xHCI (`xhci.o`, `usb2ps2.o`, `xhci_drivers_hid.o`). Does **not**
  use `transformer.asm`/`matmul.asm` — `zapp_llm.asm` is a parallel
  from-scratch implementation.
- **Lineage**: `02ac969` v2.1; thematically descendant of `02` (bare-metal OS)
  but code-independent except USB.

### `07-spec-sass/` — GPU-code-evolution branch (Python + CUDA)

- **Parts**: `spec_sass/` package — `sass_mutator.py`, `potts_surrogate.py`
  (Potts/Ising surrogate + parallel-tempering MCMC), `qwen3_q4k.py`,
  `runtime_bridge.py`; `csrc/`; `tests/`; `demo_spec_sass.py`.
- **Built on**: nothing from `shared/` — operates on `.cubin` blobs produced
  by `00-engine` kernels; dual-RTX 3090 78/4 SM split, 1/64 hardware judge,
  sub-4ms KV rollback.
- **Lineage**: `124b646`; consumer/critic of `00-engine` SASS output.

### `08-lfm2/` — Phase successor to `01` (untracked)

- **Parts**: `gguf.asm` (GGUF v2/v3 mmap reader), `model.asm` (40-layer
  LFM2-24B-A2B forward: shortconv + GQA attention + MoE top-4), `pool.asm`
  (expert thread pool, 1.8×), `main.asm`, `kernels/{q4k,q6k,ops,quant,gpu}.asm`,
  `gpu_cap.asm` + `gpu_cap/` captured RADV dispatch blobs, `test_*.asm`
  harnesses, `tools/` (NumPy oracle, IB generator).
- **Built on**: shared `constants.inc`, `isa.inc`, `sse2_compat.inc`,
  `f16_sse2.inc`, `syscalls.asm` **only** — own GGUF-native quantized kernels
  (no `matmul.asm`/`transformer.asm`; weights stay in native Q4_K/Q6_K blocks).
- **GPU path**: `kernels/gpu.asm` raw amdgpu DRM/PM4 ioctls (no libdrm) —
  Phase 4c own gfx803 shaders BIT-EXACT via `test_gpu3`.
- **Lineage**: takes the `01` slot — same role (single-model inference engine)
  on a newer model family, tandem-architecture (14.4GB model vs 8GB VRAM).

### `00-engine/` — GPU flagship (largest module)

- **`kernels/`** (~102k lines asm, 68 files): hand-assembled SASS for
  `sm86` (dense Qwen3, qwen35-moe, multi-arch, quant-lab), `sm70` (Volta),
  `sm37` (Kepler, in progress), `gfx1032` (RDNA2), plus `sass-toolchain/`
  (Python ISA codec/emulator that `07-spec-sass` complements).
- **`baremetal/`** (~20k lines): `loader.asm` UEFI Ring-0 boot, `os/` agent
  harness (`tiny_c.inc` compiler, `app_fs.inc` RAM-FS, `wm_split.inc` UI,
  `agent_harness.inc` tools), `hal/` GPU/net ops, `net/`, `m3/` dense-engine
  blob for GB20x, `qwen35/` pack_iso/pack_usb image builders, `boot-legacy/`.
- **Built on**: `shared/tokenizer.asm`, `shared/constants.inc`, and for the
  m3 blob `shared/{syscalls,tokenizer,pretok,math}.asm` — the deepest
  shared-core consumer on the GPU path.
- **`runtime/`**: `cli/`, `http-server/` (epoll OpenAI SSE), `scheduler/`
  (paged/radix) — Linux-static host runtimes.
- **Lineage**: consolidated `07..17` experiments into `00-engine` (`fb32c94`);
  baremetal line descends conceptually from `02`.

---

## 4. Lineage edges (the actual backtrace)

```
shared/ (constants, isa, syscalls, math, matmul, tokenizer, pretok,
         transformer, threads, ctxshift, net, pci, usb, tlog, arm64)
   │
   ├─► 01-qwen3-inference ────────── fullest shared consumer (CPU ELF)
   │        │
   │        └─► 08-lfm2  (SUCCESSOR: same role, GGUF-native own kernels,
   │                     shared reduced to constants/isa/syscalls/f16)
   │
   ├─► 02-baremetal-os ──► 00-engine/baremetal (UEFI GPU successor;
   │        │               reuses shared tokenizer/constants + m3 blob
   │        │               pulls syscalls/tokenizer/pretok/math)
   │        └─► 06-zero-app-os (thematic heir; only shared/usb + constants)
   │
   ├─► 03-minigpt-train (syscalls+math only; own sgemm/trainer)
   │
   └─► 00-engine/m3 blob (syscalls+tokenizer+pretok+math into SM120 blob)

Independent islands (no shared/ code):
   04-ring1-kernel-surgeon (C hypervisor + own llm_engine.c)
   05-ebpf-jev        (eBPF C RNN)
   07-spec-sass       (Python/CUDA; consumes 00-engine .cubin output)
   08 GPU offload     (own kernels/gpu.asm raw DRM ioctls — no libdrm)
```

## 5. Cross-cutting observations

- **Four independent transformer implementations exist**: `shared/transformer.asm`
  (01/02), `03/kernels.asm`+`model.asm` (trainer), `06/zapp_llm.asm` (5.6k
  lines), `08/model.asm` (LFM2 arch). Only the first is shared.
- **Tokenizer has three homes**: `shared/tokenizer.asm`+`pretok.asm` (01/02/00),
  `00-engine/kernels/sm86/dense/tokenizer_gguf.asm` (GPU engine), and inside
  `08/gguf.asm`'s orbit (GGUF-native path, tokenizer still TODO in Phase 5).
- **USB/xHCI code is shared twice**: `shared/usb/` → 02 and 06.
- **The `.asmbin` ↔ GGUF fork**: 01/02/03/06-era models use `.asmbin`
  (exporters in `scripts/`); 08 and 00-engine dense/qwen35 consume GGUF
  directly (`gguf_loader.asm`, `08/gguf.asm`).
- **GPU code has two toolchains**: hand-assembled SASS under
  `00-engine/kernels/` audited by `tools/sass-toolchain/` + `07-spec-sass`'s
  mutator, vs `08/kernels/gpu.asm` + captured/replayed gfx803 dispatch.
- **`uasm.asm` (06) is the only self-hosting piece** — the OS assembles asm at
  runtime; everything else is ahead-of-time NASM.

## 6. Verification status (see `VERIFICATION.md`)

Cross-host probe 2026-12-24/25: Phases 1–3 + `06-zero-app-os` + `08-lfm2`
verified on sheraton (AVX1) and ostf-digit (AVX2); `lfm2-asm` pos0 logits
corr 0.99993 vs NumPy oracle on both; `kernels/gpu.asm` ioctl path proven
portable to Vega gfx902 (`test_gpu` PASS); gfx803 shader replay correctly
arch-fails on Vega with clean ring-reset recovery.

## 7. Maintenance notes

- `08-lfm2/` is untracked — decide commit vs local-only (see `TODO.md`).
- This file should be updated when a module gains/loses a `shared/` consumer
  or a new cross-module edge appears.
