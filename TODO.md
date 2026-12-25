# llm.asm — Project Backlog

Master backlog across all modules. Per-module details live in each
directory's README; this file is the roll-up. Status legend:
**DONE** (verified) / **TODO** / **BLOCKED** (with reason).

Last updated: post-Phase-4c milestone (own gfx803 shader BIT-EXACT on
RX 580 via raw ioctls).

---

## 08-lfm2 — LFM2-24B-A2B inference engine

| Item | Status | Evidence / notes |
|---|---|---|
| Phase 0: NumPy oracle decoder | DONE | `tools/lfm2_oracle.py`, token-exact vs llama.cpp |
| Phase 1: GGUF loader | DONE | `gguf.asm` — parses real 14.4 GB GGUF |
| Phase 2: CPU engine (`model.asm`) | DONE | Full 40-layer forward; pos0 corr 0.99993 vs oracle |
| Phase 3a: expert thread pool | DONE | `pool.asm` — 1.8x, bit-identical output |
| Phase 3b: expert prefetch | DONE (assessed) | `MADV_WILLNEED` negligible — documented, not pursued |
| Phase 3c: residency tiers (hot tensor pinning) | TODO | tandem.cpp-style hot/cold split; CPU-side, independent of GPU work |
| Phase 4a: GPU submit plumbing | DONE | `kernels/gpu.asm` raw DRM ioctls; `test_gpu` PASS both builds |
| Phase 4b: captured-dispatch replay | DONE | `test_gpu2` BIT-EXACT (Makefile link rule fixed) |
| Phase 4c: own gfx803 kernels | IN PROGRESS | `test_gpu3` own shader BIT-EXACT; dispatch recipe proven |
| — Q4_K GEMV kernel (gfx803) | TODO | First real LFM2 op; verify vs CPU `q4k.asm` |
| — Q6_K GEMV kernel (gfx803) | TODO | Attention `v` proj + embedding gather path |
| — RMSNorm / gnorm kernel | TODO | Global-norm semantics per `gnorm_heads_f32` |
| — shortconv kernel | TODO | Depth-3 causal conv + input gate, 30 layers |
| — attention kernel | TODO | GQA 32q/8kv, NeoX RoPE, KV cache, softmax |
| — MoE gate+combine kernel | TODO | Sigmoid+bias top-4, expert GEMV dispatch |
| Phase 5: prefill, sampling, chat mode | TODO | Batched prefill path; tokenizer; interactive loop |
| Phase 6: validation + benchmarks + docs | TODO | Full oracle parity sweep, tok/s numbers, final docs |
| CPU llama.cpp parity reference | TODO (optional) | Build `logits_dumper` for CPU to compare Q8-drift class vs our Q8 scheme |

GPU kernel workflow (proven): author GCN asm -> verify encoding with
`llvm-mc-14 -triple=amdgcn -mcpu=gfx803` -> embed via
`tools/gen_gpu3_ib.py` pattern -> hardware-verify BIT-EXACT vs CPU
reference before wiring into `model.asm`. Each bad IB risks a ~3 s ring
timeout + GPU reset — verify VAs/flags first (see README trap list).

## vGPU (`/home/admpaul/Desktop/vGPU`)

| Item | Status | Evidence / notes |
|---|---|---|
| P8: raw-ioctl RADV dispatch replay | DONE | `ibcraft replay` 3/3 clean; see `docs/p4_ib_injection.md` |
| P9: own gfx803 kernel via llm.asm | DONE | `test_gpu3` BIT-EXACT; recipe in llm.asm README |
| libdrm -> CUSE `/dev/vgpu0` end-to-end | TODO | Kernel-registered probe passed; libdrm path unvalidated |
| GCN4 opcode coverage beyond fixture subset | TODO | `cp.zig`/`gcn4.zig` fail-closed on unverified opcodes |
| Divergent wave masks | TODO | Unproven in software executor |
| `ibcraft own`/`mine`/`replay` subcommands | DONE | Bisection + replay tooling in `src/hw/ibcraft.zig` |

## Verification findings (2026-12-24/25 probe — see VERIFICATION.md)

| Item | Status | Notes |
|---|---|---|
| `08-lfm2/` still untracked in git | TODO (decision needed) | Verified working on sheraton AVX1 + digit AVX2 incl. real-model decode; commit or keep local? |
| NASM ≥3 incompatibility in `08-lfm2/test_*.asm` | TODO | `[rel sym+reg*scale]` unencodable; 21 sites need `lea rax,[rel sym]` + `[rax+reg*scale]` (fix verified in probe clone) |
| `test_gpu*.asm` hardcode `renderD129` | TODO | Parameterize or document; digit APU is `renderD128` |
| `tools/gen_test_*.py` hardcode sheraton GGUF path | TODO | Honor `LFM2_GGUF` env var like `lfm2_oracle.py` does |
| `test_ops` `sincos err=1` | TODO (investigate) | Identical AVX1+AVX2 → pre-existing ulp/tolerance issue in `sincos_f64`, not a port bug |
| `pretok-check` HF `tokenizers` dep | TODO (optional) | Skips cleanly without it; install to close parity gap |
| AVX-512 VNNI paths | UNVERIFIED | No test host has AVX-512; `q8r_vnni_range` numbers are CI/emulation-only |
| digit probe clone | LOCAL | `~/llm-asm-probe` on ostf-digit has NASM3+renderD128 patches; model at `/run/media/admpaul/Spec-007/llm-asm/` |

## Cluster / multi-node (2026-12-25 census — see VERIFICATION.md §8–9)

| Item | Status | Notes |
|---|---|---|
| T-Dongle-S3-Dual probe campaign | IN PROGRESS | Plan: `~/.devin/plans/plan-5417c05be249bf0c.md`; all 4 ESP32-S3 inventoried + flashable (auto-reset works, no BOOT hold needed); both dongles currently on digit; Phase 0 firmware = TinyUSB CDC+MSC composite, UART console on CH343 lanes |
| `probe/` workspace | TODO | `.donor/T-Dongle-S3-probe/` canonical on sheraton; build mirror `~/t-dongle-s3-probe` on digit (vendor tree rsync'd) |
| Dongle MSC UEFI boot test | TODO | Needs `BOOTX64_QWEN35.EFI` + `pack_usb.sh` image built on sheraton; native USB-C lanes (not CH343 UART) carry MSC |
| Dongle `tinylm` weights | TODO | Need ≤~30M-param model for 16 MB flash; candidates: fetch micro model or train via `asm-gpt-train` |
| `vgpu-sink` deploy to sheraton | TODO | `~/vGPU` binaries built 2026-12-24 on digit; sheraton has only stale `airgpu_replayd`; deploy + verify RX 580 remote exec, then measure real tok/s vs airgpu's 0.15 |
| vGPU uncommitted work | TODO (decision) | `ibcraft.zig` +429 / `sink/main.zig` / P8-P9 docs uncommitted in `~/vGPU` — commit or leave? |
| sheraton HD4000 iGPU | CLOSED (no role) | No VT-d → no passthrough; Gen7 has no compute stack; RX 580 is the only remote-compute GPU |
| Remote inference perf | TODO | airgpu hit 0.15 tok/s via per-op wire protocol; vGPU/PM4-EXEC path or batched wire needed for usable tok/s |

## Cross-cutting

| Item | Status | Notes |
|---|---|---|
| Archive rule compliance | TODO (audit) | Passing tests/kernels must be preserved per archive rules (`/home/admpaul/Desktop/PJ/.archives`) |
| Root README module table | DONE | 07-spec-sass + 08-lfm2 rows added |
| Craft-Anything Deep-mode probe | PENDING | Session ready (Deep mode on); target TBD from user |

## Environment constraints (do not re-litigate)

- sheraton kernel 5.15 lacks `CONFIG_DRM_AMDKFD` — KFD compute unavailable;
  raw DRM/PM4 ioctl path is the only GPU compute route on this box.
- GEM_VA flags must be `0xE` exactly; bit0 -> `VM_CONTEXT1_PROTECTION_FAULT`
  -> ring timeout -> GPU reset. Do NOT `modprobe -r amdgpu` after a reset.
- RX 580 = Polaris gfx803, wave64; 8 GB VRAM cannot hold the 14.4 GB model —
  GPU holds hot tensors, CPU computes expert misses (tandem architecture).
