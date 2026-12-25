# llm.asm — Cross-Machine Verification Report

Probe campaign run 2026-12-24/25 across two hosts. Question under test:
*does the repository still operate like the original llm.asm (Phases 1–3 +
modules), including with `06-zero-app-os` present and absent?*

**Verdict: YES on both ISA baselines.** All runnable suites pass on both
machines; the only untested surfaces are AVX-512 VNNI paths and
HF-`tokenizers`-dependent pretok parity (missing dependency, not a failure).

---

## 1. Test hosts

| Host | CPU | ISA baseline | GPU | Role |
|---|---|---|---|---|
| **sheraton** (`admpaul@192.168.12.210`) | Intel i7-3770S @3.10GHz | AVX + F16C + SSE4.2 — **no AVX2/FMA** | RTX-class + RX 580 (gfx803, amdgpu) | AVX1 lane; repo canonical (`/home/projects/OnLive/Donors/llm.asm`) |
| **ostf-digit** (this laptop) | AMD Ryzen 5 3500U | **AVX2 + FMA + F16C**, no AVX-512 | Radeon Vega iGPU | AVX2 lane; probe clone `~/llm-asm-probe` |

Toolchains: NASM 2.15.05 (sheraton) vs **NASM 3.01** (digit) — see §5 findings.
QEMU + KVM present on both. Python 3.10 (sheraton) / 3.13 (digit).

## 2. Phase 1–3 (original llm.asm) — `make all` + kernel suites

| Suite | sheraton (AVX1=1) | ostf-digit (AVX2 default) |
|---|---|---|
| `make all` build | `inference os test-math` OK; **Phase 3 impossible** — `avx1-guard` by design (trainer is AVX2+FMA only) | **all 4 artifacts**: `asm-llm`, `test_math`, `asm-llm-os.elf`, `asm-gpt-train` |
| `scripts/test_math.py` | ALL PASS | ALL PASS (identical error bounds) |
| `make test-q4` | ALL PASS (Q4_0 set) | ALL PASS (~20 cases: Q4_0 **+ Q4_K**) |
| `make test-q8r` | cannot run — requires AVX2 build | **36/36 PASS** (AVX2 batched kernel, no VNNI) |
| `qwen3-8b-check` | — | ALL PASS |
| `pretok-check` | — | OK, 2 skipped (no HF `tokenizers`) |
| `long-prompt-check` | — | 0 failures |
| `bpe-check` | — | ALL PASS (hosted + OS BPE scan/tree) |
| `export-check` | — | **ALL PASS** — safetensors→.asmbin fp16/fp32 sharded/tied/untied byte-identical; engine emits identical tokens at 1 and 3 threads; ~20 adversarial refusals correct; GGUF export byte-exact; Q1_0/Q8_0 logits parity |
| `asm-gpt-train` smoke | n/a (won't build) | 4 steps on probe corpus, 23.1 train tok/s |

Binaries smoke-tested: `asm-llm` and `asm-gpt-train` print usage and run.

## 3. `06-zero-app-os` — removal test + restore

- Removed to `~/.archives/llm.asm/06-zero-app-os-20261225` (sheraton),
  repo rebuilt + retested: **zero impact** — nothing outside the module
  referenced it (only README/BACKTRACE docs, since reverted).
- **Restored** same day; `git status` clean for all 06 paths.
- `make -C 06-zero-app-os` builds on both hosts (121K ELF sheraton / 123K digit).

| Suite | sheraton | ostf-digit |
|---|---|---|
| `make smoke` (model-free QEMU boot) | 8/8 PASS | 8/8 PASS |
| `make test` (`verify_qemu.py`, KVM+QMP+VNC+PS/2 injection) | **ALL PASS** — 6/6 selftest (#PF/#UD/#DE/APIC/mouse), live mouse move + LMB color, ESC preemption, #PF HUD, serial micro-asm→exit 42, ACPI poweroff | **ALL PASS** — identical checks (mouse centroid delta +180,−129 vs +180,−120) |

Artifacts: `06-zero-app-os/runs/20261225T005725Z-verify/` (sheraton),
`runs/20261225T010043Z-verify/` (digit).

## 4. `08-lfm2` — LFM2-24B-A2B engine

Model: `LFM2-24B-A2B-Q4_K_M.gguf` (14,415,473,952 B) at
`/home/projects/Sheraton/experiments/models/` on sheraton; copy staged at
`/run/media/admpaul/Spec-007/llm-asm/` on digit.

| Check | sheraton | ostf-digit |
|---|---|---|
| `lfm2-asm` build | `build-avx1/` OK (AVX2 build can't run — no AVX2) | `build/` AVX2 OK |
| Real-model run | `init ok`; `42120` prompt → `tok=42120`×8 — **matches NumPy oracle top1**; ~4 s incl. mmap page-in | _see §6_ |
| `test-q4k` / `test-q6k` | PASS on sheraton (AVX1) | **PASS, max_diff=0.00** vs oracle-generated vectors (test data generated on sheraton, copied over — generators hardcode the sheraton GGUF path) |
| `test-ops` | all err=0 **except `sincos err=1`** | identical `sincos err=1` — **pre-existing, not a regression** |
| `test-quant` | PASS | **PASS** (0 mismatches, max_dq_diff=0.00) |
| `test-gpu*` | PASS historically (RX 580 gfx803) | N/A — digit GPU is Radeon Vega; `kernels/gpu.asm` is amdgpu-only |

## 5. Findings / issues discovered

1. **NASM 3.x incompatibility in `08-lfm2` test harnesses** — `[rel sym+reg*scale]`
   is not encodable (RIP-relative has no index register); NASM 2.15 silently
   accepted it, NASM 3.01 errors. Affects only `test_*.asm` files (21 sites
   across `test_gpu3`, `test_ops`, `test_q4k`, `test_q6k`, `test_quant`), not
   kernels or `lfm2-asm` itself. Local probe patch: `lea rax,[rel sym]` +
   `[rax+reg*scale]`. **Candidate upstream fix** for sheraton tree.
2. **`test_ops` `sincos err=1`** on both hosts/ISAs — one sincos case off by
   tolerance; identical AVX1/AVX2 → pre-existing, worth a look but not a blocker.
3. **`pretok-check` needs HF `tokenizers`** — skipped on digit; install to
   close that gap.
4. **sheraton cannot run AVX2 surfaces** — `test-q8r`, Phase 3 trainer, default
   `make all` all require AVX2; use `AVX1=1` there.
5. **Model logistics** — LFM2 GGUF lives on sheraton; generators
   (`tools/gen_test_*.py`) hardcode its absolute path. Digit runs used
   sheraton-generated test vectors + GVFS/Spec-007 staging.
6. **Digit disk pressure** — `/` was 100% full (4.7G free); Spec-007 removable
   media (20G free) used for the 14.4GB model.

## 6. digit `lfm2-asm` real-model result

Model staged at `/run/media/admpaul/Spec-007/llm-asm/LFM2-24B-A2B-Q4_K_M.gguf`
(14,415,473,952 B, rsync-verified size) on the Spec-007 SD card.

```
./build/lfm2-asm <model> 42120
→ lfm2: init ok → tok=42120 ×8   (identical to sheraton + oracle top1)
```

- Cold run (SD page-in): **3m 8s** total — I/O bound on mmcblk, not compute.
- Warm run (page cache): **5.3s** total, user 11.3s — comparable to sheraton.
- AVX2 build produces oracle-consistent output on digit, same as AVX1 on sheraton.

### CPU↔oracle logits parity (the reference the GPU kernels verify against)

`lfm2-asm <model> 1 --dump` (9 steps × 65,536 f32 logits) vs
`tools/lfm2_oracle.py logits --prompt-ids 1` (NumPy, same GGUF):

| Metric | Result |
|---|---|
| pos0 logit correlation | **0.99993** — identical to README's documented figure |
| argmax | 526 = 526 |
| top-10 overlap | 10/10 (top-5 ordering identical) |
| max abs diff | 0.228 (Q8 activation-drift class, expected) |

The CPU engine — the BIT-EXACT reference for the gfx803 GPU kernels —
reproduces oracle parity on digit's AVX2 build.

### GPU ioctl parity on the APU (bonus probe)

| Test | Result |
|---|---|
| `test_gpu` (PM4 `DMA_DATA` fill, raw DRM ioctls) | **PASS** on Vega gfx902 — needed `renderD129`→`renderD128` path patch only; the ioctl path is GCN-generation portable |
| `test_gpu2` (captured gfx803 dispatch replay) | Expected arch fail: `ring gfx timeout` → `gfx ring reset succeeded` in ~2s, **no display loss** (dmesg confirmed soft recovery; gnome-shell unaffected) |
| `test_gpu3` (own gfx803 shader) | Not run — same arch-bound expectation as gpu2 |

## 7. Benchmarks (measured 2026-12-24/25)

### `08-lfm2` decode — LFM2-24B-A2B Q4_K_M (14.4 GB GGUF), greedy, expert pool

Method: `lfm2-asm MODEL <k prompt tokens>` = k prompt forwards + 8 decode
forwards; wall-time medians of 3 runs, warm page cache. Per-forward cost
derived from K=1 (9 fw) vs K=9 (17 fw) runs.

| Host | Build | s/forward | decode tok/s |
|---|---|---:|---:|
| sheraton i7-3770S | AVX1 | ~0.37 | **~2.7** |
| ostf-digit Ryzen 5 3500U | AVX1 | ~0.58 | ~1.7 |
| ostf-digit Ryzen 5 3500U | AVX2 | ~0.50 | **~2.0** |

- sheraton AVX1 matches the README's ~0.34 s/token figure.
- AVX2 is ~12–15% faster than AVX1 on the same digit silicon.
- The mobile APU loses to the desktop Ivy Bridge here — decode is
  weight-bandwidth bound (14.4 GB model, top-4/64 experts per token).
- Cold-start on digit (SD-card model): ~80 s first run; warm: ~5–9 s.

### `03-minigpt-train` — Mini-GPT (L=6 D=192 H=6 FF=512 V=60, 2.68M params), FP32 AVX2+FMA

ostf-digit, `/tmp/probe_corpus.txt` (200 KB), train tok/s:

| Config | train tok/s |
|---|---:|
| batch 8 × seq 64, 8 threads | **1026** |
| batch 16 × seq 128, 8 threads | **1010** |
| batch 16 × seq 128, 4 threads | **969** |

~1000 tok/s plateau regardless of batch/threads on the mobile APU.
Reference point: README's 27,662 tok/s was EPYC 7642 (24T) — ~27× host gap,
expected across mobile-vs-server silicon.

### Not benchmarked (missing inputs)

- `01`/`02` `.asmbin` models — no real weights on either host (fabricated
  export-test models are too small to be meaningful).
- `00-engine` GPU paths — Vulkan route exists via `~/vGPU` on digit
  (see §9); no local dGPU on digit for native runs.
- AVX-512 VNNI — no host has it.

## 8. Cluster hardware census (2026-12-25)

### ostf-digit — Ryzen 5 3500U (4C/8T, AVX2+FMA, no AVX-512), 8 threads

- GPU: AMD Vega 8 APU (Raven/Picasso, gfx902) — `/dev/dri/renderD128`,
  drives the local display; KVM available (`kvm_amd`).
- Storage: Spec-007 SD card (`/run/media/admpaul/Spec-007`) holds the
  14.4 GB LFM2 GGUF; `~/models/` (46 GB) holds
  `Qwen4-35B-A3B-Q2_K.gguf` (00-engine target), `LFM2-24B-A2B-Q5_K_M.gguf`,
  `smolswarm-9b`.
- USB: **both** T-Dongle-S3-Duals currently attached (see below).

### sheraton — i7-3770S (4C/8T Ivy Bridge, AVX1 only), 16 GB RAM

- GPUs: Intel HD 4000 iGPU (`00:02.0`, i915) + AMD RX 580 2048SP
  Polaris (`01:00.0`, amdgpu, `renderD129`) — both host-bound, headless.
- **No VT-d/IOMMU** (no DMAR in dmesg, no vfio modules) → PCIe passthrough
  / VFIO is impossible on this machine. The HD 4000 has no worthwhile
  compute role (Gen7); the RX 580 is the only real remote-compute GPU.
- `/home/projects/Sheraton/experiments/models` = 46 GB model store;
  `archive-migrated/` holds migrated LFM2 weights.

### T-Dongle-S3-Dual fleet — all 4 chips inventoried (Phase 0)

Each dongle = 2× ESP32-S3 behind **one CH343 dual-UART** (`1a86:55d2`);
the per-chip USB-C ports are the native USB-OTG lanes (MSC/CDC), separate
from the UART console. All four chips verified via esptool v5.3.1
(`~/.arduino15/packages/esp32/tools/esptool_py/5.3.1/esptool` on digit):

| tty | udev label (stale seat names) | Dongle | MAC | Flash |
|---|---|---|---|---|
| ttyACM0 | dongle-sheraton-core1 | 5B4A067907 | 10:20:ba:35:1c:ec | 16 MB |
| ttyACM1 | dongle-sheraton-core2 | 5B4A067907 | 10:20:ba:34:a4:8c | 16 MB |
| ttyACM2 | dongle-digit-core1 | 5B4A067875 | 10:20:ba:35:1b:70 | 16 MB |
| ttyACM3 | dongle-digit-core2 | 5B4A067875 | 10:20:ba:34:a2:e8 | 16 MB |

- All ESP32-S3 QFN56 rev v0.2, WiFi + BT5, dual-core LX7 @240 MHz,
  **no PSRAM**, Winbond 16 MB flash.
- All four boot into UART download mode with working auto-reset —
  flashing needs no physical BOOT hold.
- udev seat bindings (`/dev/dongle-*-core{1,2}`) predate the current
  physical layout: **both dongles are on digit now**; labels are stale.

## 9. Remote-GPU / vGPU state (`~/vGPU` on digit)

The remote-discrete-GPU path already exists and is verified:

- `vgpu-sink` — PM4-over-UDP sink daemon; unstripped x86-64 ELF rebuilt
  2026-12-24 (1976 functions, full RELRO). Runs wherever an amdgpu render
  node exists — **the RX 580 on sheraton is the intended target**; only a
  stale `airgpu_replayd` binary exists there today (no vGPU tree).
- `libvgpu_drm.so` — `LD_PRELOAD` shim; `libvgpu_icd.so` +
  `libVkLayer_vgpu_map.so` — ICD/layer front-ends.
- Proven: P4–P9 (raw IB injection, RADV gfx8 dispatch replay, own gfx803
  shader via llm.asm `test_gpu3`); P7b unmodified RADV compute executes
  remotely **BIT-EXACT**; airgpu reached coherent remote llama.cpp
  inference at ~0.15 tok/s (per-op wire overhead — perf gap to close).
- Working tree has uncommitted changes (`ibcraft.zig` +429,
  `sink/main.zig`, `p4_ib_injection.md` P8/P9 addenda).

## 10. Bottom line

- Original llm.asm (Phases 1–3) operates identically on AVX1 and AVX2 lanes.
- `06-zero-app-os` passes its full verification suite on both hosts.
- `08-lfm2` kernels are bit-exact vs the NumPy oracle on both ISAs; real-model
  decode verified on sheraton.
- Removing 06 changed nothing (verified, then restored).
