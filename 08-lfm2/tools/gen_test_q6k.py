#!/usr/bin/env python3
"""Generate a binary test vector for gguf_q6k_gemv.

Layout (little-endian):
  u64 K, u64 M
  u8  W[M * row_bytes]      raw GGUF Q6_K rows (210/256 * K bytes each)
  f32 x[K]
  i8  xq[K]                 Q8_0 codes
  f32 xs[K/32]              Q8_0 scales
  i32 xsum16[K/16]          per-16 sums of codes (Q6_K scale groups)
  f32 y[M]                  expected output = dequant(W) @ (xq*xs)
"""
import struct
import sys

import numpy as np

sys.path.insert(0, ".")
import lfm2_oracle as O

GGUF = "/home/projects/Sheraton/experiments/models/LFM2-24B-A2B-Q4_K_M.gguf"
TENSOR = "blk.2.ffn_gate_inp.weight"  # placeholder; pick a Q6_K tensor below
K = 2048
M = 4


def find_q6k_tensor(g):
    for name, t in g.tensors.items():
        if t["type"] == 14 and t["dims"][0] == K:
            return name, t
    raise SystemExit("no Q6_K tensor with K=2048")


def main():
    g = O.GGUF(GGUF)
    name, t = find_q6k_tensor(g)
    print("using tensor:", name, "dims:", t["dims"])
    Kt = t["dims"][0]
    assert Kt == K, (Kt, K)
    row_bytes = K * 210 // 256
    Mt = t["dims"][1]
    off = t["abs_off"]
    nbytes = row_bytes * min(M, Mt)
    raw = np.frombuffer(g.mm, dtype=np.uint8, count=nbytes,
                        offset=off).copy()
    W = raw[: M * row_bytes]

    rng = np.random.default_rng(1234)
    x = rng.standard_normal(K).astype(np.float32)
    xq, xs, xsum32, xsum16 = O.quantize_x_q8_0(x)
    xf = (xq.astype(np.float32) * np.repeat(xs, 32))

    y = np.zeros(M, dtype=np.float32)
    for j in range(M):
        rowq = W[j * row_bytes:(j + 1) * row_bytes]
        w = O.dequant_rows_q6k(rowq, K)
        y[j] = float(np.dot(w, xf))

    out = sys.argv[1] if len(sys.argv) > 1 else "test_q6k.bin"
    with open(out, "wb") as f:
        f.write(struct.pack("<QQ", K, M))
        f.write(W.tobytes())
        f.write(x.astype("<f4").tobytes())
        f.write(xq.astype("<i1").tobytes())
        f.write(xs.astype("<f4").tobytes())
        f.write(xsum16.astype("<i4").tobytes())
        f.write(y.astype("<f4").tobytes())
    print(f"wrote {out}: K={K} M={M} row_bytes={row_bytes}")
    print("y =", y)


if __name__ == "__main__":
    main()
