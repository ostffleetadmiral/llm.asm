#!/usr/bin/env python3
"""Generate a binary test vector for quantize_q8 + dequant_q6k_row.

Layout (little-endian):
  u64 K
  f32 x[K]
  i8  xq_exp[K]
  f32 xs_exp[K/32]
  i32 xsum32_exp[K/32]
  i32 xsum16_exp[K/16]
  u8  q6row[8*210]      one Q6_K row, K=2048
  f32 q6exp[K]
"""
import struct
import sys

import numpy as np

sys.path.insert(0, ".")
import lfm2_oracle as O

GGUF = "/home/projects/Sheraton/experiments/models/LFM2-24B-A2B-Q4_K_M.gguf"
K = 2048


def main():
    g = O.GGUF(GGUF)
    t = g.tensors["token_embd.weight"]
    assert t["type"] == 14 and t["dims"][0] == K
    row_bytes = K * 210 // 256
    q6row = g.mm[t["abs_off"]:t["abs_off"] + row_bytes]

    rng = np.random.default_rng(777)
    x = (rng.standard_normal(K) * 3.0).astype(np.float32)
    # include exact zeros / ties to exercise clip and maxabs==0 paths
    x[::97] = 0.0
    xq, xs, xsum32, xsum16 = O.quantize_x_q8_0(x)
    q6exp = O.dequant_rows_q6k(q6row, K)

    out = sys.argv[1] if len(sys.argv) > 1 else "test_quant.bin"
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", K))
        f.write(x.astype("<f4").tobytes())
        f.write(xq.astype("<i1").tobytes())
        f.write(xs.astype("<f4").tobytes())
        f.write(xsum32.astype("<i4").tobytes())
        f.write(xsum16.astype("<i4").tobytes())
        f.write(q6row)
        f.write(q6exp.astype("<f4").tobytes())
    print(f"wrote {out}: K={K}")


if __name__ == "__main__":
    main()
