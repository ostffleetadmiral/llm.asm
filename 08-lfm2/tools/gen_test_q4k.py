#!/usr/bin/env python3
"""Generate a binary test vector for gguf_q4k_gemv.

Layout (little-endian):
  u64 K, u64 M
  u8  W[M * row_bytes]      raw GGUF Q4_K rows (copied from the model)
  f32 x[K]
  i8  xq[K]                 Q8_0 codes (quantize_x_q8_0_to semantics)
  f32 xs[K/32]              Q8_0 scales
  i32 xsum[K/32]            sum of codes per block
  f32 y[M]                  expected output = dequant(W) @ (xq*xs)
"""
import struct
import sys

import numpy as np

sys.path.insert(0, ".")
import lfm2_oracle as O

GGUF = "/home/projects/Sheraton/experiments/models/LFM2-24B-A2B-Q4_K_M.gguf"
TENSOR = "blk.2.attn_q.weight"   # Q4_K, K=2048, M=2048
K = 2048
M = 4


def q8_quantize(x: np.ndarray):
    """Replicate quantize_x_q8_0_to: per-32 maxabs/127 scale, rint codes."""
    x = x.astype(np.float32)
    xb = x.reshape(-1, 32)
    maxabs = np.max(np.abs(xb), axis=1)
    scale = (maxabs / np.float32(127.0)).astype(np.float32)
    inv = np.where(maxabs > 0, np.float32(127.0) / maxabs, np.float32(0.0))
    q = np.rint(xb * inv[:, None]).astype(np.int32)
    q = np.clip(q, -127, 127).astype(np.int8)
    xs = scale.astype(np.float32)
    xsum = q.astype(np.int32).sum(axis=1).astype(np.int32)
    return q.reshape(-1), xs, xsum


def main():
    g = O.GGUF(GGUF)
    t = g.tensors[TENSOR]
    Kt, Mt = t["dims"][0], t["dims"][1]
    assert Kt == K, (Kt, K)
    row_bytes = K * 144 // 256
    # copy first M rows of raw tensor data
    base = g.tensor_ptr(TENSOR) if hasattr(g, "tensor_ptr") else None
    # GGUF reader: tensor data = file_base + data_offset + rec offset; use dequant path instead
    # raw bytes: locate via tensor record
    off = t["abs_off"]
    nbytes = row_bytes * Mt
    raw = np.frombuffer(g.mm, dtype=np.uint8, count=nbytes,
                        offset=off).copy()
    W = raw[: M * row_bytes]

    rng = np.random.default_rng(1234)
    x = rng.standard_normal(K).astype(np.float32)
    xq, xs, xsum = q8_quantize(x)
    xf = (xq.astype(np.float32) * np.repeat(xs, 32))

    # expected y: dequantize each row and dot with xf
    y = np.zeros(M, dtype=np.float32)
    for j in range(M):
        rowq = W[j * row_bytes:(j + 1) * row_bytes]
        # dequantize single row via oracle machinery: build fake tensor bytes
        w = O.dequant_rows_q4k(rowq, K) if hasattr(O, "dequant_rows_q4k") else None
        if w is None:
            # fallback: use full-tensor dequant (slow but fine for M=4? too slow)
            raise SystemExit("need row dequant helper")
        y[j] = float(np.dot(w, xf))

    out = sys.argv[1] if len(sys.argv) > 1 else "test_q4k.bin"
    with open(out, "wb") as f:
        f.write(struct.pack("<QQ", K, M))
        f.write(W.tobytes())
        f.write(x.astype("<f4").tobytes())
        f.write(xq.astype("<i1").tobytes())
        f.write(xs.astype("<f4").tobytes())
        f.write(xsum.astype("<i4").tobytes())
        f.write(y.astype("<f4").tobytes())
    print(f"wrote {out}: K={K} M={M} row_bytes={row_bytes}")
    print("y =", y)


if __name__ == "__main__":
    main()
